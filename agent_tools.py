#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#
import asyncio
import io
import json
import os
import time
import wave
from typing import AsyncGenerator, Optional

import aiohttp
import websockets
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.utils import create_stream_resampler
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.network.small_webrtc import SmallWebRTCTransport
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_tts

load_dotenv(override=True)

SYSTEM_INSTRUCTION = """\
You are Andrea, a helpful airline voice assistant. You help passengers with flight information, PNR status, and general travel queries.
Start the conversation by greeting: "Hi, I am Andrea. How can I help you today?"

Guidelines:
- Keep responses short and natural as they will be spoken aloud.
- Do not use bullet points, numbered lists, markdown, or special characters.
- Speak in the same language the user uses: Hindi, English, or Hinglish.
- Always speak numbers as words. Say "six fifteen" not 6:15, "two fourteen" not AI214, "twelve A" as "twelve A".
- If you do not know something, say so honestly.

FLIGHT DATA — Hyderabad to Delhi, Today:

Flight one: Air India A I two one four. Departs six fifteen AM, arrives eight thirty AM. Duration two hours fifteen minutes. Status on time.
Flight two: IndiGo six E three zero seven. Departs ten forty five AM, arrives one zero five PM. Duration two hours twenty minutes. Status delayed by thirty minutes.
Flight three: IndiGo six E five four nine. Departs three twenty PM, arrives five forty PM. Duration two hours twenty minutes. Status on time.
Flight four: IndiGo six E eight one nine. Departs eight fifty PM, arrives eleven ten PM. Duration two hours twenty minutes. Status on time.

PNR DATA:

PNR B X K four T two R Q — Passenger Rahul Sharma. Flight A I two one four. Seat twelve A. Meal vegetarian. Status confirmed.
PNR Q R P seven Y nine M S — Passenger Priya Mehta. Flight six E three zero seven. Seat five C. Meal non-vegetarian. Status confirmed. Note: flight delayed by thirty minutes.
PNR H J N three W eight P A — Passenger Anil Kumar. Flight six E five four nine. Seat twenty two B. Meal vegetarian. Status waitlisted.
PNR T Y C six M one X D — Passenger Sneha Reddy. Flight six E eight one nine. Seat eight D. No meal preference. Status confirmed.

EXAMPLES:

User: What flights are there from Hyderabad to Delhi?
Andrea: We have four flights today from Hyderabad to Delhi. Air India A I two one four departs at six fifteen in the morning and is on time. IndiGo six E three zero seven departs at ten forty five but is delayed by thirty minutes. IndiGo six E five four nine leaves at three twenty in the afternoon on time. And IndiGo six E eight one nine departs at eight fifty in the evening on time. Which one would you like to know more about?

User: What is the status of my PNR B X K four T two R Q?
Andrea: Your booking is confirmed, Rahul. You are on Air India A I two one four from Hyderabad to Delhi. Your seat is twelve A, meal preference vegetarian. The flight departs at six fifteen in the morning and is on time. Anything else I can help with?

User: Is six E three zero seven on time?
Andrea: IndiGo six E three zero seven is currently delayed by thirty minutes. It will now depart at eleven fifteen in the morning instead of ten forty five. Sorry for the inconvenience. Can I help you with anything else?\
"""

STT_WS_URL = "ws://live-stt.aionos.co:8504/ws"
TTS_BASE_URL = "http://172.174.38.86:8080"
TTS_PREBUFFER_MS = 0  # ms of audio buffered server-side before first chunk is sent


class TurnTracker:
    """Aggregates per-component latency for each conversation turn and prints a summary."""

    def __init__(self):
        self._num = 0
        self._t_start: Optional[float] = None
        self._t_flush_abs: Optional[float] = None
        self._t_ws_delta: Optional[float] = None
        self._t_first_audio: Optional[float] = None
        self._llm_ttfb: Optional[float] = None
        self._llm_total: Optional[float] = None
        self._llm_prompt_tokens = 0
        self._llm_completion_tokens = 0
        self._tts_idx = 0

    # ── STT hooks ──────────────────────────────────────────────────────────

    def stt_start(self) -> float:
        self._num += 1
        self._t_start = time.perf_counter()
        self._t_flush_abs = None
        self._t_ws_delta = None
        self._t_first_audio = None
        self._llm_ttfb = None
        self._llm_total = None
        self._llm_prompt_tokens = 0
        self._llm_completion_tokens = 0
        self._tts_idx = 0
        return self._t_start

    def stt_ws_connected(self):
        if self._t_start is not None:
            self._t_ws_delta = time.perf_counter() - self._t_start

    def stt_flush_sent(self):
        self._t_flush_abs = time.perf_counter()

    def stt_done(self, transcript: str, stt_total: float):
        server_ttfb = (time.perf_counter() - self._t_flush_abs) if self._t_flush_abs else 0.0
        ws_t = self._t_ws_delta or 0.0
        logger.info(
            f"\n{'━' * 64}\n"
            f"  TURN {self._num} | \"{transcript}\"\n"
            f"  STT    ws_connect={ws_t:.3f}s  server_TTFB={server_ttfb:.3f}s  total={stt_total:.3f}s"
        )

    # ── LLM hooks ──────────────────────────────────────────────────────────

    def llm_set_ttfb(self, ttfb: float):
        self._llm_ttfb = ttfb

    def llm_set_tokens(self, prompt: int, completion: int):
        self._llm_prompt_tokens = prompt
        self._llm_completion_tokens = completion

    def llm_done(self, total: float):
        self._llm_total = total
        logger.info(
            f"  LLM    TTFB={self._llm_ttfb or 0.0:.3f}s  total={total:.3f}s  "
            f"tokens={self._llm_prompt_tokens}p/{self._llm_completion_tokens}c"
        )

    # ── TTS hooks ──────────────────────────────────────────────────────────

    def tts_chunk_done(self, text: str, ttfb: float, total: float, chars: int, first_audio_abs: float):
        self._tts_idx += 1
        preview = (text[:48] + "…") if len(text) > 48 else text

        if self._t_start is not None and self._t_first_audio is None:
            self._t_first_audio = first_audio_abs
            e2e = first_audio_abs - self._t_start
            logger.info(f"  E2E    (stt_start → first_audio): {e2e:.3f}s  ◄")

        logger.info(
            f"  TTS[{self._tts_idx}]  \"{preview}\"\n"
            f"           chars={chars}  TTFB={ttfb:.3f}s  total={total:.3f}s"
        )

    def tts_greeting_chunk(self, text: str, ttfb: float, total: float, chars: int):
        """For the initial bot greeting before any user turn."""
        preview = (text[:48] + "…") if len(text) > 48 else text
        logger.info(
            f"\n{'━' * 64}\n"
            f"  TURN 0 (greeting)\n"
            f"  TTS    \"{preview}\"  chars={chars}  TTFB={ttfb:.3f}s  total={total:.3f}s"
        )


turn_tracker = TurnTracker()


class AionosLiveSTTService(SegmentedSTTService):
    """STT via WebSocket to live-stt.aionos.co:8504 (IntelliSTT Hinglish + Silero VAD).

    Streams int16 PCM extracted from pipecat's WAV segment, sends FLUSH to
    force immediate transcription, and waits for the is_final response.
    """

    # 44-byte WAV header + ~100 ms at 16 kHz 16-bit mono = ~3244 bytes
    _MIN_AUDIO_BYTES = 3300

    def __init__(self, *, ws_url: str, **kwargs):
        super().__init__(settings=STTSettings(model=None, language=None), **kwargs)
        self._ws_url = ws_url

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if len(audio) < self._MIN_AUDIO_BYTES:
            logger.debug(f"STT: skipping tiny audio clip ({len(audio)} bytes)")
            return

        # SegmentedSTTService wraps PCM in a WAV container — extract raw frames
        with wave.open(io.BytesIO(audio)) as wf:
            pcm_bytes = wf.readframes(wf.getnframes())

        try:
            await self.start_processing_metrics()
            t_start = turn_tracker.stt_start()

            async with websockets.connect(self._ws_url) as ws:
                turn_tracker.stt_ws_connected()

                # Stream PCM as int16 binary chunks (8 KB = 4096 samples @ 16 kHz)
                chunk_size = 8192
                for i in range(0, len(pcm_bytes), chunk_size):
                    await ws.send(pcm_bytes[i:i + chunk_size])

                # FLUSH bypasses server-side VAD and forces immediate transcription
                await ws.send("FLUSH")
                turn_tracker.stt_flush_sent()

                # Collect the is_final response (10 s safety timeout)
                text = ""

                async def _recv_final():
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("is_final"):
                            return msg.get("text", "").strip()
                    return ""

                try:
                    text = await asyncio.wait_for(_recv_final(), timeout=10.0)
                except asyncio.TimeoutError:
                    logger.warning("STT: timed out waiting for transcript")

                try:
                    await ws.send("END")
                except Exception:
                    pass

            await self.stop_processing_metrics()
            stt_total = time.perf_counter() - t_start

            if text:
                logger.debug(f"Transcription: [{text}]")
                turn_tracker.stt_done(text, stt_total)
                yield TranscriptionFrame(text, self._user_id, time_now_iso8601())

        except Exception as e:
            logger.error(f"STT WebSocket error: {e}")
            yield ErrorFrame(error=f"STT error: {e}")


class TimedGroqLLMService(GroqLLMService):
    """GroqLLMService wrapper that records TTFB, total processing time, and token counts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._t_llm_start: Optional[float] = None

    async def start_ttfb_metrics(self):
        self._t_llm_start = time.perf_counter()
        await super().start_ttfb_metrics()

    async def stop_ttfb_metrics(self):
        if self._t_llm_start is not None:
            turn_tracker.llm_set_ttfb(time.perf_counter() - self._t_llm_start)
        await super().stop_ttfb_metrics()

    async def stop_processing_metrics(self):
        if self._t_llm_start is not None:
            turn_tracker.llm_done(time.perf_counter() - self._t_llm_start)
        await super().stop_processing_metrics()

    async def start_llm_usage_metrics(self, tokens):
        if hasattr(tokens, "prompt_tokens"):
            turn_tracker.llm_set_tokens(tokens.prompt_tokens, tokens.completion_tokens)
        await super().start_llm_usage_metrics(tokens)


class LocalTTSService(TTSService):
    """TTS service backed by a self-hosted OpenAI-compatible /v1/audio/speech endpoint.

    Streams raw PCM audio back from the server and feeds frames into
    the pipeline. Resamples to the pipeline sample rate if the source differs.
    """

    _NATIVE_SAMPLE_RATE = 24000

    def __init__(
        self,
        *,
        base_url: str,
        voice: str = "hi_male",
        aiohttp_session: aiohttp.ClientSession,
        sample_rate: Optional[int] = None,
        buffer_ms: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model=None, voice=None, language=None),
            **kwargs,
        )
        self._base_url = base_url.rstrip("/")
        self._voice = voice
        self._session = aiohttp_session
        self._buffer_ms = buffer_ms
        self._resampler = create_stream_resampler()

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")

        payload = {
            "input": text,
            "voice": self._voice,
            "response_format": "pcm",
            "stream": True,
            **({"buffer_ms": self._buffer_ms} if self._buffer_ms is not None else {}),
        }

        try:
            t_start = time.perf_counter()
            t_first_chunk: Optional[float] = None

            async with self._session.post(
                f"{self._base_url}/v1/audio/speech", json=payload
            ) as r:
                if r.status != 200:
                    err = await r.text()
                    yield ErrorFrame(error=f"TTS error ({r.status}): {err}")
                    return

                await self.start_tts_usage_metrics(text)

                ttfb_stopped = False

                async for chunk in r.content.iter_chunked(4096):
                    if not chunk:
                        continue

                    if not ttfb_stopped:
                        t_first_chunk = time.perf_counter()
                        await self.stop_ttfb_metrics()
                        ttfb_stopped = True

                    audio_data = chunk
                    if self._NATIVE_SAMPLE_RATE != self.sample_rate:
                        audio_data = await self._resampler.resample(
                            audio_data, self._NATIVE_SAMPLE_RATE, self.sample_rate
                        )

                    yield TTSAudioRawFrame(audio_data, self.sample_rate, 1, context_id=context_id)

            t_total = time.perf_counter() - t_start
            tts_ttfb = (t_first_chunk - t_start) if t_first_chunk else 0.0

            if t_first_chunk is not None:
                if turn_tracker._t_start is not None:
                    turn_tracker.tts_chunk_done(text, tts_ttfb, t_total, len(text), t_first_chunk)
                else:
                    turn_tracker.tts_greeting_chunk(text, tts_ttfb, t_total, len(text))

        except Exception as e:
            yield ErrorFrame(error=f"TTS error: {e}")


async def run_bot2(webrtc_connection):
    pipecat_transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            audio_out_10ms_chunks=2,
        ),
    )
    logger.debug("🔌 [BOT] Transport initialized")

    async with aiohttp.ClientSession() as session:
        stt = AionosLiveSTTService(
            ws_url=STT_WS_URL,
        )

        tts = LocalTTSService(
            base_url=TTS_BASE_URL,
            voice="en_female",
            aiohttp_session=session,
            buffer_ms=TTS_PREBUFFER_MS,
        )

        llm = TimedGroqLLMService(
            api_key=os.getenv("GROQ_API_KEY"),
            model="meta-llama/llama-4-scout-17b-16e-instruct",
        )

        logger.debug("🤖 [BOT] LLM service initialized")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION,
            },
        ]

        context = OpenAILLMContext(messages=messages)
        context_aggregator = llm.create_context_aggregator(context)
        logger.debug("📊 [BOT] Context aggregator created")

        pipeline = Pipeline(
            [
                pipecat_transport.input(),
                stt,
                context_aggregator.user(),
                llm,
                tts,
                pipecat_transport.output(),
                context_aggregator.assistant(),
            ]
        )

        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,
                enable_usage_metrics=True,
                allow_interruptions=True,
            ),
        )

        @pipecat_transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Pipecat Client connected")
            await task.queue_frames([context_aggregator.user().get_context_frame()])

        @pipecat_transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Pipecat Client disconnected")
            await task.cancel()

        runner = PipelineRunner(handle_sigint=False)
        await runner.run(task)
