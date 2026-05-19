# Conversational Voice Agent — Complete Technical Reference

**Application:** Andrea — Aionos Airline Voice Assistant  
**Stack:** Pipecat · FastAPI · WebRTC · Silero VAD · AionosLiveSTT · Groq LLM · LocalTTS  
**Language:** Python 3.10  
**Last updated:** 2026-05-12

---

## Table of Contents

1. [Application Overview](#1-application-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Project Structure](#4-project-structure)
5. [Environment & Configuration](#5-environment--configuration)
6. [Server Layer — `server.py`](#6-server-layer--serverpy)
7. [Pipeline Layer — `agent_tools.py`](#7-pipeline-layer--agent_toolspy)
   - 7.1 [System Prompt & Constants](#71-system-prompt--constants)
   - 7.2 [TurnTracker Class](#72-turntracker-class)
   - 7.3 [AionosLiveSTTService Class (STT)](#73-aionosliveststservice-class-stt)
   - 7.4 [TimedGroqLLMService Class (LLM)](#74-timedgroqllmservice-class-llm)
   - 7.5 [LocalTTSService Class (TTS)](#75-localttservice-class-tts)
   - 7.6 [run_bot2 — Pipeline Assembly Function](#76-run_bot2--pipeline-assembly-function)
8. [Browser Client — `index.html`](#8-browser-client--indexhtml)
9. [End-to-End Pipeline Flow](#9-end-to-end-pipeline-flow)
   - 9.1 [Stage 1 — Audio Input & VAD](#91-stage-1--audio-input--vad)
   - 9.2 [Stage 2 — STT (Speech-to-Text)](#92-stage-2--stt-speech-to-text)
   - 9.3 [Stage 3 — Context Aggregation](#93-stage-3--context-aggregation)
   - 9.4 [Stage 4 — LLM Inference](#94-stage-4--llm-inference)
   - 9.5 [Stage 5 — TTS (Text-to-Speech)](#95-stage-5--tts-text-to-speech)
   - 9.6 [Stage 6 — Audio Output](#96-stage-6--audio-output)
10. [Data Formats at Every Stage](#10-data-formats-at-every-stage)
11. [Streaming Behaviour Per Component](#11-streaming-behaviour-per-component)
12. [Latency Analysis](#12-latency-analysis)
13. [Optimization Roadmap](#13-optimization-roadmap)
14. [API Reference](#14-api-reference)
15. [WebRTC & ICE Configuration](#15-webrtc--ice-configuration)
16. [Pipecat Framework Concepts](#16-pipecat-framework-concepts)
17. [Dependencies](#17-dependencies)
18. [Running the Application](#18-running-the-application)

---

## 1. Application Overview

**Andrea** is a real-time, fully-voice-interactive AI airline assistant. Users speak into a browser; Andrea transcribes the speech, generates a conversational response using an LLM, and speaks the reply back — all over WebRTC with typical end-to-end latency of 1.5–2.5 seconds.

**What it does:**
- Answers flight status queries (Hyderabad → Delhi, today's schedule)
- Looks up PNR (Passenger Name Record) booking status
- Handles English, Hindi, and Hinglish mixed-language queries
- Streams audio in real-time — bot starts speaking before synthesis is fully complete

**What it does NOT do (current scope):**
- Live database lookups (flight data is embedded in the system prompt)
- Authentication or multi-user session management
- Phone/SIP integration

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  Browser (index.html)                                               │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  WebRTC RTCPeerConnection                                    │   │
│  │  • getUserMedia() → microphone audio (Opus encoded)          │   │
│  │  • ontrack → <audio> element playback                        │   │
│  │  • /api/offer  POST → SDP offer/answer exchange              │   │
│  └──────────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────────┘
                             │ WebRTC / DTLS-SRTP (Opus audio)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  FastAPI Server  (server.py)  — port 7006                          │
│  • POST /api/offer  →  SmallWebRTCConnection.initialize()          │
│  • GET  /           →  serves index.html                           │
│  • pcs_map: Dict[pc_id, SmallWebRTCConnection]                     │
│  • BackgroundTask: run_bot2(pipecat_connection)                     │
└────────────────────────────┬────────────────────────────────────────┘
                             │ SmallWebRTCTransport (internal PCM frames)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Pipecat Pipeline  (agent_tools.py)                                │
│                                                                     │
│   SmallWebRTCTransport.input()                                      │
│       │ AudioRawFrame (int16 PCM, 16kHz, 20ms)                     │
│       ▼                                                             │
│   SileroVADAnalyzer  ──── VAD detects speech boundaries            │
│       │ WAV blob (full utterance)                                   │
│       ▼                                                             │
│   AionosLiveSTTService                                              │
│       │  ── WS→  ws://live-stt.aionos.co:8504/ws                  │
│       │ TranscriptionFrame(text)                                    │
│       ▼                                                             │
│   OpenAIUserContextAggregator  ── appends to chat history          │
│       │ LLMContextFrame([messages])                                 │
│       ▼                                                             │
│   TimedGroqLLMService                                               │
│       │  ── HTTPS→  api.groq.com  (llama-4-scout-17b)             │
│       │ TextFrame (streaming tokens)                                │
│       ▼                                                             │
│   LocalTTSService  (sentence aggregator + HTTP streaming)           │
│       │  ── HTTP→  172.174.38.86:8080/v1/audio/speech             │
│       │ TTSAudioRawFrame (int16 PCM chunks)                        │
│       ▼                                                             │
│   SmallWebRTCTransport.output()                                     │
│       │ Opus audio → WebRTC → Browser                              │
│       ▼                                                             │
│   OpenAIAssistantContextAggregator  ── saves reply to history      │
└─────────────────────────────────────────────────────────────────────┘
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
  ws://live-stt.aionos.co  api.groq.com  172.174.38.86:8080
  (IntelliSTT WebSocket)   (Groq LLM)   (Aionos TTS HTTP)
```

---

## 3. Technology Stack

| Layer | Technology | Details |
|-------|-----------|---------|
| Transport | WebRTC (SmallWebRTC) | Pipecat's lightweight WebRTC transport using `aiortc` |
| Web Server | FastAPI + Uvicorn | Async Python web framework, port 7006 |
| VAD | Silero VAD | PyTorch-based voice activity detection, runs locally |
| STT | Aionos IntelliSTT | Custom self-hosted WebSocket server, Hinglish-capable |
| LLM | Groq — `meta-llama/llama-4-scout-17b-16e-instruct` | Streaming chat completions via Groq API |
| TTS | Aionos TTS (self-hosted) | OpenAI-compatible `/v1/audio/speech` HTTP endpoint |
| Pipeline Orchestration | Pipecat v0.0.71 | Frame-based audio/AI pipeline framework |
| Language | Python 3.10 | |
| TURN/STUN | Coturn server at `voice-trainer.aionos.co:7005` | UDP + TCP TURN relay |
| HTTP Client | aiohttp | Async HTTP for TTS streaming |
| WebSocket Client | websockets v13 | Async WS for STT |

---

## 4. Project Structure

```
conversational/
├── server.py              # FastAPI server — WebRTC offer/answer, connection lifecycle
├── agent_tools.py         # Pipecat pipeline — all service classes + pipeline assembly
├── index.html             # Browser client — WebRTC UI, connects and plays audio
├── requirements.txt       # Python package dependencies (pinned versions)
├── .env                   # Runtime secrets (not committed)
├── .env.example           # Template for .env
├── README.md              # Quick-start and overview
├── PIPELINE_FLOW.md       # Deep-dive: data formats per pipeline stage
├── LATENCY_ANALYSIS.md    # Measured latency numbers and optimization strategies
├── instruction.md         # This file — complete technical reference
├── faqs_with_links.json   # (reference data, not currently wired into pipeline)
├── flight_status_data.csv # (reference data, not currently wired into pipeline)
├── pnr_database.db        # SQLite DB (not currently queried at runtime)
└── venv-convo/            # Python virtual environment (do not commit)
```

---

## 5. Environment & Configuration

### Environment Variables (`.env`)

| Variable | Required | Purpose |
|----------|----------|---------|
| `GROQ_API_KEY` | **Yes** | Groq API key for LLM inference |
| `GOOGLE_API_KEY` | Optional | Google Cloud STT/TTS (not used in current pipeline) |
| `SARVAM_API_KEY` | Optional | Sarvam AI alternate STT/TTS (not used currently) |
| `ELEVEN_LABS_API_KEY` | Optional | ElevenLabs TTS alternate (not used currently) |
| `PINECONE_API_KEY` | Optional | Pinecone vector DB (not used currently) |

### Hardcoded Service URLs (in `agent_tools.py`)

```python
STT_WS_URL   = "ws://live-stt.aionos.co:8504/ws"   # IntelliSTT WebSocket
TTS_BASE_URL = "http://172.174.38.86:8080"           # Aionos TTS HTTP server
TTS_PREBUFFER_MS = 0                                  # No server-side pre-buffering
```

### ICE Server Config (in `server.py`)

```python
ice_servers = [
    IceServer(urls="stun:voice-trainer.aionos.co:7005"),
    IceServer(urls="turn:voice-trainer.aionos.co:7005?transport=udp",
              username="coturn", credential="coturn@123"),
    IceServer(urls="turn:voice-trainer.aionos.co:7005?transport=tcp",
              username="coturn", credential="coturn@123"),
]
```

---

## 6. Server Layer — `server.py`

The server is the entry point. It handles HTTP requests and WebRTC signaling, then hands off each accepted connection to the Pipecat pipeline running in a background asyncio task.

### Key Globals

```python
app: FastAPI                              # FastAPI application instance
pcs_map: Dict[str, SmallWebRTCConnection] # Active connections keyed by pc_id
ice_servers: List[IceServer]              # STUN/TURN servers for ICE negotiation
```

### Endpoint: `POST /api/offer`

**Purpose:** WebRTC SDP offer/answer exchange. Called by the browser to set up a peer connection.

**Request body:**
```json
{
  "pc_id": "optional-existing-connection-id",
  "sdp": "<SDP offer string>",
  "type": "offer"
}
```

**Response:**
```json
{
  "pc_id": "<connection-id>",
  "sdp": "<SDP answer string>",
  "type": "answer"
}
```

**Logic:**

1. If `pc_id` is present and already in `pcs_map` → **renegotiate** (ICE restart, no new pipeline).
2. Otherwise → create a new `SmallWebRTCConnection`, initialize it with the SDP offer.
3. Register a `closed` event handler that removes the connection from `pcs_map` on disconnect.
4. Schedule `run_bot2(pipecat_connection)` as a `BackgroundTask` — this starts the full voice pipeline in a separate asyncio coroutine.
5. Return the SDP answer.

```python
@app.post("/api/offer")
async def offer(request: dict, background_tasks: BackgroundTasks):
    pc_id = request.get("pc_id")
    if pc_id and pc_id in pcs_map:
        # Renegotiation path (e.g., ICE restart)
        pipecat_connection = pcs_map[pc_id]
        await pipecat_connection.renegotiate(sdp=request["sdp"], type=request["type"])
    else:
        # New connection path
        pipecat_connection = SmallWebRTCConnection(ice_servers)
        await pipecat_connection.initialize(sdp=request["sdp"], type=request["type"])
        pipecat_connection.event_handler("closed")(handle_disconnected)
        background_tasks.add_task(run_bot2, pipecat_connection)
    answer = pipecat_connection.get_answer()
    pcs_map[answer["pc_id"]] = pipecat_connection
    return answer
```

### Endpoint: `GET /`

Serves `index.html` directly via `FileResponse`. No templating.

### Lifecycle (`lifespan`)

On app shutdown, all active peer connections are gracefully disconnected:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    coros = [pc.disconnect() for pc in pcs_map.values()]
    await asyncio.gather(*coros)
    pcs_map.clear()
```

### Server Start

```
uvicorn app  --host 0.0.0.0  --port 7006
```

Logging verbosity is controlled by `--verbose` (`-v`) flag:
- No flag → `DEBUG` level
- `-v` → `TRACE` level (Pipecat internal frame tracing)

---

## 7. Pipeline Layer — `agent_tools.py`

This is the core of the application. It contains all custom service classes, the `TurnTracker` latency measurement utility, and the `run_bot2` function that assembles and runs the full Pipecat pipeline.

---

### 7.1 System Prompt & Constants

```python
SYSTEM_INSTRUCTION = """
You are Andrea, a helpful airline voice assistant...
"""
```

The system prompt contains:
- **Persona:** "Andrea", airline voice assistant
- **Greeting instruction:** Opens with "Hi, I am Andrea. How can I help you today?"
- **Voice-specific guidelines:** No markdown, no lists, numbers as words, speak in user's language
- **Embedded flight data:** 4 Hyderabad→Delhi flights with status, times, duration
- **Embedded PNR data:** 4 PNR records with passenger name, flight, seat, meal, status
- **Few-shot examples:** 3 example user→Andrea exchanges demonstrating correct response style

This data is injected as the system message; there is no live database query at runtime.

---

### 7.2 TurnTracker Class

**File:** `agent_tools.py:79`  
**Purpose:** Aggregates per-component latency for each conversation turn and prints a structured summary to the terminal.

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  TURN 2 | "How are you today?"
  STT    ws_connect=0.032s  server_TTFB=0.141s  total=0.449s
  LLM    TTFB=0.634s  total=0.749s  tokens=129p/49c
  E2E    (stt_start → first_audio): 2.507s  ◄
  TTS[1]  "I'm doing well, thank you for asking!"
           chars=37  TTFB=1.215s  total=1.217s
```

There is a single global instance: `turn_tracker = TurnTracker()` (line 167).

#### Instance Variables

| Variable | Type | Description |
|----------|------|-------------|
| `_num` | `int` | Turn counter (incremented on each `stt_start()`) |
| `_t_start` | `Optional[float]` | `perf_counter()` timestamp when STT processing began |
| `_t_flush_abs` | `Optional[float]` | `perf_counter()` when FLUSH was sent to STT server |
| `_t_ws_delta` | `Optional[float]` | Seconds from STT start to WebSocket connect |
| `_t_first_audio` | `Optional[float]` | `perf_counter()` when first TTS audio chunk arrived |
| `_llm_ttfb` | `Optional[float]` | LLM time-to-first-token in seconds |
| `_llm_total` | `Optional[float]` | LLM total processing time in seconds |
| `_llm_prompt_tokens` | `int` | Input token count from LLM usage metrics |
| `_llm_completion_tokens` | `int` | Output token count from LLM usage metrics |
| `_tts_idx` | `int` | Index of current TTS sentence chunk within this turn |

#### Methods

| Method | Called by | Purpose |
|--------|-----------|---------|
| `stt_start() → float` | `AionosLiveSTTService.run_stt()` | Increments turn counter, resets all per-turn state, returns start timestamp |
| `stt_ws_connected()` | `run_stt()` after WS connect | Records WS connection delta time |
| `stt_flush_sent()` | `run_stt()` after sending FLUSH | Records absolute timestamp of FLUSH send |
| `stt_done(transcript, stt_total)` | `run_stt()` on transcript | Logs STT summary (ws_connect, server_TTFB, total) |
| `llm_set_ttfb(ttfb)` | `TimedGroqLLMService.stop_ttfb_metrics()` | Stores LLM TTFB |
| `llm_set_tokens(prompt, completion)` | `TimedGroqLLMService.start_llm_usage_metrics()` | Stores token counts |
| `llm_done(total)` | `TimedGroqLLMService.stop_processing_metrics()` | Logs LLM summary |
| `tts_chunk_done(text, ttfb, total, chars, first_audio_abs)` | `LocalTTSService.run_tts()` | Logs per-sentence TTS stats; computes E2E on first chunk |
| `tts_greeting_chunk(text, ttfb, total, chars)` | `LocalTTSService.run_tts()` | Logs TTS stats for the initial bot greeting (turn 0) |

**E2E measurement:** `tts_chunk_done` records E2E the first time `_t_first_audio` is set (i.e., first TTS audio from first sentence of this turn). E2E = `first_audio_abs - _t_start`.

---

### 7.3 AionosLiveSTTService Class (STT)

**File:** `agent_tools.py:170`  
**Base class:** `pipecat.services.stt_service.SegmentedSTTService`  
**External service:** `ws://live-stt.aionos.co:8504/ws` (Aionos IntelliSTT)

This class receives a complete audio utterance (already segmented by Silero VAD) and returns a transcript.

#### Why `SegmentedSTTService`?

`SegmentedSTTService` is the Pipecat base class for STT that works on **complete utterances**, not streaming audio. It:
1. Listens for `AudioRawFrame` frames during speech (from VAD).
2. On `UserStoppedSpeakingFrame`, assembles all buffered frames into a WAV blob.
3. Calls the subclass's `run_stt(audio: bytes)` with the full WAV.

This is a **non-streaming** STT design — higher accuracy but adds the VAD trailing silence wait.

#### Class-Level Constants

```python
_MIN_AUDIO_BYTES = 3300  # ~44 byte WAV header + ~100ms audio. Clips shorter than this are skipped.
```

#### Constructor

```python
def __init__(self, *, ws_url: str, **kwargs):
    super().__init__(settings=STTSettings(model=None, language=None), **kwargs)
    self._ws_url = ws_url
```

Passes `model=None` and `language=None` because the Aionos STT server is stateless — it auto-detects Hinglish.

#### Method: `run_stt(audio: bytes) → AsyncGenerator[Frame, None]`

This is the core STT implementation. Called by the base class with a WAV blob.

```
Step 1 — Guard: skip clips shorter than _MIN_AUDIO_BYTES (noise)

Step 2 — Strip WAV header
  wave.open(io.BytesIO(audio)) → wf.readframes(wf.getnframes()) → raw int16 PCM bytes

Step 3 — Start metrics + TurnTracker
  await self.start_processing_metrics()
  t_start = turn_tracker.stt_start()

Step 4 — Open WebSocket (new connection per utterance)
  async with websockets.connect(self._ws_url) as ws:
      turn_tracker.stt_ws_connected()

Step 5 — Stream PCM to STT server
  chunk_size = 8192 bytes (= 4096 int16 samples = ~256ms at 16kHz)
  for i in range(0, len(pcm_bytes), 8192):
      await ws.send(pcm_bytes[i:i+8192])   # binary message

Step 6 — Send FLUSH (text command)
  await ws.send("FLUSH")
  turn_tracker.stt_flush_sent()
  # FLUSH bypasses server-side VAD → forces immediate transcription

Step 7 — Wait for is_final (10s timeout)
  async for raw in ws:
      msg = json.loads(raw)
      if msg.get("is_final"):
          text = msg.get("text", "").strip()
          break
  # Partial {"is_final": false} messages are discarded

Step 8 — Close
  await ws.send("END")

Step 9 — Yield result frame
  yield TranscriptionFrame(text, self._user_id, time_now_iso8601())
```

**Error handling:** Any exception yields `ErrorFrame(error=f"STT error: {e}")`.

**Minimum audio guard:** Audio blobs shorter than 3300 bytes are silently skipped with a debug log. This prevents spurious STT calls for background noise clicks detected by VAD.

---

### 7.4 TimedGroqLLMService Class (LLM)

**File:** `agent_tools.py:245`  
**Base class:** `pipecat.services.groq.llm.GroqLLMService`  
**External service:** Groq API — `meta-llama/llama-4-scout-17b-16e-instruct`

This is a thin wrapper around Pipecat's `GroqLLMService` that hooks into its internal metrics callbacks to record timing data into `TurnTracker`.

#### Constructor

```python
def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._t_llm_start: Optional[float] = None
```

No additional state beyond a start timestamp.

#### Overridden Methods

**`start_ttfb_metrics()`**
```python
async def start_ttfb_metrics(self):
    self._t_llm_start = time.perf_counter()
    await super().start_ttfb_metrics()
```
Called by Pipecat base when the LLM API call begins. Records start time.

**`stop_ttfb_metrics()`**
```python
async def stop_ttfb_metrics(self):
    if self._t_llm_start is not None:
        turn_tracker.llm_set_ttfb(time.perf_counter() - self._t_llm_start)
    await super().stop_ttfb_metrics()
```
Called when the first LLM token arrives. Computes and stores TTFB.

**`stop_processing_metrics()`**
```python
async def stop_processing_metrics(self):
    if self._t_llm_start is not None:
        turn_tracker.llm_done(time.perf_counter() - self._t_llm_start)
    await super().stop_processing_metrics()
```
Called when LLM streaming is fully complete. Logs total LLM time.

**`start_llm_usage_metrics(tokens)`**
```python
async def start_llm_usage_metrics(self, tokens):
    if hasattr(tokens, "prompt_tokens"):
        turn_tracker.llm_set_tokens(tokens.prompt_tokens, tokens.completion_tokens)
    await super().start_llm_usage_metrics(tokens)
```
Called with token usage from the Groq response. Stores prompt and completion counts.

#### LLM Configuration (set in `run_bot2`)

```python
llm = TimedGroqLLMService(
    api_key=os.getenv("GROQ_API_KEY"),
    model="meta-llama/llama-4-scout-17b-16e-instruct",
)
```

No temperature or other parameters set — Pipecat uses Groq's defaults. The model is `llama-4-scout-17b-16e-instruct`, a fast 17B Llama 4 Scout model with 16 expert routing, optimized for low-latency inference on Groq's hardware.

---

### 7.5 LocalTTSService Class (TTS)

**File:** `agent_tools.py:272`  
**Base class:** `pipecat.services.tts_service.TTSService`  
**External service:** `http://172.174.38.86:8080/v1/audio/speech` (OpenAI-compatible)

This class calls a self-hosted TTS HTTP server that accepts text and returns raw PCM audio. The response is streamed — audio chunks are yielded as they arrive from the HTTP response body, allowing the user to hear the beginning of the response while synthesis continues.

#### Class-Level Constants

```python
_NATIVE_SAMPLE_RATE = 24000  # TTS server outputs audio at 24kHz
```

#### Constructor

```python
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
        push_start_frame=True,   # Sends TTSStartedFrame upstream before audio
        push_stop_frames=True,   # Sends TTSStoppedFrame upstream after audio
        settings=TTSSettings(model=None, voice=None, language=None),
        **kwargs,
    )
    self._base_url = base_url.rstrip("/")
    self._voice = voice
    self._session = aiohttp_session   # Shared aiohttp session
    self._buffer_ms = buffer_ms        # Optional server pre-buffer in ms
    self._resampler = create_stream_resampler()
```

**Important:** The `aiohttp.ClientSession` is passed in and shared across all TTS calls within a session. This avoids re-creating the TCP connection pool on every utterance.

#### Method: `run_tts(text, context_id) → AsyncGenerator[Frame, None]`

This is decorated with `@traced_tts` (Pipecat tracing).

```
Step 1 — Build POST payload
  {
    "input": text,           # Sentence to synthesize
    "voice": "en_female",    # Voice ID
    "response_format": "pcm", # Request raw PCM (no WAV header)
    "stream": true            # Stream response
  }

Step 2 — POST to TTS endpoint
  async with session.post(f"{base_url}/v1/audio/speech", json=payload) as r:

Step 3 — Check response status (non-200 → ErrorFrame)

Step 4 — Start TTS usage metrics (character count)
  await self.start_tts_usage_metrics(text)

Step 5 — Stream HTTP chunks (4096 bytes each)
  async for chunk in r.content.iter_chunked(4096):

Step 6 — On first chunk: stop TTFB metrics
  if not ttfb_stopped:
      t_first_chunk = time.perf_counter()
      await self.stop_ttfb_metrics()
      ttfb_stopped = True

Step 7 — Resample if needed
  if _NATIVE_SAMPLE_RATE (24000) != pipeline sample_rate:
      audio_data = await self._resampler.resample(audio_data, 24000, sample_rate)

Step 8 — Yield audio frame
  yield TTSAudioRawFrame(audio_data, self.sample_rate, 1, context_id=context_id)
  # One frame per HTTP chunk (~4096 bytes of int16 PCM)

Step 9 — Log metrics to TurnTracker
  turn_tracker.tts_chunk_done(text, tts_ttfb, t_total, len(text), t_first_chunk)
  # or tts_greeting_chunk() if this is the initial bot greeting (turn_tracker._t_start is None)
```

#### How Sentence Aggregation Works (Base Class Behavior)

`TTSService` (base class) does **not** call `run_tts()` for every LLM token. It buffers incoming `TextFrame` tokens and waits for a sentence boundary character (`.`, `!`, `?`). When detected:
- `run_tts(complete_sentence, context_id)` is called
- This triggers one HTTP POST per sentence
- Multiple sentences → multiple sequential HTTP calls

**Key benefit:** TTS synthesis for sentence 1 begins while the LLM is still generating sentence 2. This overlaps LLM and TTS latency.

#### Voice Used

```python
tts = LocalTTSService(
    base_url=TTS_BASE_URL,
    voice="en_female",    # English female voice
    ...
)
```

Other available voices (from the server's documentation): `hi_male`, `hi_female`, `en_male`, `en_female`.

---

### 7.6 run_bot2 — Pipeline Assembly Function

**File:** `agent_tools.py:365`  
**Signature:** `async def run_bot2(webrtc_connection: SmallWebRTCConnection)`

This is the top-level coroutine that assembles and runs the complete Pipecat pipeline for one WebRTC session. It is run as a `BackgroundTask` in FastAPI, one instance per connected browser tab.

#### Full Implementation Walkthrough

```python
async def run_bot2(webrtc_connection):

    # 1. Create WebRTC transport
    pipecat_transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,     # Receive mic audio
            audio_out_enabled=True,    # Send synthesized audio
            vad_analyzer=SileroVADAnalyzer(),  # VAD runs inside transport
            audio_out_10ms_chunks=2,   # 20ms output buffer
        ),
    )

    # 2. Create aiohttp session (shared across all TTS calls for this session)
    async with aiohttp.ClientSession() as session:

        # 3. Instantiate service classes
        stt = AionosLiveSTTService(ws_url=STT_WS_URL)
        tts = LocalTTSService(
            base_url=TTS_BASE_URL,
            voice="en_female",
            aiohttp_session=session,
            buffer_ms=TTS_PREBUFFER_MS,  # 0 ms
        )
        llm = TimedGroqLLMService(
            api_key=os.getenv("GROQ_API_KEY"),
            model="meta-llama/llama-4-scout-17b-16e-instruct",
        )

        # 4. Set up conversation context
        messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
        context = OpenAILLMContext(messages=messages)
        context_aggregator = llm.create_context_aggregator(context)
        # context_aggregator.user()      → OpenAIUserContextAggregator
        # context_aggregator.assistant() → OpenAIAssistantContextAggregator

        # 5. Assemble pipeline (order matters — frames flow left to right)
        pipeline = Pipeline([
            pipecat_transport.input(),       # WebRTC → AudioRawFrame
            stt,                             # AudioRawFrame → TranscriptionFrame
            context_aggregator.user(),       # TranscriptionFrame → LLMContextFrame
            llm,                             # LLMContextFrame → TextFrame (streaming)
            tts,                             # TextFrame → TTSAudioRawFrame (streaming)
            pipecat_transport.output(),      # TTSAudioRawFrame → WebRTC
            context_aggregator.assistant(),  # Saves full reply to context history
        ])

        # 6. Create pipeline task with metrics enabled
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,        # Per-component timing
                enable_usage_metrics=True,  # Token counts
                allow_interruptions=True,   # User can interrupt bot mid-speech
            ),
        )

        # 7. Event: client connected → trigger greeting
        @pipecat_transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Pipecat Client connected")
            await task.queue_frames([context_aggregator.user().get_context_frame()])
            # Queuing the context frame with only the system prompt causes the LLM
            # to generate the opening greeting ("Hi, I am Andrea...")

        # 8. Event: client disconnected → cancel task
        @pipecat_transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Pipecat Client disconnected")
            await task.cancel()

        # 9. Run pipeline (blocking until disconnected)
        runner = PipelineRunner(handle_sigint=False)
        await runner.run(task)
```

#### Greeting Mechanism

When the client connects, `get_context_frame()` is called on the user context aggregator. This produces an `LLMContextFrame` with just the system message (no user turn yet). The LLM receives this and generates the greeting per the instruction: *"Hi, I am Andrea. How can I help you today?"* This greeting goes through TTS and plays in the user's browser within the first ~2s of connection.

#### Interruption Handling

`allow_interruptions=True` enables Pipecat's built-in interruption logic: if the user starts speaking while the bot is mid-sentence, the bot's audio playback stops and the pipeline resets to process the new user input.

---

## 8. Browser Client — `index.html`

A single-file HTML + vanilla JavaScript WebRTC client. No frameworks, no build step.

### UI Components

| Element | ID | Purpose |
|---------|-----|---------|
| Connect/disconnect button | `connect-btn` | Starts/stops WebRTC session |
| Status indicator | `status` | Shows: Ready / Connecting / Connected & Listening |
| Microphone icon | `mic-icon` | Pulses while connected |
| Wave animation | `wave-container` | 5 animated bars shown while connected |
| Hidden audio element | `audio-el` | `autoplay` — plays bot speech |

### Key JavaScript Functions

#### `createSmallWebRTCConnection(audioTrack)`

1. Creates `RTCPeerConnection` with STUN/TURN servers.
2. Adds audio transceiver (`sendrecv`) + video transceiver (`sendrecv`, required by SmallWebRTC protocol).
3. Sets `ontrack` to pipe received audio to `<audio>` element.
4. Creates SDP offer → waits for ICE gathering → POSTs to `/api/offer`.
5. Sets remote description from SDP answer.

```javascript
const pc = new RTCPeerConnection({ iceServers })
pc.ontrack = e => audioEl.srcObject = e.streams[0]
pc.addTransceiver(audioTrack, { direction: 'sendrecv' })
pc.addTransceiver('video', { direction: 'sendrecv' })
await pc.setLocalDescription(await pc.createOffer())
await waitForIceGatheringComplete(pc)
const answer = await fetch('/api/offer', { method: 'POST', body: JSON.stringify(offer) }).json()
await pc.setRemoteDescription(answer)
```

#### `waitForIceGatheringComplete(pc, timeoutMs=2000)`

Waits for `iceGatheringState === 'complete'` or a 2s timeout. This ensures all ICE candidates are gathered before the SDP offer is sent, enabling server-side candidate selection without trickle ICE.

#### `connect()` / `disconnect()`

- `connect()` → calls `getUserMedia({audio: true})` → `createSmallWebRTCConnection()`
- `disconnect()` → `peerConnection.close()`
- State is tracked by `connected: boolean` and `peerConnection: RTCPeerConnection | null`

#### UI State Machine

```
INITIAL: _onDisconnected() → red indicator, "Ready to Connect", ▶ button
CLICK ▶: _onConnecting()   → yellow indicator, "Connecting...", ⏸ button
SUCCESS:  _onConnected()   → blue indicator, "Connected & Listening", ⏹ button, mic+wave active
CLICK ⏹: _onDisconnected()
```

---

## 9. End-to-End Pipeline Flow

One complete turn (user speaks → bot replies):

```
Browser mic
    │ getUserMedia() → Opus encoded, 48kHz stereo (browser native)
    │
    ▼ [WebRTC DTLS-SRTP tunnel]
    │
SmallWebRTCTransport.input()
    │ Opus decode → int16 PCM, 16kHz, mono, 20ms frames (~640 bytes)
    │ Each 20ms AudioRawFrame sent downstream continuously
    │
    ▼ [SileroVADAnalyzer inside transport]
    │ Runs on every AudioRawFrame
    │ Detects UserStartedSpeakingFrame → SegmentedSTTService starts buffering
    │ Detects UserStoppedSpeakingFrame → SegmentedSTTService packages WAV
    │
AionosLiveSTTService.run_stt(wav_bytes)
    │ Strips WAV header → raw int16 PCM
    │ Opens WebSocket to ws://live-stt.aionos.co:8504/ws
    │ Streams PCM in 8192-byte binary chunks
    │ Sends "FLUSH" text command
    │ Waits for {"text": "...", "is_final": true}
    │ Sends "END"
    │ Yields TranscriptionFrame(text, user_id, timestamp)
    │
OpenAIUserContextAggregator
    │ Receives TranscriptionFrame
    │ Appends {"role": "user", "content": transcript} to messages list
    │ Emits LLMContextFrame([system_msg, ...turns..., user_msg])
    │
TimedGroqLLMService
    │ POST https://api.groq.com/openai/v1/chat/completions (stream=true)
    │ Receives SSE: data: {"choices":[{"delta":{"content":"Hello"}}]}
    │ Yields TextFrame("Hello"), TextFrame("!"), TextFrame(" How"), ...
    │ When complete: LLMFullResponseEndFrame
    │
LocalTTSService  [sentence aggregator inside base class]
    │ Buffers TextFrame tokens until sentence boundary (., !, ?)
    │ On boundary: calls run_tts(sentence, context_id)
    │   POST http://172.174.38.86:8080/v1/audio/speech
    │   {"input": "Hello!", "voice": "en_female", "response_format": "pcm", "stream": true}
    │   Streams 4096-byte HTTP chunks → resample 24kHz→16kHz if needed
    │   Yields TTSAudioRawFrame(pcm_bytes, 16000, 1, context_id)
    │
SmallWebRTCTransport.output()
    │ Receives TTSAudioRawFrame
    │ Encodes PCM → Opus
    │ Sends over WebRTC to browser
    │
Browser <audio autoplay>
    │ Decodes Opus → plays audio in real-time
    │
OpenAIAssistantContextAggregator
    │ Collects all TextFrame tokens from LLM
    │ Appends {"role": "assistant", "content": full_reply} to messages
    │ (context is now ready for next turn)
```

---

### 9.1 Stage 1 — Audio Input & VAD

**Component:** `SmallWebRTCTransport.input()` + `SileroVADAnalyzer`

The browser sends Opus-encoded audio over WebRTC. The Pipecat transport decodes it into raw PCM frames.

**Audio format at transport output:**
```
int16 PCM, 16 kHz, mono
20ms per AudioRawFrame
~640 bytes per frame
```

**SileroVAD parameters (Pipecat defaults):**

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `confidence` | 0.7 | Min model confidence to classify as speech |
| `start_secs` | 0.2s | How long speech must be sustained before declaring started |
| `stop_secs` | 0.2s | How long silence must be sustained before declaring end of speech |
| `min_volume` | 0.6 | Minimum audio level to consider |

VAD runs on every 20ms frame. When it detects `UserStoppedSpeakingFrame`, the `SegmentedSTTService` base class packages all buffered frames into a WAV container:

**WAV format passed to `run_stt()`:**
```
44-byte RIFF header (standard PCM WAV)
  + int16 PCM body at 16kHz, mono
Minimum ~3300 bytes (~100ms of audio + header)
```

---

### 9.2 Stage 2 — STT (Speech-to-Text)

**Service:** `AionosLiveSTTService`  
**External:** `ws://live-stt.aionos.co:8504/ws`  
**Streaming model:** Non-streaming (one request/response per utterance)

See [Section 7.3](#73-aionosliveststservice-class-stt) for full implementation details.

**Wire protocol summary:**

```
Client → Server (binary): raw int16 PCM in 8192-byte chunks
Client → Server (text):   "FLUSH"  (force transcription)
Client → Server (text):   "END"    (close cleanly)

Server → Client (JSON):   {"text": "partial...", "is_final": false}  [ignored]
                          {"text": "Hello.", "is_final": true}        [used]
```

**Output frame:** `TranscriptionFrame(text="Hello.", user_id=..., timestamp=ISO8601)`

---

### 9.3 Stage 3 — Context Aggregation

**Component:** `OpenAIUserContextAggregator` (created via `llm.create_context_aggregator(context)`)

The aggregator maintains the full conversation history as an OpenAI-format messages list:

```python
messages = [
    {"role": "system",    "content": SYSTEM_INSTRUCTION},
    {"role": "assistant", "content": "Hi, I am Andrea. How can I help you today?"},
    {"role": "user",      "content": "What flights are there?"},
    {"role": "assistant", "content": "We have four flights today..."},
    {"role": "user",      "content": "What is the status of PNR BXK4T2RQ?"},
    # ← new user turn appended here
]
```

Emits `LLMContextFrame` with the full messages list.

**Note on ~0.5s STT→LLM gap:** There is a consistent ~505ms delay between when the STT transcript is ready and when the LLM API call starts. This comes from:
1. VAD `stop_secs=0.2s` (200ms trailing silence wait — happens before `run_stt` is even called)
2. `SegmentedSTTService` internal WAV assembly overhead
3. Async frame propagation through the pipeline

---

### 9.4 Stage 4 — LLM Inference

**Service:** `TimedGroqLLMService`  
**Model:** `meta-llama/llama-4-scout-17b-16e-instruct`  
**API:** Groq `https://api.groq.com/openai/v1/chat/completions`  
**Streaming model:** Fully streaming (SSE tokens)

**Request format:**
```json
{
  "model": "meta-llama/llama-4-scout-17b-16e-instruct",
  "messages": [{"role": "system", "content": "..."}, ...],
  "stream": true
}
```

**Response (SSE):**
```
data: {"choices": [{"delta": {"content": "Hello"}}]}
data: {"choices": [{"delta": {"content": "!"}}]}
...
data: [DONE]
```

Each SSE event produces one `TextFrame` emitted immediately downstream. The TTS sentence aggregator starts receiving tokens while the LLM is still generating.

---

### 9.5 Stage 5 — TTS (Text-to-Speech)

**Service:** `LocalTTSService`  
**Endpoint:** `http://172.174.38.86:8080/v1/audio/speech`  
**Streaming model:** Hybrid (non-streaming text input, streaming audio output)

**Sentence aggregation:** `TTSService` base class waits for `.`, `!`, or `?` before calling `run_tts()`.

**Request format:**
```json
{
  "input": "Hello! How can I help you?",
  "voice": "en_female",
  "response_format": "pcm",
  "stream": true
}
```

**Response:** Streaming HTTP body, raw int16 PCM at 24kHz, mono.  
**Resampling:** 24kHz → 16kHz if pipeline sample rate is 16kHz.  
**Chunk size:** 4096 bytes per `TTSAudioRawFrame`.

---

### 9.6 Stage 6 — Audio Output

**Component:** `SmallWebRTCTransport.output()`  
**Input:** `TTSAudioRawFrame(int16 PCM, 16kHz, mono)`  
**Output:** Opus audio packets over WebRTC DTLS-SRTP to browser

The output transport encodes PCM to Opus and streams to the browser in real-time. Audio begins playing before the TTS synthesis is fully complete.

`OpenAIAssistantContextAggregator` runs in parallel, collecting all `TextFrame` tokens and saving the complete assistant reply to conversation history once `LLMFullResponseEndFrame` arrives.

---

## 10. Data Formats at Every Stage

```
Stage                        Format
─────────────────────────────────────────────────────────────────────────
Browser mic                  Opus, 48kHz stereo (browser native)
WebRTC wire                  DTLS-SRTP, Opus codec
Transport decode output      AudioRawFrame: int16 PCM, 16kHz, mono, 20ms / ~640 bytes
VAD output (on speech end)   WAV blob: 44-byte RIFF header + int16 PCM, 16kHz, mono
STT → WS server              Binary: raw int16 PCM, 8192 bytes/message
STT → WS server (control)    Text: "FLUSH", "END"
WS server → STT              JSON: {"text":"...", "is_final": bool}
STT output                   TranscriptionFrame(text, user_id, timestamp)
Context aggregator output    LLMContextFrame([{role, content}, ...])
LLM → Groq API               JSON POST: {model, messages, stream:true}
Groq API → LLM               SSE: data: {"choices":[{"delta":{"content":"tok"}}]}
LLM output                   TextFrame(text) per token, LLMFullResponseEndFrame
TTS sentence buffer output   Sentence string (complete sentence)
TTS → HTTP server            JSON POST: {input, voice, response_format:"pcm", stream:true}
HTTP server → TTS            Streaming HTTP: int16 PCM, 24kHz, mono, 4096 bytes/chunk
TTS output                   TTSAudioRawFrame(bytes, 16000, 1, context_id)
Transport output             Opus audio, WebRTC to browser
Browser playback             <audio autoplay> decodes Opus
Context save                 {"role":"assistant","content":"full reply"} appended to messages
```

---

## 11. Streaming Behaviour Per Component

| Stage | Input | Output | Streaming? |
|-------|-------|--------|-----------|
| Browser → Transport | Continuous Opus | 20ms PCM frames | Fully streaming |
| VAD → STT | 20ms PCM frames | Full WAV blob | **Non-streaming** (waits for utterance end) |
| STT → WS server (upload) | Full PCM | 8KB binary chunks | Streaming upload |
| WS server → STT | Partial + final JSON | is_final response | **Non-streaming** (waits for final) |
| LLM (Groq) | Full messages list | SSE token stream | **Fully streaming** |
| LLM → TTS aggregator | Token stream | Sentence string | **Non-streaming per sentence** |
| TTS → HTTP server | Sentence string | Streaming PCM | Streaming response |
| TTS → Transport | PCM chunks | PCM frames | Streaming |
| Transport → Browser | PCM frames | Opus packets | Fully streaming |

---

## 12. Latency Analysis

Measured from a live 7-turn session (English + Hindi + Hinglish).  
**Metric definition:** E2E = time from `UserStoppedSpeakingFrame` to first audio sample reaching the browser.

### Per-Turn E2E Latency

| Turn | Utterance | E2E |
|------|-----------|-----|
| 1 | "Hello." | 1.527s |
| 2 | "How are you today?" | 2.507s |
| 3 | "Ok." | 2.453s |
| 4 | "So." | 2.303s |
| 5 | "Hello." (again) | 1.765s |
| 6 | "Mujhe hain na bolie." | 2.259s |
| 7 | "Who is narendr modi?" | 2.240s |
| **Avg** | | **2.150s** |
| **Min** | | **1.527s** |
| **Max** | | **2.507s** |

### Per-Component Breakdown

| Component | Avg | Min | Max | % of E2E |
|-----------|-----|-----|-----|-----------|
| STT WS connect | ~0.032s | 0.020s | 0.050s | 1% |
| STT server TTFB | ~0.141s | 0.120s | 0.160s | 7% |
| STT total | 0.325s | 0.302s | 0.355s | 15% |
| **STT→LLM gap** | **0.505s** | 0.504s | 0.506s | **23%** |
| LLM TTFB | 0.313s | 0.097s | 0.634s | 15% |
| LLM total | 0.393s | 0.147s | 0.749s | 18% |
| **TTS TTFB** | **1.164s** | 0.656s | 1.433s | **54%** |

### Root Causes

1. **TTS dominates (~54%)** — self-hosted TTS at `172.174.38.86:8080` synthesizes the full sentence before streaming, leading to 0.7–1.4s TTFB.
2. **STT→LLM gap is a hidden ~0.5s cost** — VAD trailing silence (0.2s) + context aggregator async overhead.
3. **New WebSocket per utterance** — TCP handshake adds ~30–50ms per turn.
4. **Sentence-level TTS** — synthesis doesn't start until a full sentence is aggregated from LLM output.

---

## 13. Optimization Roadmap

### Priority 1 — Replace TTS (~700ms–1000ms saved)

**Current avg TTFB: 1.164s → Target: < 200ms**

Options:
- **Cartesia Sonic** — ~150–200ms TTFB, native Pipecat `CartesiaTTSService`
- **ElevenLabs Turbo v2** — ~250ms TTFB, native Pipecat integration
- **Fix self-hosted server** — make it stream PCM after < 300ms without waiting for full synthesis

### Priority 2 — Fix STT→LLM Pipeline Gap (~400ms saved)

**Current: ~505ms → Target: < 100ms**

- Investigate `SegmentedSTTService` assembly overhead
- Check `OpenAIUserContextAggregator` batching/debounce
- Consider true streaming STT (send audio in real-time, get partials)

### Priority 3 — Persistent STT WebSocket (~50ms–100ms saved)

**Current: new WS per utterance → Target: keep alive**

```python
# In AionosLiveSTTService.__init__:
self._ws: Optional[websockets.WebSocketClientProtocol] = None

# In run_stt: reuse self._ws, reconnect on error
```

### Priority 4 — LLM→TTS Streaming Overlap (~300ms–500ms saved)

**Current: TTS waits for full sentence → Target: fire on first 3–5 words**

- Lower `min_sentence_length` in TTSService base class
- Add a word-count trigger (fire TTS after N tokens regardless of punctuation)

### Priority 5 — VAD `stop_secs` Tuning (~100ms saved)

**Current: `stop_secs=0.2` → Try: `stop_secs=0.1`**

Risk: may cut off slower speakers or mid-sentence Hindi pauses.

### Priority 6 — Co-locate All Services (~50ms–200ms saved)

Run STT + TTS on the same machine as the pipeline server to eliminate network RTT.

### Projected Results After All Optimizations

| Component | Current | After Optimization |
|-----------|---------|-------------------|
| STT total | 0.325s | 0.300s |
| STT→LLM gap | 0.505s | 0.100s |
| LLM TTFB | 0.313s | 0.200s |
| TTS TTFB | 1.164s | 0.200s |
| Pipeline overhead | ~0.100s | ~0.050s |
| **E2E total** | **~2.15s** | **~0.85s** |

---

## 14. API Reference

### `POST /api/offer`

WebRTC SDP offer/answer exchange. Starts the voice pipeline.

**Request:**
```json
{
  "pc_id": "optional-string",
  "sdp": "<SDP offer string>",
  "type": "offer"
}
```

- If `pc_id` is present and active → renegotiates existing connection (no new pipeline)
- If `pc_id` is absent or not found → creates new connection + new pipeline

**Response:**
```json
{
  "pc_id": "<generated-connection-id>",
  "sdp": "<SDP answer string>",
  "type": "answer"
}
```

**Side effect:** `run_bot2(pipecat_connection)` is queued as a FastAPI `BackgroundTask`.

---

### `GET /`

Serves `index.html`. No parameters.

---

## 15. WebRTC & ICE Configuration

### ICE Servers

Both the Python server and the JavaScript client must use the same ICE server list.

| Type | URL | Credentials |
|------|-----|-------------|
| STUN | `stun:voice-trainer.aionos.co:7005` | None |
| TURN (UDP) | `turn:voice-trainer.aionos.co:7005?transport=udp` | `coturn` / `coturn@123` |
| TURN (TCP) | `turn:voice-trainer.aionos.co:7005?transport=tcp` | `coturn` / `coturn@123` |

The TURN server is required for clients behind symmetric NAT (most corporate networks). TCP TURN is a fallback for environments that block UDP.

### SDP Exchange Flow

```
Browser                              Server
   │                                    │
   │── getUserMedia() ──►               │
   │── createOffer() ──►                │
   │── setLocalDescription(offer) ──►   │
   │── waitForIceGatheringComplete ──►  │
   │                                    │
   │── POST /api/offer { sdp, type } ──►│
   │                   SmallWebRTCConnection.initialize(sdp, type)
   │                   pipecat_connection.get_answer()
   │◄── { pc_id, sdp, type:"answer" } ──│
   │                                    │
   │── setRemoteDescription(answer) ──► │
   │                                    │
   │◄══════ WebRTC connected ═══════════│
   │  DTLS-SRTP tunnel established      │
   │  Audio flowing                     │
```

### Video Transceiver

The browser adds a `video` transceiver (`sendrecv`) even though no video is used:

```javascript
pc.addTransceiver('video', { direction: 'sendrecv' })
```

This is required by SmallWebRTC's SDP negotiation protocol. Without it, the server-side transport fails to initialize.

---

## 16. Pipecat Framework Concepts

### Pipeline

A `Pipeline` is an ordered list of frame processors. Frames flow sequentially from left to right. Each processor can:
- Pass frames through unchanged
- Transform frames (e.g., `TextFrame` → `TTSAudioRawFrame`)
- Generate new frames (e.g., STT → `TranscriptionFrame`)
- Drop frames

```python
pipeline = Pipeline([
    transport.input(),   # source
    stt,
    context_aggregator.user(),
    llm,
    tts,
    transport.output(),  # sink
    context_aggregator.assistant(),
])
```

### Frames

The currency of the pipeline. Key frame types used:

| Frame | Produced by | Consumed by |
|-------|------------|-------------|
| `AudioRawFrame` | Transport input | STT service |
| `UserStartedSpeakingFrame` | VAD | STT service (start buffering) |
| `UserStoppedSpeakingFrame` | VAD | STT service (emit WAV) |
| `TranscriptionFrame` | STT service | Context aggregator |
| `LLMContextFrame` | Context aggregator | LLM service |
| `TextFrame` | LLM service | TTS service |
| `LLMFullResponseEndFrame` | LLM service | Assistant context aggregator |
| `TTSAudioRawFrame` | TTS service | Transport output |
| `TTSStartedFrame` | TTS service | Transport (signals start of speech) |
| `TTSStoppedFrame` | TTS service | Transport (signals end of speech) |
| `ErrorFrame` | Any service on error | Logged, pipeline continues |

### PipelineTask

Wraps a `Pipeline` with configuration:

```python
task = PipelineTask(
    pipeline,
    params=PipelineParams(
        enable_metrics=True,         # Enables start/stop_metrics() callbacks
        enable_usage_metrics=True,   # Enables start_llm_usage_metrics() callback
        allow_interruptions=True,    # VAD can interrupt bot mid-speech
    ),
)
```

`allow_interruptions=True` means: if `UserStartedSpeakingFrame` arrives while the pipeline is still outputting TTS audio, it cancels the current audio output and resets for the new user input.

### PipelineRunner

```python
runner = PipelineRunner(handle_sigint=False)
await runner.run(task)
```

`handle_sigint=False` because the FastAPI process owns SIGINT handling. The runner runs the task until `task.cancel()` is called (on client disconnect).

### SegmentedSTTService vs STTService

- `SegmentedSTTService` — subclass this for STT that operates on complete utterances. It handles all buffering/VAD integration internally. Override `run_stt(audio: bytes)`.
- `STTService` — subclass this for streaming STT that receives individual `AudioRawFrame` objects in real-time.

### TTSService Base Class

The `TTSService` base class provides:
- Sentence aggregation: buffers `TextFrame` tokens until punctuation, then calls `run_tts(sentence)`
- `push_start_frame=True`: emits `TTSStartedFrame` before first audio
- `push_stop_frames=True`: emits `TTSStoppedFrame` after last audio
- Metrics callbacks: `start_ttfb_metrics()`, `stop_ttfb_metrics()`, `start_tts_usage_metrics(text)`, etc.

---

## 17. Dependencies

### Core Runtime Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `pipecat-ai` | 0.0.71 | AI voice pipeline framework |
| `fastapi` | 0.115.13 | Web server + API |
| `uvicorn` | 0.34.3 | ASGI server |
| `aiortc` | 1.11.0 | WebRTC implementation |
| `aiohttp` | 3.11.18 | Async HTTP client (TTS requests) |
| `websockets` | 13.1 | Async WebSocket client (STT) |
| `groq` | 0.23.1 | Groq API client |
| `openai` | 1.70.0 | OpenAI SDK (used by Pipecat internally) |
| `torch` | 2.7.1 | PyTorch (required for Silero VAD) |
| `onnxruntime` | 1.20.1 | ONNX runtime (Silero VAD model) |
| `python-dotenv` | 1.1.1 | `.env` file loading |
| `loguru` | 0.7.3 | Structured logging |
| `pandas` | 2.3.0 | (imported in server.py, not used in main path) |
| `sqlite3` | stdlib | (imported in server.py, not used in main path) |

### Optional/Future Dependencies (in requirements.txt)

| Package | Purpose |
|---------|---------|
| `google-cloud-speech` | Google Cloud STT (alternate) |
| `google-cloud-texttospeech` | Google Cloud TTS (alternate) |
| `pinecone` | Vector DB for RAG |
| `sentence-transformers` | Embeddings for RAG |
| `scikit-learn` | ML utilities |

---

## 18. Running the Application

### Setup

```bash
# 1. Clone repository
git clone <repo-url>
cd conversational

# 2. Create virtual environment
python3.10 -m venv venv-convo
source venv-convo/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure secrets
cp .env.example .env
# Edit .env → set GROQ_API_KEY=<your-key>
```

### Start Server

```bash
source venv-convo/bin/activate
python server.py
# Server starts on http://0.0.0.0:7006
```

Optional flags:
```bash
python server.py --host 0.0.0.0 --port 7006 --verbose
```

### Connect

1. Open `http://<server-ip>:7006` in a browser
2. Allow microphone access when prompted
3. Click the **▶** button
4. Wait ~1–2s for the greeting: *"Hi, I am Andrea. How can I help you today?"*
5. Speak — the bot responds in real-time

### Latency Logging

Every conversation turn prints a structured summary to the server terminal:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  TURN 3 | "What is the status of PNR BXK4T2RQ?"
  STT    ws_connect=0.031s  server_TTFB=0.142s  total=0.321s
  LLM    TTFB=0.213s  total=0.398s  tokens=187p/62c
  E2E    (stt_start → first_audio): 1.834s  ◄
  TTS[1]  "Your booking is confirmed, Rahul."
           chars=35  TTFB=0.812s  total=0.815s
  TTS[2]  "You are on Air India AI 214 from Hyderabad to Delhi."
           chars=52  TTFB=1.143s  total=1.148s
```

### Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Bot doesn't speak greeting | TTS server unreachable | Check `http://172.174.38.86:8080` is up |
| Bot doesn't transcribe speech | STT WS server unreachable | Check `ws://live-stt.aionos.co:8504/ws` |
| "Connection failed" in browser | ICE failure (NAT) | TURN server credentials correct? UDP blocked? Try TCP TURN |
| Very slow responses | TTS TTFB > 1.5s | TTS server under load; see Priority 1 optimization |
| STT returns empty string | Audio clip too short | User spoke for less than ~100ms |
| `GROQ_API_KEY` error | Missing env var | Set in `.env` file |
