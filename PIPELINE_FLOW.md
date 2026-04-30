# Pipeline Flow: STT → LLM → TTS

Complete explanation of the voice pipeline in `agent_tools.py` — data formats, streaming behavior, and design decisions at every stage.

---

## Pipeline Overview

```
Browser (WebRTC)
    │  Opus audio
    ▼
SmallWebRTCInputTransport       ← decodes Opus → PCM frames (20ms chunks)
    │  AudioRawFrame (int16 PCM, 16kHz, mono)
    ▼
SileroVAD (inside transport)    ← detects speech start / end
    │  WAV blob (RIFF header + int16 PCM) — only after user stops speaking
    ▼
AionosLiveSTTService            ← segments speech, sends to WebSocket STT server
    │  TranscriptionFrame(text="Hello.")
    ▼
OpenAIUserContextAggregator     ← builds/appends to chat history
    │  LLMContextFrame([{role, content}, ...])
    ▼
TimedGroqLLMService             ← streaming LLM call to Groq
    │  TextFrame("Hello") ... TextFrame("!") ... LLMFullResponseEndFrame
    ▼
LocalTTSService (sentence aggregator inside TTSService base)
    │  Buffers tokens → calls run_tts() per sentence
    │  TTSAudioRawFrame(pcm bytes, 16kHz, mono)
    ▼
SmallWebRTCOutputTransport      ← encodes PCM → Opus → streams to browser
    │
    ▼
OpenAIAssistantContextAggregator ← saves full bot reply to chat history
```

---

## Stage 1 — Audio Input & VAD

**Component:** `SmallWebRTCInputTransport` + `SileroVADAnalyzer`

The browser sends Opus-encoded audio over WebRTC. The transport decodes it into raw PCM frames every 20ms (configured via `audio_out_10ms_chunks=2`).

```
Format:  int16 PCM, 16 kHz, mono, 20ms per AudioRawFrame (~640 bytes per frame)
```

`SileroVADAnalyzer` runs on every incoming frame:

| VAD param | Value | Effect |
|-----------|-------|--------|
| `confidence` | 0.7 | Minimum model confidence to count as speech |
| `start_secs` | 0.2s | Silence before speech is declared started |
| `stop_secs` | 0.2s | Silence after speech to declare utterance done |
| `min_volume` | 0.6 | Minimum audio volume to consider |

When VAD detects end of speech it emits `UserStoppedSpeakingFrame`. The `SegmentedSTTService` base class has been buffering all `AudioRawFrame` data during the utterance. It now packages everything into a WAV container and calls `run_stt()`.

```
Format passed to run_stt():  WAV blob
  - 44-byte RIFF header (standard PCM WAV)
  - int16 PCM body at 16 kHz, mono
  - Total size depends on utterance length (~3300 bytes minimum = ~100ms)
```

---

## Stage 2 — STT (Speech-to-Text)

**Component:** `AionosLiveSTTService` → `ws://live-stt.aionos.co:8504/ws`

**Streaming model: NON-STREAMING** — one complete transcript per utterance.

### What happens inside `run_stt(audio: bytes)`

```
Step 1 — Strip WAV header
  WAV blob  →  wave.open()  →  readframes()  →  raw int16 PCM bytes

Step 2 — Open WebSocket (new connection per utterance)
  websockets.connect("ws://live-stt.aionos.co:8504/ws")

Step 3 — Stream PCM to server
  PCM bytes split into 8192-byte binary chunks (= 4096 int16 samples = ~256ms at 16kHz)
  Each chunk sent as a binary WebSocket message

Step 4 — Send FLUSH
  ws.send("FLUSH")   ← text message, not binary
  This tells the server: "don't wait for more audio, transcribe what you have now"
  Without FLUSH the server's own VAD would add extra silence-detection delay

Step 5 — Wait for is_final response
  Server streams back JSON messages:
    {"text": "Hello", "is_final": false}   ← partial (ignored)
    {"text": "Hello.", "is_final": true}   ← we take this one
  10-second timeout safety net

Step 6 — Close
  ws.send("END")
  yield TranscriptionFrame(text="Hello.", user_id="...", timestamp="...")
```

### Data formats at STT boundary

| Direction | Format |
|-----------|--------|
| Input to `run_stt` | WAV bytes (RIFF header + int16 PCM) |
| To STT server (binary) | Raw int16 PCM, 8192 bytes/chunk |
| To STT server (text) | `"FLUSH"`, `"END"` |
| From STT server | JSON `{"text": "...", "is_final": bool}` |
| Output frame | `TranscriptionFrame(text, user_id, timestamp)` |

### Why SegmentedSTTService (not live streaming)?

The base class waits for the entire utterance before calling `run_stt`. This is a **turn-based** design:
- Higher accuracy (full context available to ASR model)
- Simpler: no partial transcript management
- Downside: adds `stop_secs=0.2s` silence wait before transcription even begins

True streaming STT would send audio frames in real-time and get partial transcripts. This would shave ~200ms off latency but requires the server to support continuous streaming with confidence scoring.

---

## Stage 3 — Context Aggregation

**Component:** `OpenAIUserContextAggregator`

Receives `TranscriptionFrame` and appends the user message to the conversation history:

```python
# Before
messages = [
    {"role": "system", "content": "You are a helpful voice assistant..."},
    {"role": "assistant", "content": "Got it."},
]

# After receiving TranscriptionFrame(text="Hello.")
messages = [
    {"role": "system", "content": "You are a helpful voice assistant..."},
    {"role": "assistant", "content": "Got it."},
    {"role": "user", "content": "Hello."},   # ← appended
]
```

Emits `LLMContextFrame` containing the full messages list downstream to the LLM.

---

## Stage 4 — LLM (Language Model)

**Component:** `TimedGroqLLMService` → `https://api.groq.com/openai/v1/chat/completions`  
**Model:** `meta-llama/llama-4-scout-17b-16e-instruct`

**Streaming model: STREAMING** — tokens flow downstream as they are generated.

### What happens

```
Input:  LLMContextFrame with full messages list (OpenAI format)

API call:  POST https://api.groq.com/openai/v1/chat/completions
  {
    "model": "meta-llama/llama-4-scout-17b-16e-instruct",
    "messages": [...],
    "stream": true
  }

Response:  Server-Sent Events (SSE)
  data: {"choices": [{"delta": {"content": "Hello"}}]}
  data: {"choices": [{"delta": {"content": "!"}}]}
  data: {"choices": [{"delta": {"content": " How"}}]}
  ...
  data: [DONE]
```

Each SSE chunk becomes a `TextFrame` emitted downstream immediately — the TTS stage starts receiving text before the LLM has finished generating. At the end, `LLMFullResponseEndFrame` is emitted.

### Data formats at LLM boundary

| Direction | Format |
|-----------|--------|
| Input | `LLMContextFrame` → OpenAI messages list |
| To Groq API | JSON POST body with `stream: true` |
| From Groq API | SSE stream, one token/chunk per event |
| Output frames | `TextFrame(text)` per token, then `LLMFullResponseEndFrame` |

---

## Stage 5 — TTS (Text-to-Speech)

**Component:** `LocalTTSService` → `http://172.174.38.86:8080/v1/audio/speech`

**Streaming model: HYBRID**
- Text input: **NON-STREAMING** — one complete sentence per `run_tts()` call
- Audio output: **STREAMING** — PCM chunks yielded as they arrive from the HTTP response

### Sentence aggregation (inside TTSService base class)

The `TTSService` base class does not call `run_tts()` for every token. It buffers incoming `TextFrame` tokens and waits for a sentence boundary (`.`, `!`, `?`). When a sentence is complete, it calls `run_tts(sentence, context_id)`.

This means a 3-sentence bot reply triggers 3 separate `run_tts()` calls — sequentially:

```
LLM tokens:  "Hello!" → "How" → "can" → "I" → "assist" → "you" → "today?" → ...

TTSService aggregates:
  Sentence 1: "Hello!"                     → run_tts("Hello!", ctx_1)
  Sentence 2: "How can I assist you today?" → run_tts("How can I...", ctx_2)
```

**Key benefit:** TTS starts on sentence 1 while the LLM is still generating sentence 2. This overlaps LLM generation with TTS synthesis and audio playback.

### What happens inside `run_tts(text, context_id)`

```
Step 1 — POST to TTS server
  POST http://172.174.38.86:8080/v1/audio/speech
  {
    "input": "Hello!",
    "voice": "hi_male",
    "response_format": "wav",
    "stream": true
  }

Step 2 — Stream response in 4096-byte HTTP chunks

Step 3 — Parse WAV header from first chunk(s)
  Accumulate bytes until ≥ 44 bytes
  Read sample rate at byte offset 24 (4-byte little-endian uint32)
  Discard header, keep remaining bytes as audio data

Step 4 — Resample if needed
  If server sample rate ≠ pipeline sample rate → resample on the fly via create_stream_resampler()

Step 5 — Yield audio frames
  yield TTSAudioRawFrame(pcm_bytes, sample_rate=16000, channels=1, context_id=...)
  One frame per HTTP chunk, each ~4096 bytes of raw PCM
```

### Data formats at TTS boundary

| Direction | Format |
|-----------|--------|
| Input to `run_tts` | Plain string (one sentence) |
| To TTS server | JSON POST body |
| From TTS server | Streaming HTTP: WAV (44-byte RIFF header + int16 PCM, 4096 bytes/chunk) |
| Output frames | `TTSAudioRawFrame(bytes, sample_rate, channels)` |

---

## Stage 6 — Audio Output

**Component:** `SmallWebRTCOutputTransport`

Receives `TTSAudioRawFrame` objects, encodes the PCM back to Opus, and streams over WebRTC to the browser. Audio plays in real-time as chunks arrive — the user hears the beginning of the response before the TTS server has finished generating the rest.

`OpenAIAssistantContextAggregator` (at the end of the pipeline) collects all the `TextFrame` tokens from the LLM and saves the complete assistant message to context history once done.

---

## End-to-End Data Format Summary

```
Browser mic (Opus)
    ↓  WebRTC decode
int16 PCM AudioRawFrame (16kHz, mono, 20ms / ~640 bytes)
    ↓  VAD buffers frames during speech, packages at end
WAV blob (44-byte RIFF header + int16 PCM, full utterance)
    ↓  run_stt: strip header
Raw int16 PCM → 8192-byte binary WS chunks → "FLUSH"
    ↓  WS server responds
JSON {"text": "Hello.", "is_final": true}
    ↓  TranscriptionFrame
TranscriptionFrame(text="Hello.", user_id, timestamp)
    ↓  Context aggregator
LLMContextFrame([{role, content}, ...])   ← full chat history
    ↓  Groq API (SSE stream)
TextFrame("Hello") TextFrame("!") TextFrame(" How") ...
    ↓  TTSService sentence aggregator
run_tts("Hello!", ctx_1)  →  POST JSON  →  streaming WAV
    ↓  per 4096-byte HTTP chunk
TTSAudioRawFrame(int16 PCM, 16kHz, mono)
    ↓  WebRTC encode
Opus audio packets → browser speaker
```

---

## Streaming vs Non-Streaming at Each Stage

| Stage | Streaming? | Why |
|-------|-----------|-----|
| Audio input (WebRTC → VAD) | Streaming (20ms frames) | Real-time audio must flow continuously |
| VAD → STT | **Non-streaming** (full utterance) | `SegmentedSTTService` buffers until VAD stop |
| STT → WS server (audio upload) | Streaming (8KB chunks) | Faster upload, but still waits for full transcript |
| STT server response | Non-streaming (one final JSON) | We only use `is_final: true` |
| LLM (Groq) | **Streaming** (SSE tokens) | Enables early TTS start on first sentence |
| LLM → TTS (text) | **Non-streaming per sentence** | TTSService aggregates to sentence boundaries |
| TTS server (audio response) | **Streaming** (4KB chunks) | Bot starts speaking before full synthesis done |
| Audio output (TTS → WebRTC) | Streaming (PCM frames) | Real-time playback |

---

## Why the ~0.5s STT→LLM Gap Exists

From profiling, there is a consistent ~0.5s gap between STT transcript ready and the LLM API call starting. This comes from three sources:

1. **VAD `stop_secs=0.2s`** — the VAD waits 200ms of silence before declaring the utterance done. This happens before `run_stt` is even called.
2. **`SegmentedSTTService` internal buffer** — slight delay assembling the WAV and dispatching `run_stt`.
3. **`OpenAIUserContextAggregator` async pipeline** — the `TranscriptionFrame` has to propagate through the pipecat frame pipeline and trigger context assembly before the LLM sees it.

Reducing or eliminating this gap is one of the highest-impact latency optimizations available.
