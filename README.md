# Conversational Voice Agent

A real-time voice AI agent built with [Pipecat](https://github.com/pipecat-ai/pipecat). Users speak into a browser, the agent transcribes, thinks, and speaks back — all over WebRTC with sub-2-second end-to-end latency.

Supports **English, Hindi, and Hinglish** out of the box.

---

## How It Works

```
Browser mic
    │  WebRTC (Opus)
    ▼
FastAPI server  (server.py)
    │
    ▼
Pipecat Pipeline  (agent_tools.py)
    │
    ├── Silero VAD        — detects when user starts/stops speaking
    ├── AionosLiveSTT     — transcribes speech via WebSocket (Hinglish-capable)
    ├── Groq LLM          — generates response (llama-4-scout, streaming)
    ├── LocalTTS          — synthesises speech via self-hosted HTTP endpoint
    │
    ▼
Browser speaker (WebRTC)
```

Each user utterance is one **turn**. The pipeline is fully streaming on the LLM and TTS sides — the bot starts speaking as soon as the first sentence is synthesised, without waiting for the full LLM response.

---

## Stack

| Layer | Technology |
|-------|-----------|
| Transport | WebRTC via [SmallWebRTC](https://docs.pipecat.ai/) |
| Server | FastAPI + Uvicorn |
| Voice Activity Detection | Silero VAD |
| Speech-to-Text | Aionos IntelliSTT (self-hosted, WebSocket) |
| Language Model | Groq — `meta-llama/llama-4-scout-17b-16e-instruct` |
| Text-to-Speech | Aionos TTS (self-hosted, OpenAI-compatible HTTP) |
| Orchestration | Pipecat 0.0.108 |
| Language | Python 3.10 |

---

## Prerequisites

- Python 3.10
- Access to:
  - Aionos IntelliSTT WebSocket server (`ws://live-stt.aionos.co:8504/ws`)
  - Aionos TTS HTTP server (`http://<host>:8080`)
  - Groq API key

---

## Setup

**1. Clone the repo**
```bash
git clone <repo-url>
cd conversational
```

**2. Create and activate a virtual environment**
```bash
python3.10 -m venv venv-convo
source venv-convo/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment variables**
```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
SARVAM_API_KEY=your_sarvam_api_key_here
ELEVEN_LABS_API_KEY=your_elevenlabs_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

---

## Running

```bash
source venv-convo/bin/activate
python server.py
```

Server starts on `http://0.0.0.0:7006`. Open that URL in a browser, allow microphone access, and start talking.

Optional flags:
```bash
python server.py --host 0.0.0.0 --port 7006 --verbose
```

---

## Pipeline Detail

### Audio Input & VAD
The browser sends Opus-encoded audio over WebRTC. Silero VAD runs on every 20ms PCM frame and detects speech boundaries using:
- `start_secs = 0.2s` — silence before speech is declared started
- `stop_secs = 0.2s` — silence after speech to declare utterance done

### STT — `AionosLiveSTTService`
Once the user stops speaking, the full utterance (as a WAV blob) is sent to the STT server:
1. Strip WAV header → raw int16 PCM
2. Open WebSocket → stream PCM in 8 KB chunks
3. Send `FLUSH` to force immediate transcription (bypasses server-side VAD)
4. Wait for `{"text": "...", "is_final": true}`
5. Yield `TranscriptionFrame`

### LLM — `TimedGroqLLMService`
Full conversation history is sent to Groq as a streaming chat completion request. Tokens flow downstream as SSE events the moment they are generated.

### TTS — `LocalTTSService`
The `TTSService` base class buffers LLM tokens into sentences. Each sentence triggers one HTTP POST to the TTS server (`/v1/audio/speech`). The response is a streaming WAV — PCM chunks are yielded to the WebRTC output as they arrive, so the user hears audio before synthesis is fully complete.

For a deeper technical walkthrough see [`PIPELINE_FLOW.md`](PIPELINE_FLOW.md).

---

## Latency

Measured from a live session (7 turns, English + Hindi + Hinglish):

| Component | Avg | Min | Max |
|-----------|-----|-----|-----|
| STT (ws connect + server) | 0.325s | 0.302s | 0.355s |
| STT → LLM pipeline gap | ~0.505s | — | — |
| LLM TTFB (Groq) | 0.313s | 0.097s | 0.634s |
| TTS TTFB (first audio chunk) | 1.164s | 0.656s | 1.433s |
| **E2E (user stops → bot speaks)** | **2.15s** | **1.53s** | **2.51s** |

TTS is the primary bottleneck (~54% of E2E). For the full optimization roadmap to reach sub-1s latency, see [`LATENCY_ANALYSIS.md`](LATENCY_ANALYSIS.md).

---

## Latency Logging

Each conversation turn prints a structured summary to the terminal:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  TURN 2 | "How are you today?"
  STT    ws_connect=0.032s  server_TTFB=0.141s  total=0.449s
  LLM    TTFB=0.634s  total=0.749s  tokens=129p/49c
  E2E    (stt_start → first_audio): 2.507s  ◄
  TTS[1]  "I'm doing well, thank you for asking!"
           chars=37  TTFB=1.215s  total=1.217s
```

---

## Project Structure

```
conversational/
├── server.py            # FastAPI server, WebRTC offer/answer, connection management
├── agent_tools.py       # Pipecat pipeline — STT, LLM, TTS service classes + TurnTracker
├── index.html           # Browser client (WebRTC + UI)
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── PIPELINE_FLOW.md     # Deep-dive: data formats and streaming behaviour at each stage
└── LATENCY_ANALYSIS.md  # Per-component latency numbers and optimisation roadmap
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves `index.html` (browser client) |
| `POST` | `/api/offer` | WebRTC SDP offer/answer exchange, starts bot pipeline |

The `/api/offer` body:
```json
{
  "pc_id": "optional-existing-connection-id",
  "sdp": "<SDP string>",
  "type": "offer"
}
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key for LLM inference |
| `GOOGLE_API_KEY` | Optional | Google AI / Cloud services |
| `SARVAM_API_KEY` | Optional | Sarvam AI (alternate STT/TTS) |
| `ELEVEN_LABS_API_KEY` | Optional | ElevenLabs TTS (alternate) |
| `PINECONE_API_KEY` | Optional | Pinecone vector database |
