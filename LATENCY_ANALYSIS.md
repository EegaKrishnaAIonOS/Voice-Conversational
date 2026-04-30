# Latency Analysis & Optimization Plan

**Session date:** 2026-04-30  
**Pipeline:** WebRTC → Silero VAD → AionosLiveSTT → Groq LLM → LocalTTS → WebRTC  
**Current E2E latency:** 1.5s – 2.5s per turn  
**Target:** < 1.0s E2E

---

## Current Latency Numbers (per component)

All figures from a live 7-turn session on 2026-04-30.

### End-to-End (user stops speaking → bot starts speaking)

| Turn | User utterance | E2E latency |
|------|---------------|-------------|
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

---

### Per-Component Breakdown (averages across 7 turns)

| Component | Avg | Min | Max | % of E2E |
|-----------|-----|-----|-----|-----------|
| STT TTFB (speech start → transcript) | 0.325s | 0.302s | 0.355s | 15% |
| STT processing (internal) | 0.124s | 0.101s | 0.154s | 6% |
| **STT→LLM pipeline gap** | **~0.505s** | 0.504s | 0.506s | **23%** |
| LLM TTFB (request → first token) | 0.313s | 0.097s | 0.634s | 15% |
| LLM full processing | 0.393s | 0.147s | 0.749s | 18% |
| **TTS TTFB (text → first audio chunk)** | **1.164s** | 0.656s | 1.433s | **54%** |

> Note: percentages overlap because STT→LLM gap, LLM, and TTS partially pipeline. TTS TTFB dominates perceived latency.

### TTS per-chunk processing times (Turn 7 — "Who is narendr modi?")
| Chunk | Characters | Processing time |
|-------|-----------|----------------|
| "Narendra Modi is the current Prime Minister of India, serving since 2014." | 73 | 2.904s |
| "He's a member of the Bharatiya Janata Party..." | 116 | 4.304s |
| "Prior to becoming PM, he was the Chief Minister of Gujarat..." | 77 | ongoing at disconnect |

Long TTS chunks are extremely slow — processing time scales with character count.

---

## Root Cause Summary

1. **TTS is the primary bottleneck** — LocalTTS at `172.174.38.86:8080` has 0.75–1.43s TTFB and slow per-chunk synthesis.
2. **STT→LLM gap is a hidden ~0.5s cost** — consistent across every turn, caused by VAD trailing silence + context aggregator pipeline overhead.
3. **New WebSocket per utterance for STT** — adds TCP handshake overhead (~30–50ms) on every turn.
4. **No LLM→TTS overlap** — TTS doesn't start until a full sentence is aggregated from LLM output.

---

## Optimization Strategies (to reach < 1s E2E)

### Priority 1 — Replace or Fix TTS (~0.7–1.0s saved)
**Current:** LocalTTS TTFB avg 1.164s  
**Target:** < 200ms TTFB

Options:
- **Cartesia Sonic** — ~150–200ms TTFB, native pipecat `CartesiaTTSService`
- **ElevenLabs Turbo v2** — ~250–300ms TTFB, native pipecat integration
- **Fix self-hosted server** — make it stream PCM incrementally instead of waiting to synthesize the full sentence before responding; first chunk should arrive in < 300ms

### Priority 2 — Fix the STT→LLM Pipeline Gap (~200–400ms saved)
**Current:** consistent ~0.505s gap between transcript ready and LLM call  
**Target:** < 100ms

Investigate:
- `stop_secs` VAD trailing silence buffer (currently `stop_secs=0.2` but gap is 0.5s — extra 0.3s unaccounted)
- `OpenAIUserContextAggregator` batching/debounce behavior
- Whether `SegmentedSTTService` adds a buffer before emitting `TranscriptionFrame`

### Priority 3 — Persistent STT WebSocket (~50–100ms saved)
**Current:** new WebSocket opened per utterance  
**Target:** keep one connection alive per session, reuse it

Implementation: maintain `self._ws` as an instance variable, reconnect only on error.

### Priority 4 — LLM→TTS Streaming Overlap (~300–500ms saved)
**Current:** pipecat waits for a full sentence before calling `run_tts`  
**Target:** start TTS on first 3–5 words as soon as LLM emits them

Options:
- Set `min_sentence_length` on the TTS aggregator to a lower value
- Use pipecat's `LLMFullResponseAggregator` with a word-count trigger
- Custom frame processor that fires TTS after N tokens

### Priority 5 — VAD `stop_secs` Tuning (~100ms saved)
**Current:** `stop_secs=0.2`  
**Target:** try `stop_secs=0.1`  
**Risk:** may cut user off mid-sentence for slower speakers or Hindi utterances

### Priority 6 — Co-locate All Services (variable, ~50–200ms)
**Current:** STT at `live-stt.aionos.co:8504` (remote), TTS at `172.174.38.86:8080`  
**Target:** run STT + TTS on the same machine as the pipeline server  
Network RTT adds up on every turn when services are remote.

### Priority 7 — Reduce Output Audio Chunk Size (~10–20ms saved)
**Current:** `audio_out_10ms_chunks=2` = 20ms output buffer  
**Target:** `audio_out_10ms_chunks=1` = 10ms  
Small gain, minimal risk.

---

## Projected Latency After Optimizations

| Component | Current avg | After optimization | Strategy |
|-----------|-------------|-------------------|----------|
| STT TTFB | 0.325s | 0.300s | co-location |
| STT→LLM gap | 0.505s | 0.100s | fix aggregator gap |
| LLM TTFB | 0.313s | 0.200s | keep Groq, tune prompts |
| TTS TTFB | 1.164s | 0.200s | replace TTS service |
| Pipeline overhead | ~0.1s | ~0.05s | persistent WS, chunk tuning |
| **E2E total** | **~2.15s** | **~0.85s** | |

Priorities 1 + 2 alone are sufficient to get under 1s on most turns.

---

## Quick Reference — Current Architecture

```
Mic → SmallWebRTC → SileroVAD → AionosLiveSTT (WS, new per turn)
    → OpenAIUserContextAggregator (~0.5s gap here)
    → GroqLLM (llama-4-scout-17b, ~0.3s TTFB)
    → LocalTTS (HTTP POST /v1/audio/speech, ~1.2s TTFB)
    → SmallWebRTC → Browser
```
