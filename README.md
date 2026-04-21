# Real-Time AMD Service

Production-oriented answering machine detection built around a streaming pipeline:

1. WebSocket PCM16 audio input
2. 20 ms chunk ingestion with a rolling 2 second buffer
3. WebRTC VAD plus pause/silence features
4. `faster-whisper` streaming transcription on the rolling window
5. Heuristic phrase matching plus behavior scoring
6. Confidence smoothing with EMA and anti-flip logic
7. Final decision guaranteed within 2.0 seconds
8. Optional non-blocking classifier and LLM fallback

The service classifies each call as `HUMAN` or `MACHINE` and emits partial updates while audio is still arriving.

## Project Layout

`server.py`
FastAPI app and `/ws/amd` WebSocket endpoint.

`asr_engine.py`
Streaming `faster-whisper` wrapper with rolling-window decoding.

`vad_module.py`
`webrtcvad` adapter plus pause and silence feature extraction.

`heuristics.py`
Pattern matching and behavioral scoring.

`decision_engine.py`
EMA aggregation, anti-flip stabilization, early/final decision rules.

`classifier.py`
Optional TF-IDF + logistic regression fallback with keyword backup.

`llm_fallback.py`
Async cached LLM path that never blocks the real-time loop.

`client.py`
Real-time WAV streaming test client.

`audio_stream.py`
PCM conversion, rolling buffer, WAV streaming helpers, sample generation.

## Runtime Requirements

- Python 3.10+
- 16 kHz mono PCM16 chunks over WebSocket
- `faster-whisper` model files available locally for ASR mode
- Optional: CUDA for lower ASR latency
- Optional: `OPENAI_API_KEY` for async fallback

Install dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Start The Server

```bash
python main.py
```

The API comes up on `http://127.0.0.1:8000`.

Health check:

```bash
curl http://127.0.0.1:8000/health
```

## WebSocket API

Endpoint:

```text
ws://127.0.0.1:8000/ws/amd
```

Input message format:

```json
{
  "event": "audio",
  "audio": "<base64 pcm16 bytes>",
  "sample_rate": 16000,
  "encoding": "pcm16"
}
```

Finish the stream with:

```json
{
  "event": "end"
}
```

Partial output:

```json
{
  "type": "partial",
  "text": "hello",
  "confidence": 0.72,
  "time": 0.8
}
```

Final output:

```json
{
  "type": "final",
  "label": "HUMAN",
  "confidence": 0.91,
  "time": 1.4
}
```

Enable debug payloads and richer logs with:

```bash
AMD_DEBUG=1 python main.py
```

## Test Pipeline

Two synthetic WAV fixtures are expected in `samples/`:

- `samples/human.wav`
- `samples/machine.wav`

Stream one to the service:

```bash
python client.py --wav samples/human.wav
python client.py --wav samples/machine.wav
```

You can also send a real 16-bit WAV file:

```bash
python client.py --wav path/to/call.wav
```

For load-style testing without real-time pacing:

```bash
python client.py --wav samples/machine.wav --no-realtime
```

## Decision Rules

- Early decision: confidence `>= 0.90` and time `<= 1.5s`
- Final fallback: best available label at `2.0s`
- No decision flipping after a label becomes materially dominant
- LLM path is optional and asynchronous only

## Operational Notes

- The service keeps only the latest 2 seconds of audio in memory per session.
- If ASR is unavailable, the system still returns a decision using VAD, heuristics, and the lightweight classifier when possible.
- Structured JSON logs include timestamps, latency-relevant fields, and final-decision events for observability pipelines.
- The WebSocket handler is timeout-safe and emits a final `NOTSURE` response if the session fails unexpectedly.

## Tuning

Environment variables:

- `AMD_HOST`
- `AMD_PORT`
- `AMD_RELOAD`
- `AMD_LOG_LEVEL`
- `AMD_DEBUG`
- `AMD_WHISPER_MODEL`
- `AMD_ASR_INTERVAL_MS`
- `AMD_LLM_MODEL`

## Limitations

- For best transcript quality, send telephony-clean 16 kHz mono PCM16 audio.
- The synthetic sample clips are useful for transport, buffering, and VAD validation, but they are not substitutes for real voicemail or pickup recordings.
- The async LLM fallback is intentionally advisory; it may refine uncertain sessions but must never gate the final 2 second SLA.
