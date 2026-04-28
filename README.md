# Real-Time AMD Service

A production-oriented Answering Machine Detection (AMD) service for real-time voice calling systems. It listens to the first seconds of a call over WebSocket audio, detects whether the pickup is a `HUMAN` or `MACHINE`, and returns a final decision within a strict 2 second window.

This project combines streaming audio handling, WebRTC voice activity detection, rolling-window Whisper transcription, deterministic call-opening heuristics, a lightweight classifier, and an optional non-blocking LLM fallback. The goal is practical telephony automation: fast enough for live call routing, transparent enough to debug, and modular enough to extend.

## What Problem It Solves

Outbound dialers, sales platforms, contact centers, appointment reminder systems, and voice agents need to know who answered the call before deciding what to do next.

If a human answers, the system should connect, greet, route, or start the agent flow immediately. If voicemail answers, the system may leave a message, skip the call, schedule a retry, or trigger a different workflow. Traditional AMD can be brittle because it often depends only on silence length or fixed phrase matching. This project improves that by combining:

- Real-time voice activity timing
- Short-window ASR transcription
- Voicemail phrase detection
- Human pickup phrase detection
- Behavioral scoring for pauses and continuous speech
- Confidence smoothing to avoid unstable decisions
- A guaranteed timeout decision for low-latency production flows

## Who This Project Is For

This service is useful for:

- Voice AI teams building real-time call agents
- Contact center and dialer platforms
- Sales automation and lead qualification systems
- Telephony engineers integrating AMD into SIP, WebRTC, or PSTN pipelines
- Developers who need a clear reference architecture for streaming audio classification
- Research or prototype teams comparing VAD, ASR, heuristic, and LLM-assisted AMD approaches

It is designed as a backend service that can sit behind a telephony media gateway, a browser/WebRTC client, or an internal call orchestration system.

## Key Capabilities

- WebSocket-based real-time audio ingestion
- 16 kHz mono PCM16 audio support
- 20 ms chunk processing for low-latency streaming
- Rolling 2 second audio buffer per call session
- WebRTC VAD with energy-based fallback
- Faster-Whisper ASR integration with graceful degradation
- Human and machine phrase heuristics
- Behavioral timing features such as pause count, silence duration, and continuous speech runs
- Optional TF-IDF + logistic regression classifier
- Optional async LLM fallback through Ollama or OpenAI
- EMA confidence smoothing and anti-flip decision stabilization
- Final decision guarantee at 2 seconds
- JSON structured logs for observability
- Debug mode with transcript, score, reason, VAD, and ASR latency details

## System Architecture

```mermaid
flowchart LR
    A[Telephony Client or Test Client] -->|Base64 PCM16 over WebSocket| B[FastAPI WebSocket Server]
    B --> C[AMDStreamingSession]
    C --> D[RollingAudioBuffer]
    C --> E[StreamingVAD]
    D --> F[StreamingASREngine]
    E --> G[HeuristicEngine]
    F --> G
    G --> H[LightweightAMDClassifier]
    H --> I[DecisionEngine]
    G --> I
    I --> J{Confidence Stable?}
    J -->|Yes| K[Final HUMAN or MACHINE]
    J -->|Uncertain| L[AsyncLLMFallback]
    L --> I
    J -->|2s Timeout| M[Best Available or NOTSURE]
    K --> N[WebSocket Final Response]
    M --> N
```

## Runtime Flow

1. A client connects to `/ws/amd`.
2. The server creates one `AMDStreamingSession` with isolated buffer, VAD, ASR state, decision engine, and fallback state.
3. The client streams 16 kHz mono PCM16 audio frames as base64 JSON messages.
4. Each audio chunk is converted to float samples and added to a rolling 2 second buffer.
5. VAD processes the 20 ms frame and updates streaming timing features.
6. ASR re-decodes the current rolling window when enough audio has arrived and the decode interval has elapsed.
7. Heuristics score the transcript and VAD behavior for `HUMAN` and `MACHINE`.
8. The lightweight classifier optionally blends transcript probability into the heuristic scores.
9. The decision engine normalizes scores, applies EMA smoothing, locks stable labels, and prevents weak flip-flopping.
10. If confidence reaches the early-decision threshold, the service returns immediately.
11. If the session remains uncertain, the optional LLM fallback can run asynchronously without blocking the real-time loop.
12. At 2 seconds, the service finalizes with the best available label or `NOTSURE` if no useful signal exists.

## Implementation Details

### WebSocket Server

`server.py` owns the FastAPI application and the `/ws/amd` WebSocket endpoint. Each connection receives a unique session id and a dedicated `AMDStreamingSession`.

Responsibilities:

- Accept WebSocket connections
- Decode incoming JSON audio messages
- Maintain per-session pipeline state
- Start a watchdog that guarantees finalization
- Emit partial and final JSON responses
- Log structured events for startup, partial updates, final decisions, disconnects, and errors

If a session fails unexpectedly, the server returns a safe final response:

```json
{
  "type": "final",
  "label": "NOTSURE",
  "confidence": 0.5,
  "error": "session_failure"
}
```

### Audio Streaming Layer

`audio_stream.py` handles low-level audio transport and conversion.

Core pieces:

- `SAMPLE_RATE = 16000`
- `CHUNK_MS = 20`
- `ROLLING_WINDOW_SECONDS = 2.0`
- `AudioChunk` dataclass for normalized frame metadata
- `RollingAudioBuffer` for bounded per-session memory
- PCM16 to float32 conversion utilities
- WAV loading and real-time chunk streaming helpers for tests

The service stores only the most recent 2 seconds of audio per session, keeping memory usage predictable even under concurrent calls.

### Voice Activity Detection

`vad_module.py` wraps `webrtcvad` and exposes conversational timing features through `VADStats`.

Tracked features include:

- Speech duration
- Silence duration
- Pause count
- Longest silence
- Longest continuous speech run
- Speech and silence frame counts
- Whether speech has started
- Last detected gap

If WebRTC VAD fails or is unavailable, the module falls back to RMS energy and zero-crossing-rate checks.

### Streaming ASR

`asr_engine.py` wraps `faster-whisper`.

Instead of maintaining a persistent decoder stream, the engine repeatedly decodes only the latest rolling audio window. This keeps latency low and makes the ASR layer simple to recover from.

Important behavior:

- Default model: `tiny`
- Default CPU compute type: `int8`
- CUDA auto-detection when available
- Default minimum decode interval: `350 ms` from `AMD_ASR_INTERVAL_MS`
- ASR degradation mode if model loading or decoding fails

When ASR is unavailable, the service still continues with VAD, heuristics, classifier fallback, and timeout finalization.

### Heuristic Engine

`heuristics.py` scores known machine and human pickup patterns.

Machine examples:

- `leave a message`
- `after the beep`
- `after the tone`
- `you have reached`
- `mailbox`
- `voicemail`
- `not available`

Human examples:

- `hello`
- `hi`
- `yes`
- `who is this`
- `who is calling`
- `speaking`

It also scores behavior:

- Long continuous speech with no pause increases machine confidence
- Short greeting followed by silence increases human confidence
- One-word greetings with a pause lean human
- Long transcripts without pause lean machine
- Silence-only sessions are marked as weak signal

### Lightweight Classifier

`classifier.py` provides an optional transcript classifier.

If `scikit-learn` is installed, it bootstraps a small TF-IDF + logistic regression model from seed examples. If not, it uses a keyword-based probability backup. Its output is blended into the heuristic score with conservative weighting:

```text
70% heuristic score + 30% classifier probability
```

This keeps deterministic rules in control while still giving ambiguous transcript text an additional signal.

### Decision Engine

`decision_engine.py` is the stabilization layer.

It performs:

- Score normalization
- Exponential moving average smoothing
- Best-state tracking
- Early finalization
- Timeout finalization
- Label locking after meaningful confidence
- Anti-flip protection when competing labels are close

Current decision constants:

```text
EARLY_DECISION_CONFIDENCE = 0.90
EARLY_DECISION_TIME       = 1.5 seconds
FINAL_DECISION_TIME       = 2.0 seconds
FLIP_MARGIN               = 0.12
EMA_ALPHA                 = 0.38
```

### Optional LLM Fallback

`llm_fallback.py` is intentionally advisory and non-blocking.

The fallback triggers only when:

```text
0.55 <= confidence <= 0.82
```

This means it is used for uncertain cases, not obvious human or machine answers. It can call:

- Ollama by default through `OLLAMA_URL`
- OpenAI when `AMD_LLM_BACKEND` is not `ollama` and `OPENAI_API_KEY` is set

The LLM is asked to return exactly one token: `HUMAN` or `MACHINE`. Its result is cached by transcript hash and applied only if it arrives before the final decision window.

## Project Structure

```text
.
├── main.py                  # Uvicorn entrypoint
├── server.py                # FastAPI app, WebSocket endpoint, session orchestration
├── audio_stream.py          # PCM conversion, rolling buffer, WAV streaming helpers
├── vad_module.py            # WebRTC VAD and timing feature extraction
├── asr_engine.py            # faster-whisper rolling-window ASR wrapper
├── heuristics.py            # Phrase rules and behavioral scoring
├── classifier.py            # Lightweight transcript classifier
├── decision_engine.py       # EMA aggregation and final decision rules
├── llm_fallback.py          # Optional async LLM classifier
├── client.py                # WAV-to-WebSocket test client
├── requirements.txt         # Python dependencies
└── samples/
    ├── human.wav            # Synthetic human-style fixture
    └── machine.wav          # Synthetic machine-style fixture
```

## Requirements

- Python 3.10+
- 16 kHz mono PCM16 audio
- `faster-whisper` model access for ASR mode
- Optional CUDA GPU for lower ASR latency
- Optional Ollama or OpenAI API access for LLM fallback

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run The Service

```bash
python main.py
```

The API starts on:

```text
http://127.0.0.1:8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Example health response:

```json
{
  "status": "ok",
  "asr_available": true,
  "asr_device": "cpu",
  "classifier_available": true,
  "debug": false
}
```

## WebSocket API

Endpoint:

```text
ws://127.0.0.1:8000/ws/amd
```

Send audio:

```json
{
  "event": "audio",
  "audio": "<base64 pcm16 bytes>",
  "sample_rate": 16000,
  "encoding": "pcm16"
}
```

Finish the stream:

```json
{
  "event": "end"
}
```

Partial response:

```json
{
  "type": "partial",
  "text": "hello",
  "confidence": 0.72,
  "time": 0.8
}
```

Final response:

```json
{
  "type": "final",
  "label": "HUMAN",
  "confidence": 0.91,
  "time": 1.4
}
```

Supported final labels:

- `HUMAN`
- `MACHINE`
- `NOTSURE`

## Testing With Sample Audio

Start the server first:

```bash
python main.py
```

In another terminal, stream a fixture:

```bash
python client.py --wav samples/human.wav
python client.py --wav samples/machine.wav
```

Stream your own WAV file:

```bash
python client.py --wav path/to/call.wav
```

Send chunks as fast as possible for transport/load-style validation:

```bash
python client.py --wav samples/machine.wav --no-realtime
```

Use a custom endpoint:

```bash
python client.py --url ws://127.0.0.1:8000/ws/amd --wav samples/human.wav
```

## Configuration

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `AMD_HOST` | `0.0.0.0` | Server host used by `main.py` |
| `AMD_PORT` | `8000` | Server port used by `main.py` |
| `AMD_RELOAD` | `0` | Enable Uvicorn reload when set to `1` |
| `AMD_LOG_LEVEL` | `info` | Uvicorn log level |
| `AMD_DEBUG` | `0` | Include detailed scoring/debug payloads |
| `AMD_WHISPER_MODEL` | `tiny` | Faster-Whisper model size |
| `AMD_ASR_INTERVAL_MS` | `350` | Minimum time between ASR decodes |
| `AMD_LLM_BACKEND` | `ollama` | LLM backend selector |
| `AMD_LLM_MODEL` | `phi3:mini` for Ollama, `gpt-4.1-mini` for OpenAI path | LLM model name |
| `OLLAMA_URL` | `http://127.0.0.1:11434/api/generate` | Ollama generate endpoint |
| `OPENAI_API_KEY` | unset | Enables OpenAI fallback when configured |

Enable debug output:

```bash
AMD_DEBUG=1 python main.py
```

On Windows PowerShell:

```powershell
$env:AMD_DEBUG="1"
python main.py
```

Debug partial responses include:

- Current provisional label
- Machine and human EMA scores
- ASR latency
- Heuristic/classifier reasons
- VAD timing stats

## Production Deployment Notes

- Place this service behind a telephony media bridge that can stream 16 kHz mono PCM16 audio.
- Keep the WebSocket connection short-lived per call attempt.
- Scale horizontally by running multiple service instances behind a load balancer.
- Pin and pre-download the Whisper model in production images to avoid cold-start downloads.
- Use CPU `int8` mode for simple deployments and CUDA `float16` for lower ASR latency where available.
- Capture JSON logs into your observability stack and index by `session_id`, `event`, `label`, `confidence`, and `elapsed_s`.
- Treat `NOTSURE` as a routing state, not an error. In production, it can trigger retry, human review, or a conservative fallback workflow.
- Validate thresholds with real pickup and voicemail recordings from your target carrier, region, and campaign type.

## Reliability Behavior

- The service guarantees a final response by 2 seconds through the watchdog and timeout finalization.
- ASR failure does not crash the session; the pipeline continues in degraded mode.
- LLM fallback never blocks finalization.
- Label stabilization reduces rapid decision flipping on noisy transcripts.
- Per-session memory is bounded by the rolling audio window.
- WebSocket errors return a `NOTSURE` response when possible.

## Limitations

- The included sample WAV files are synthetic fixtures for pipeline validation, not a production accuracy benchmark.
- Accuracy depends on audio quality, background noise, carrier artifacts, language, and voicemail script diversity.
- The default heuristic and classifier seed data are intentionally small and should be tuned with real call data.
- The current ASR language is English.
- The service expects mono PCM16 audio. Other formats should be transcoded before streaming.

## Roadmap Ideas

- Add benchmark scripts for precision, recall, latency, and timeout rate
- Add Dockerfile and deployment manifests
- Add Prometheus metrics for decision counts and latency percentiles
- Add multi-language phrase packs
- Add configurable rule weights through YAML or JSON
- Add call recording replay tests
- Add SIP/RTP media gateway integration examples

## License

Add your project license here before publishing or deploying externally.
