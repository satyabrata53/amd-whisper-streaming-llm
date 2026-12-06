# amd-whisper-streaming-llm

Real-time Answering Machine Detection using streaming Faster-Whisper transcription and local LLM-based decision analysis.


## Overview

`amd-whisper-streaming-llm` is a local, privacy-focused real-time audio processing pipeline for detecting **AMD: Answering Machine Detection**.

In voice automation systems, it is important to know whether a call was answered by a real person or by voicemail. This decision affects what the system should do next: connect an agent, start a voice assistant, leave a message, retry later, or stop the workflow.

This project solves that problem by combining:

- Real-time audio streaming
- Faster-Whisper automatic speech recognition
- Voice activity and timing analysis
- Text-based decision logic
- Optional local LLM reasoning for uncertain cases

The system is designed to run locally for lower latency, better privacy, and easier experimentation without sending call audio to a hosted transcription or LLM service.

## Architecture

The project follows a simple pipeline architecture:

```text
┌──────────────┐
│ Audio Input  │
│ PCM16 / WAV  │
└──────┬───────┘
       │
       v
┌──────────────────────┐
│ Streaming Audio Layer │
│ chunking + buffering  │
└──────┬───────────────┘
       │
       v
┌──────────────────────┐
│ Faster-Whisper ASR    │
│ rolling transcription │
└──────┬───────────────┘
       │
       v
┌──────────────────────┐
│ Text + VAD Features   │
│ phrases, pauses, flow │
└──────┬───────────────┘
       │
       v
┌──────────────────────┐
│ Local LLM / Decision  │
│ classify call opening │
└──────┬───────────────┘
       │
       v
┌──────────────────────┐
│ Output Decision       │
│ HUMAN / MACHINE       │
└──────────────────────┘
```

At runtime, audio is streamed into a WebSocket service. The service keeps a short rolling audio buffer, transcribes the latest window with Faster-Whisper, evaluates transcript and voice activity signals, and returns a final decision within a low-latency window.

## Tech Stack

- **Python 3.10+**: Core implementation language
- **FastAPI**: WebSocket API for real-time audio streaming
- **Uvicorn**: ASGI server
- **Faster-Whisper**: Efficient Whisper-based speech recognition
- **WebRTC VAD**: Voice activity detection and silence analysis
- **NumPy**: Audio sample conversion and processing
- **scikit-learn**: Lightweight optional transcript classifier
- **Local LLM backend**: Ollama by default; OpenAI-compatible fallback is available
- **WebSockets**: Client/server audio transport

## How It Works

1. **Audio is streamed**
   - The client sends 16 kHz mono PCM16 audio frames over WebSocket.
   - A test client can stream WAV files in real time.

2. **Audio is buffered**
   - The service stores only a short rolling window of recent audio.
   - This keeps memory usage predictable for each call session.

3. **Voice activity is analyzed**
   - WebRTC VAD detects speech and silence.
   - The system tracks pause count, speech duration, silence duration, and continuous speech runs.

4. **Speech is transcribed**
   - Faster-Whisper transcribes the rolling audio window.
   - The ASR layer is designed to degrade gracefully if the model is unavailable.

5. **Text is scored**
   - The transcript is checked for human pickup phrases such as `hello`, `hi`, and `who is this`.
   - It is also checked for voicemail phrases such as `leave a message`, `after the beep`, and `voicemail`.

6. **A decision is made**
   - Heuristic scores, VAD behavior, optional classifier output, and optional local LLM results are combined.
   - The final output is one of:
     - `HUMAN`
     - `MACHINE`
     - `NOTSURE`

7. **A result is returned**
   - The WebSocket sends partial updates while audio is being processed.
   - A final decision is returned within the configured decision window.

## Installation

Clone the repository:

```bash
git clone https://github.com/satyabrata53/amd-whisper-streaming-llm.git
cd amd-whisper-streaming-llm
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional: configure a local LLM backend with Ollama.

```bash
ollama serve
ollama pull phi3:mini
```

Placeholder: update the model name if your local LLM setup uses a different model.

## Usage

Start the server:

```bash
python main.py
```

By default, the API is available at:

```text
http://127.0.0.1:8000
```

Check service health:

```bash
curl http://127.0.0.1:8000/health
```

Stream a sample human pickup:

```bash
python client.py --wav samples/human.wav
```

Stream a sample machine pickup:

```bash
python client.py --wav samples/machine.wav
```

Stream a custom WAV file:

```bash
python client.py --wav path/to/audio.wav
```

Run without real-time pacing for faster local testing:

```bash
python client.py --wav samples/machine.wav --no-realtime
```

### WebSocket Input

Endpoint:

```text
ws://127.0.0.1:8000/ws/amd
```

Audio message:

```json
{
  "event": "audio",
  "audio": "<base64 encoded pcm16 audio>",
  "sample_rate": 16000,
  "encoding": "pcm16"
}
```

End message:

```json
{
  "event": "end"
}
```

## Example Output

Partial response:

```json
{
  "type": "partial",
  "text": "hello",
  "confidence": 0.72,
  "time": 0.8
}
```

Final human response:

```json
{
  "type": "final",
  "label": "HUMAN",
  "confidence": 0.91,
  "time": 1.4
}
```

Final machine response:

```json
{
  "type": "final",
  "label": "MACHINE",
  "confidence": 0.93,
  "time": 1.8
}
```

Debug mode can include additional fields such as intermediate label, VAD stats, ASR latency, and scoring reasons.

```bash
AMD_DEBUG=1 python main.py
```

## Use Cases

- Outbound calling systems that need to distinguish people from voicemail
- Voice AI agents that should start only when a human answers
- Contact center automation
- Sales dialers and lead qualification pipelines
- Appointment reminder and notification systems
- Research into low-latency speech processing and local LLM decision pipelines
- Offline or privacy-sensitive call analysis

## Key Features

- Real-time WebSocket audio ingestion
- Streaming-style Faster-Whisper transcription
- Local-first design for privacy and low latency
- Rolling audio buffer instead of full-call storage
- WebRTC VAD-based speech and silence analysis
- Human and machine phrase heuristics
- Optional lightweight classifier for ambiguous transcripts
- Optional local LLM fallback for decision support
- Final decision output suitable for automation workflows
- Structured JSON responses
- Simple test client for WAV replay

## Configuration

Common environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `AMD_HOST` | `0.0.0.0` | Server host |
| `AMD_PORT` | `8000` | Server port |
| `AMD_RELOAD` | `0` | Enable development reload |
| `AMD_LOG_LEVEL` | `info` | Server log level |
| `AMD_DEBUG` | `0` | Include debug fields in responses |
| `AMD_WHISPER_MODEL` | `tiny` | Faster-Whisper model size |
| `AMD_ASR_INTERVAL_MS` | `350` | Minimum interval between ASR decodes |
| `AMD_LLM_BACKEND` | `ollama` | Local LLM backend selector |
| `AMD_LLM_MODEL` | `phi3:mini` | Local LLM model name |
| `OLLAMA_URL` | `http://127.0.0.1:11434/api/generate` | Ollama API endpoint |
| `OPENAI_API_KEY` | unset | Optional OpenAI-compatible fallback |

## Roadmap

- Add Dockerfile and containerized deployment examples
- Add benchmark scripts for accuracy and latency measurement
- Add Prometheus or OpenTelemetry metrics
- Add more real-world voicemail and human pickup test fixtures
- Add configurable phrase rules and scoring weights
- Add multilingual ASR and phrase packs
- Add SIP/RTP integration examples
- Add automated test coverage for decision logic
- Add model selection guidance for CPU and GPU deployments

## Contributing

Contributions are welcome.

Good areas to improve:

- Better evaluation datasets
- More robust call-opening heuristics
- Additional local LLM backends
- Latency benchmarks
- Deployment examples
- Documentation improvements

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Make a focused change.
4. Test the pipeline locally.
5. Open a pull request with a clear description of the change.

## License

Placeholder: add the project license here before public release.
