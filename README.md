# 🎯 AMD — Answering Machine Detection System

> **Ultra-low-latency call classification for Asterisk AGI pipelines.**  
> Detects HUMAN · MACHINE · NOTSURE within a hard **≤ 2.0 second** window.

---

## Table of Contents

- [What It Does](#what-it-does)
- [How It Works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Running the Test Harness](#running-the-test-harness)
- [Connecting to Asterisk](#connecting-to-asterisk)
- [Configuration Reference](#configuration-reference)
- [Module Overview](#module-overview)
- [Expected Output Format](#expected-output-format)
- [Troubleshooting](#troubleshooting)
- [Performance Tuning](#performance-tuning)

---

## What It Does

AMD listens to the first 0–2 seconds of an incoming call and classifies it:

| Label | Meaning | Example trigger |
|---|---|---|
| `MACHINE` | Voicemail / IVR / auto-attendant | `"please leave your message"` |
| `HUMAN` | Live person answered | `"hello"`, `"yes"` |
| `NOTSURE` | Could not determine in time | Silence, background noise |

It integrates directly into **Asterisk AGI** and returns the result to your dialplan so you can branch to a voicemail drop, hang up, or connect a live agent — before anyone wastes time.

---

## How It Works

```
Asterisk FD3 (or WAV file)
        │
        ▼  20ms chunks
 ┌─────────────────┐
 │  AudioStreamer  │  Streams fixed 20ms PCM chunks
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │  AudioBuffer    │  Thread-safe ring buffer (max 2.0 s)
 └────────┬────────┘
          │  snapshot every 250ms
          ▼
 ┌─────────────────┐
 │   ASR Engine    │  faster-whisper (GPU, beam_size=1)
 │  (GPU Whisper)  │  Partial transcripts every 250ms
 └────────┬────────┘
          │  partial text
          ▼
 ┌─────────────────┐     ┌──────────────────────┐
 │ HeuristicEngine │────▶│ SpeechActivityDetect │
 │ (text patterns) │     │ (audio energy / SAD) │
 └────────┬────────┘     └──────────────────────┘
          │  (label, confidence)
          ▼
 ┌─────────────────┐     ┌──────────────────────┐
 │ DecisionEngine  │◀────│   LLMAsync (Ollama)  │
 │  timing rules   │     │  non-blocking phi3   │
 └────────┬────────┘     └──────────────────────┘
          │
          ▼
   HUMAN / MACHINE / NOTSURE
```

**Decision rules (in strict priority order):**

1. `confidence ≥ 0.95` → return **immediately** (any time)
2. `elapsed ≥ 1.5 s` AND `confidence ≥ 0.85` → return **early**
3. `elapsed = 2.0 s` → return **best available** (hard timeout, no exceptions)

---

## Requirements

### System

| Requirement | Minimum | Recommended |
|---|---|---|
| OS | Ubuntu 20.04 / Debian 11 | Ubuntu 22.04 LTS |
| Python | 3.10 | 3.11+ |
| RAM | 4 GB | 8 GB |
| GPU | NVIDIA with CUDA 11.8 | RTX 3060+ / CUDA 12.x |
| GPU VRAM | 2 GB (tiny model) | 4 GB (small model) |
| Asterisk | 16+ | 20 LTS |

> **No GPU?** The system falls back to CPU automatically. Expect ~3× slower ASR (still within 2 s on modern hardware for the `tiny` model, but not guaranteed).

### Python Packages

```
numpy>=1.24.0
faster-whisper>=0.10.0
torch>=2.0.0        # GPU path
```

### External Services

- **Ollama** — local LLM inference server (optional but recommended for ambiguous calls)

---

## Installation

### 1. Clone / copy the project

```bash
git clone https://github.com/your-org/amd-system.git
cd amd-system
```

Or simply place all six `.py` files in a single directory:

```
amd_system/
├── audio_stream.py
├── asr_engine.py
├── heuristics.py
├── decision_engine.py
├── llm_async.py
└── main.py
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

**GPU path (recommended):**

```bash
# Install PyTorch with CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Install faster-whisper and numpy
pip install faster-whisper numpy
```

**CPU fallback (no GPU):**

```bash
pip install faster-whisper numpy torch
```

### 4. Install and start Ollama (LLM fallback)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Start the Ollama server
ollama serve &

# Pull the phi3 model (~2.3 GB)
ollama pull phi3
```

> Skip this step if you don't need the LLM fallback. The system works without Ollama — ambiguous calls will resolve at the 2.0 s hard timeout instead.

### 5. Verify GPU is visible

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True  NVIDIA GeForce RTX 3060
```

---

## Quick Start

### Run all three test scenarios (no GPU, no Ollama needed)

```bash
cd amd_system
python main.py --all
```

This runs three built-in scenarios using the stub ASR engine — no model download required:

```
# SCENARIO: MACHINE
[1.33s] DECISION: MACHINE  (conf=1.00, trigger=immediate)

# SCENARIO: HUMAN  
[1.65s] DECISION: HUMAN    (conf=0.93, trigger=early)

# SCENARIO: AMBIGUOUS
[2.00s] DECISION: NOTSURE  (conf=0.00, trigger=timeout)
```

### Run with a real WAV file

```bash
python main.py --wav /path/to/call.wav --real-asr
```

> The WAV file can be any sample rate or channel count — the system resamples to 16 kHz mono automatically.

### Run a single scenario with verbose logging

```bash
python main.py --scenario human --verbose
```

---

## Running the Test Harness

The streaming test harness is built into `main.py`. It simulates real-time Asterisk audio by reading a WAV file and streaming it in 20ms chunks with proper timing delays.

### CLI options

| Flag | Default | Description |
|---|---|---|
| `--wav FILE` | None | Path to input WAV file. Omit to use synthetic audio. |
| `--scenario` | `machine` | Synthetic test scenario: `machine`, `human`, `ambiguous` |
| `--real-asr` | Off | Use real faster-whisper model instead of stub |
| `--verbose` | Off | Enable DEBUG-level logging (chunk timestamps, RMS, etc.) |
| `--all` | Off | Run all three scenarios sequentially |

### Examples

```bash
# Synthetic machine scenario, stub ASR, minimal logging
python main.py --scenario machine

# Real WAV file, real GPU ASR
python main.py --wav recordings/voicemail_sample.wav --real-asr

# Debug a specific call — see every chunk
python main.py --wav recordings/call.wav --real-asr --verbose

# Regression test all scenarios
python main.py --all
```

### What the harness logs

```
[0.22s] asr='please'           → NOTSURE (0.45) [no_match]
[0.67s] asr='please lea'       → NOTSURE (0.45) [no_match]
[1.33s] asr='please leave your'→ MACHINE (1.00) [machine_prefix:'leave your']
[1.33s] DECISION: MACHINE      (conf=1.00, trigger=immediate, reason=machine_prefix:'leave your')
```

Each log line includes:
- **Timestamp** — seconds from first audio chunk
- **Partial ASR transcript** — what Whisper has heard so far
- **Heuristic label + confidence** — current best guess
- **Match reason** — which rule fired
- **Decision line** — final output with trigger type

---

## Connecting to Asterisk

### Overview

The AMD system runs as an **AGI script**. Asterisk records the first few seconds of audio and passes the WAV path to the script, which prints the result to stdout. Your dialplan reads the result and branches accordingly.

### Step 1 — Copy the AGI wrapper

Create `/var/lib/asterisk/agi-bin/amd_agi.sh`:

```bash
#!/bin/bash
# AMD AGI wrapper script
# Asterisk calls this after recording a short audio sample.

WAV_FILE="$1"
AMD_DIR="/opt/amd_system"
VENV="$AMD_DIR/.venv/bin/python3"

# Run AMD and capture result
RESULT=$($VENV $AMD_DIR/main.py --wav "$WAV_FILE" --real-asr 2>/dev/null | grep "FINAL DECISION" | awk '{print $4}')

# Echo result back to Asterisk AGI interface
echo "SET VARIABLE AMD_RESULT $RESULT"
```

Make it executable:

```bash
chmod +x /var/lib/asterisk/agi-bin/amd_agi.sh
```

### Step 2 — Create the Python AGI script (recommended)

For tighter integration, use a Python AGI script instead of the shell wrapper.

Create `/var/lib/asterisk/agi-bin/amd_agi.py`:

```python
#!/opt/amd_system/.venv/bin/python3
"""
Asterisk AGI — AMD integration script.
Reads audio from AGI environment, runs AMD, sets AMD_RESULT channel variable.
"""

import sys
import os
import tempfile
import subprocess

# Read AGI environment variables from stdin
agi_vars = {}
while True:
    line = sys.stdin.readline().strip()
    if not line:
        break
    if line.startswith("agi_"):
        key, _, val = line.partition(": ")
        agi_vars[key] = val

def agi_send(cmd):
    sys.stdout.write(cmd + "\n")
    sys.stdout.flush()
    return sys.stdin.readline().strip()

# Record 2.5 seconds of audio to a temp file
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir="/dev/shm") as f:
    wav_path = f.name

# Record via Asterisk (2500ms max, silence detection after 500ms)
agi_send(f"RECORD FILE {wav_path[:-4]} wav 2500 2500 BEEP s=0.5")

# Run AMD
amd_dir = "/opt/amd_system"
venv_python = f"{amd_dir}/.venv/bin/python3"

try:
    result = subprocess.run(
        [venv_python, f"{amd_dir}/main.py", "--wav", wav_path, "--real-asr"],
        capture_output=True, text=True, timeout=3.0
    )
    # Parse decision from output
    label = "NOTSURE"
    for line in result.stdout.splitlines():
        if "FINAL DECISION:" in line:
            parts = line.split("FINAL DECISION:")
            if len(parts) > 1:
                label = parts[1].strip().split()[0]
            break
except Exception:
    label = "NOTSURE"
finally:
    try:
        os.unlink(wav_path)
    except Exception:
        pass

# Set the channel variable so dialplan can read it
agi_send(f'SET VARIABLE AMD_RESULT "{label}"')
agi_send("VERBOSE \"AMD result: " + label + "\" 1")
```

Make it executable:

```bash
chmod +x /var/lib/asterisk/agi-bin/amd_agi.py
```

### Step 3 — Add dialplan in extensions.conf

```ini
[outbound-calls]

; ── Outbound call answered ─────────────────────────────────────────
exten => s,1,NoOp(Call answered — running AMD)
 same => n,AGI(amd_agi.py)
 same => n,NoOp(AMD result: ${AMD_RESULT})

; ── Branch on result ───────────────────────────────────────────────
 same => n,GotoIf($["${AMD_RESULT}" = "MACHINE"]?machine,1)
 same => n,GotoIf($["${AMD_RESULT}" = "HUMAN"]?human,1)
 same => n,Goto(notsure,1)          ; NOTSURE fallback

; ── Machine: drop a pre-recorded voicemail ─────────────────────────
exten => machine,1,NoOp(Voicemail detected — dropping message)
 same => n,Wait(1)
 same => n,Playback(/var/lib/asterisk/sounds/voicemail_drop)
 same => n,Hangup()

; ── Human: connect to agent ────────────────────────────────────────
exten => human,1,NoOp(Human detected — connecting agent)
 same => n,Dial(SIP/agent-queue,30)
 same => n,Hangup()

; ── Not sure: send to agent just in case ───────────────────────────
exten => notsure,1,NoOp(Uncertain — routing to agent)
 same => n,Dial(SIP/agent-queue,30)
 same => n,Hangup()
```

### Step 4 — Reload Asterisk dialplan

```bash
asterisk -rx "dialplan reload"
```

### Step 5 — Test the connection

```bash
# Tail Asterisk logs while placing a test call
tail -f /var/log/asterisk/full | grep -E "AMD|amd"
```

You should see:

```
[Nov 21 14:32:01] VERBOSE[12345] pbx.c: AMD result: MACHINE
```

---

## Configuration Reference

All tunable constants live at the top of each module file. No config file is needed — edit the constants directly.

### decision_engine.py

```python
TIMEOUT_HARD_S   = 2.0    # Hard kill — never increase beyond 2.0 s
TIMEOUT_EARLY_S  = 1.5    # Early return threshold
CONF_IMMEDIATE   = 0.95   # Immediate return confidence floor
CONF_EARLY       = 0.85   # Early return confidence floor
```

### asr_engine.py

```python
INTERVAL_MS_MIN = 200     # Minimum poll interval (ms)
INTERVAL_MS_MAX = 300     # Maximum poll interval (ms)
# In __init__: model_size="tiny"   change to "small" for +accuracy
```

### heuristics.py

```python
# SpeechActivityDetector
ENERGY_THRESHOLD = 0.02   # RMS threshold for speech vs silence
SILENCE_MIN_S    = 0.10   # Min silence gap to register
BURST_MAX_S      = 0.60   # Max burst duration to count as human-like

# Bias weights (tune for your noise environment)
# machine_bias: +0.08 at >1.2s continuous speech
# human_bias:   +0.05 at silence→burst pattern
```

### llm_async.py

```python
OLLAMA_URL   = "http://localhost:11434/api/generate"
LLM_MODEL    = "phi3"       # Change to "llama3" for better accuracy
LLM_TIMEOUT  = 1.5          # Request timeout in seconds

TRIGGER_LOW  = 0.50         # Only call LLM if confidence >= this
TRIGGER_HIGH = 0.90         # Only call LLM if confidence < this
```

### audio_stream.py

```python
CHUNK_MS          = 20      # Chunk duration in milliseconds
SAMPLE_RATE       = 16_000  # Hz — Whisper expects 16kHz
MAX_BUFFER_SEC    = 2.0     # Rolling buffer length
```

---

## Module Overview

| File | What it does |
|---|---|
| `audio_stream.py` | Reads WAV / FD3 pipe, emits 20ms chunks, maintains ring buffer |
| `asr_engine.py` | Runs GPU Whisper every 250ms, produces partial transcripts |
| `heuristics.py` | Matches text patterns, runs speech activity detector |
| `decision_engine.py` | Enforces timing rules, fires hard 2.0 s watchdog |
| `llm_async.py` | Non-blocking Ollama call for ambiguous cases |
| `main.py` | Wires everything together, CLI, test harness |

---

## Expected Output Format

Every run prints the final decision in this format:

```
============================================================
  ✅  FINAL DECISION: MACHINE
      confidence : 1.00
      elapsed    : 1.326s
      trigger    : immediate
      reason     : machine_prefix:'leave your'
============================================================
Summary: chunks_received=65 asr_calls=3 wall_time=1.327s decision_at=1.326s
🚀  Early detection achieved (<= 1.5 s)
```

**Trigger values:**

| Trigger | Meaning |
|---|---|
| `immediate` | confidence ≥ 0.95, fired as soon as pattern matched |
| `early` | elapsed ≥ 1.5 s and confidence ≥ 0.85 |
| `timeout` | Hard 2.0 s deadline reached — best available result returned |

---

## Troubleshooting

### `CUDA not available` warning at startup

```
CUDA not available — falling back to CPU int8
```

**Fix:** Verify your CUDA installation:

```bash
nvidia-smi                          # should show GPU
python3 -c "import torch; print(torch.version.cuda)"
# If this prints None, reinstall torch with CUDA:
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### `Failed to load faster-whisper`

```bash
pip install faster-whisper
# If that fails on CUDA machines:
pip install faster-whisper ctranslate2
```

### LLM call fails / Ollama not running

```
LLM call failed: <urlopen error [Errno 111] Connection refused>
```

**Fix:**

```bash
ollama serve          # start the server
ollama list           # verify phi3 is pulled
ollama pull phi3      # re-pull if missing
```

The system continues working without Ollama — ambiguous calls just return NOTSURE at timeout.

### Decision arrives after 2.0 s

This should never happen. If you see `⚠️ EXCEEDED 2.0 s`, check:

1. Is the machine under CPU saturation? Check `htop`.
2. Is Whisper running on GPU? Look for `CUDA available` in the startup log.
3. Is the poll interval too high? Verify `INTERVAL_MS_MAX = 300` in `asr_engine.py`.

### Asterisk AGI script returns `NOTSURE` for everything

1. Check the WAV file is being recorded correctly:

```bash
arecord -f S16_LE -r 16000 -d 2 test.wav && python main.py --wav test.wav --real-asr
```

2. Enable verbose logging to see what ASR is producing:

```bash
python main.py --wav test.wav --real-asr --verbose
```

3. Verify the Whisper model downloaded correctly:

```python
from faster_whisper import WhisperModel
m = WhisperModel("tiny", device="cpu")
segs, _ = m.transcribe("test.wav")
print(list(segs))
```

### No partial transcripts appearing

The ASR engine waits for at least 0.2 s of buffered audio before the first inference. If the WAV file is silent or too short, no transcripts are generated and the system falls back to audio SAD heuristics only.

---

## Performance Tuning

### Accuracy vs. speed trade-offs

| Model | VRAM | Avg ASR latency | WER | Recommendation |
|---|---|---|---|---|
| `tiny` | ~1 GB | ~80ms | ~12% | Default — fastest |
| `small` | ~2 GB | ~200ms | ~9% | Better for noisy lines |
| `base` | ~1.5 GB | ~120ms | ~10% | Middle ground |

Change model in `main.py`:

```python
self._asr = ASREngine(model_size="small", ...)   # was "tiny"
```

### Reduce first-call latency

Whisper has a JIT compilation cost on the very first inference. Pre-warm at startup by running a silent dummy decode before the first real call:

```python
# Add to AMDPipeline.preload():
import numpy as np
dummy = np.zeros(16000, dtype=np.float32)   # 1 second of silence
self._asr._model.transcribe(dummy, beam_size=1, language="en")
```

### Tune confidence thresholds

For **noisier phone lines** (lower SNR), loosen thresholds:

```python
# decision_engine.py
CONF_IMMEDIATE = 0.92   # was 0.95
CONF_EARLY     = 0.80   # was 0.85
```

For **high-precision environments** where false positives are costly:

```python
CONF_IMMEDIATE = 0.97
CONF_EARLY     = 0.90
```

### Add custom machine patterns

Edit the pattern tables in `heuristics.py`:

```python
_MACHINE_PREFIX_PATTERNS = [
    ("leave your message",   0.97),
    ("after the tone",       0.97),
    # Add your own:
    ("your call is important", 0.94),
    ("all agents are busy",    0.93),
    ...
]
```

---

## Project Structure

```
amd_system/
├── main.py              # Orchestrator + CLI + test harness
├── audio_stream.py      # WAV reader, 20ms chunker, ring buffer
├── asr_engine.py        # GPU Whisper streaming ASR
├── heuristics.py        # Text patterns + speech activity detector
├── decision_engine.py   # Timing rules + 2.0s watchdog
├── llm_async.py         # Non-blocking Ollama LLM fallback
└── requirements.txt     # Python dependencies
```

---

## License

MIT — use freely, contributions welcome.
