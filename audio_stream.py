"""
audio_stream.py — Real-time WAV streaming simulator for AMD pipeline.
Streams audio in fixed 20ms chunks, mimicking Asterisk FD3 behavior.
"""

import wave
import time
import threading
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable


CHUNK_MS       = 20          # ms per chunk
SAMPLE_RATE    = 16_000      # Hz (Whisper expects 16kHz)
SAMPLES_PER_CHUNK = int(SAMPLE_RATE * CHUNK_MS / 1000)   # 320 samples
MAX_BUFFER_SEC = 2.0
MAX_BUFFER_SAMPLES = int(SAMPLE_RATE * MAX_BUFFER_SEC)


@dataclass
class AudioChunk:
    index:      int
    timestamp:  float          # seconds from stream start
    samples:    np.ndarray     # float32, shape (SAMPLES_PER_CHUNK,)
    rms:        float          # root-mean-square energy


class AudioBuffer:
    """Thread-safe rolling audio buffer (max 2.0 s)."""

    def __init__(self):
        self._lock    = threading.Lock()
        self._samples = np.zeros(MAX_BUFFER_SAMPLES, dtype=np.float32)
        self._write   = 0          # total samples written (monotonic)
        self._chunks: deque[AudioChunk] = deque()

    # ------------------------------------------------------------------ #
    def push(self, chunk: AudioChunk) -> None:
        with self._lock:
            start = self._write % MAX_BUFFER_SAMPLES
            end   = start + len(chunk.samples)
            if end <= MAX_BUFFER_SAMPLES:
                self._samples[start:end] = chunk.samples
            else:
                cut = MAX_BUFFER_SAMPLES - start
                self._samples[start:]  = chunk.samples[:cut]
                self._samples[:end - MAX_BUFFER_SAMPLES] = chunk.samples[cut:]
            self._write += len(chunk.samples)
            self._chunks.append(chunk)
            # evict chunks older than 2 s
            cutoff = self._write - MAX_BUFFER_SAMPLES
            while self._chunks and (self._chunks[0].index * SAMPLES_PER_CHUNK) < cutoff:
                self._chunks.popleft()

    def snapshot(self) -> np.ndarray:
        """Return a copy of the current rolling window as float32 PCM."""
        with self._lock:
            filled = min(self._write, MAX_BUFFER_SAMPLES)
            if self._write <= MAX_BUFFER_SAMPLES:
                return self._samples[:filled].copy()
            start = self._write % MAX_BUFFER_SAMPLES
            return np.concatenate([self._samples[start:], self._samples[:start]])

    def total_seconds(self) -> float:
        with self._lock:
            return self._write / SAMPLE_RATE

    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)


# ------------------------------------------------------------------ #

class AudioStreamer:
    """
    Reads a WAV file and emits chunks in real-time at 20 ms intervals.
    Calls `on_chunk(AudioChunk)` in the streaming thread.
    """

    def __init__(
        self,
        wav_path:  str,
        buffer:    AudioBuffer,
        on_chunk:  Callable[[AudioChunk], None],
        realtime:  bool = True,
    ):
        self.wav_path  = wav_path
        self.buffer    = buffer
        self.on_chunk  = on_chunk
        self.realtime  = realtime
        self._stop     = threading.Event()
        self._thread:  Optional[threading.Thread] = None

    # ------------------------------------------------------------------ #
    def _load_wav(self, path: str) -> np.ndarray:
        with wave.open(path, "rb") as wf:
            n_ch    = wf.getnchannels()
            sw      = wf.getsampwidth()
            rate    = wf.getframerate()
            frames  = wf.readframes(wf.getnframes())

        dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
        pcm   = np.frombuffer(frames, dtype=dtype).astype(np.float32)

        # mix down to mono
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch).mean(axis=1)

        # resample to 16 kHz if needed (simple linear interp)
        if rate != SAMPLE_RATE:
            target_len = int(len(pcm) * SAMPLE_RATE / rate)
            pcm = np.interp(
                np.linspace(0, len(pcm) - 1, target_len),
                np.arange(len(pcm)),
                pcm,
            )

        # normalize to [-1, 1]
        peak = np.abs(pcm).max()
        if peak > 0:
            pcm /= peak
        return pcm.astype(np.float32)

    # ------------------------------------------------------------------ #
    def _stream(self) -> None:
        audio   = self._load_wav(self.wav_path)
        n_total = len(audio)
        idx     = 0
        chunk_i = 0
        t_start = time.perf_counter()

        while not self._stop.is_set() and idx < n_total:
            t_chunk_start = time.perf_counter()

            end      = min(idx + SAMPLES_PER_CHUNK, n_total)
            samples  = audio[idx:end]

            # zero-pad final short chunk
            if len(samples) < SAMPLES_PER_CHUNK:
                samples = np.concatenate(
                    [samples, np.zeros(SAMPLES_PER_CHUNK - len(samples), dtype=np.float32)]
                )

            rms   = float(np.sqrt(np.mean(samples ** 2)))
            ts    = (t_chunk_start - t_start)
            chunk = AudioChunk(index=chunk_i, timestamp=ts, samples=samples, rms=rms)

            self.buffer.push(chunk)
            self.on_chunk(chunk)

            idx     += SAMPLES_PER_CHUNK
            chunk_i += 1

            if self.realtime:
                elapsed  = time.perf_counter() - t_chunk_start
                leftover = (CHUNK_MS / 1000.0) - elapsed
                if leftover > 0:
                    time.sleep(leftover)

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self._thread = threading.Thread(target=self._stream, daemon=True, name="AudioStreamer")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def join(self) -> None:
        if self._thread:
            self._thread.join()


# ------------------------------------------------------------------ #
# Synthetic WAV generator (for testing without a real file)
# ------------------------------------------------------------------ #

def generate_test_wav(path: str, text_type: str = "machine", duration: float = 3.0) -> None:
    """
    Generate a synthetic test WAV using pyttsx3 / gTTS when available,
    otherwise generate a tone-based placeholder.
    """
    import struct

    sr        = SAMPLE_RATE
    n_samples = int(sr * duration)

    if text_type == "machine":
        # Simulate continuous speech (voicemail greeting): long tone burst
        freq = 220.0
        t    = np.linspace(0, duration, n_samples, endpoint=False)
        pcm  = (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        # add some amplitude modulation to simulate speech rhythm
        pcm *= 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)
    else:
        # Simulate short human greeting: short burst then silence
        burst = int(sr * 0.4)
        t     = np.linspace(0, 0.4, burst, endpoint=False)
        pcm   = np.zeros(n_samples, dtype=np.float32)
        pcm[:burst] = 0.4 * np.sin(2 * np.pi * 350.0 * t)

    # convert float32 → int16
    pcm_i16 = (pcm * 32767).clip(-32768, 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
