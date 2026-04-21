"""Audio streaming utilities for the real-time AMD service."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Deque, Iterable, Optional

import numpy as np

SAMPLE_RATE = 16_000
CHUNK_MS = 20
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)
ROLLING_WINDOW_SECONDS = 2.0
ROLLING_WINDOW_SAMPLES = int(SAMPLE_RATE * ROLLING_WINDOW_SECONDS)


@dataclass(slots=True)
class AudioChunk:
    """Single PCM16 frame pushed through the pipeline."""

    index: int
    timestamp: float
    pcm16: bytes
    samples: np.ndarray
    duration: float
    rms: float


class RollingAudioBuffer:
    """Small rolling buffer optimized for short-lived AMD sessions."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, window_seconds: float = ROLLING_WINDOW_SECONDS):
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.max_samples = int(sample_rate * window_seconds)
        self._chunks: Deque[AudioChunk] = deque()
        self._sample_count = 0

    def add_chunk(self, chunk: AudioChunk) -> None:
        self._chunks.append(chunk)
        self._sample_count += len(chunk.samples)
        while self._sample_count > self.max_samples and self._chunks:
            removed = self._chunks.popleft()
            self._sample_count -= len(removed.samples)

    def get_audio(self, max_seconds: Optional[float] = None) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)

        chunks = list(self._chunks)
        if max_seconds is not None:
            max_samples = int(self.sample_rate * max_seconds)
            collected = 0
            selected: list[np.ndarray] = []
            for chunk in reversed(chunks):
                selected.append(chunk.samples)
                collected += len(chunk.samples)
                if collected >= max_samples:
                    break
            chunks_audio = list(reversed(selected))
            audio = np.concatenate(chunks_audio)
            return audio[-max_samples:]

        return np.concatenate([chunk.samples for chunk in chunks])

    def total_duration(self) -> float:
        return self._sample_count / self.sample_rate

    def chunk_count(self) -> int:
        return len(self._chunks)


def pcm16_bytes_to_float32(payload: bytes) -> np.ndarray:
    if not payload:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def build_chunk(index: int, timestamp: float, pcm16: bytes) -> AudioChunk:
    samples = pcm16_bytes_to_float32(pcm16)
    duration = len(samples) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
    return AudioChunk(
        index=index,
        timestamp=timestamp,
        pcm16=pcm16,
        samples=samples,
        duration=duration,
        rms=rms,
    )


def decode_ws_message(raw: str) -> tuple[Optional[str], Optional[bytes], dict]:
    """Decode a websocket payload into event name, pcm payload, and full body."""

    body = json.loads(raw)
    event = body.get("event", "audio")
    audio_b64 = body.get("audio")
    pcm16 = base64.b64decode(audio_b64) if audio_b64 else None
    return event, pcm16, body


def encode_ws_audio_message(pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
    return json.dumps(
        {
            "event": "audio",
            "audio": base64.b64encode(pcm16).decode("ascii"),
            "sample_rate": sample_rate,
            "encoding": "pcm16",
        }
    )


def load_wav_pcm16(path: str | Path, target_sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        payload = wav_file.readframes(wav_file.getnframes())

    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sample_width)
    if dtype is None:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    audio = np.frombuffer(payload, dtype=dtype).astype(np.float32)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != target_sample_rate:
        target_length = int(len(audio) * target_sample_rate / sample_rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_length),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32)


async def stream_wav_chunks(
    path: str | Path,
    chunk_ms: int = CHUNK_MS,
    realtime: bool = True,
) -> AsyncIterator[AudioChunk]:
    """Yield wav chunks in real time for the websocket test client."""

    audio = load_wav_pcm16(path)
    chunk_samples = int(SAMPLE_RATE * chunk_ms / 1000)
    started = time.perf_counter()
    chunk_index = 0

    for offset in range(0, len(audio), chunk_samples):
        chunk_audio = audio[offset : offset + chunk_samples]
        if len(chunk_audio) < chunk_samples:
            chunk_audio = np.pad(chunk_audio, (0, chunk_samples - len(chunk_audio)))

        timestamp = chunk_index * (chunk_ms / 1000.0)
        chunk = AudioChunk(
            index=chunk_index,
            timestamp=timestamp,
            pcm16=float32_to_pcm16_bytes(chunk_audio),
            samples=chunk_audio.astype(np.float32, copy=False),
            duration=chunk_ms / 1000.0,
            rms=float(np.sqrt(np.mean(np.square(chunk_audio)))) if len(chunk_audio) else 0.0,
        )
        yield chunk
        chunk_index += 1

        if realtime:
            target = started + timestamp + chunk.duration
            await asyncio.sleep(max(0.0, target - time.perf_counter()))


def generate_synthetic_speech_like_wav(
    path: str | Path,
    label: str,
    duration: float = 2.4,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """
    Generate lightweight speech-like test assets.

    These clips are transport/VAD fixtures, not high-fidelity human speech.
    """

    sample_count = int(duration * sample_rate)
    t = np.linspace(0, duration, sample_count, endpoint=False)
    audio = np.zeros(sample_count, dtype=np.float32)

    if label.upper() == "MACHINE":
        carrier = np.sin(2 * np.pi * 210 * t) * 0.25
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)
        audio = carrier * envelope
        audio += 0.04 * np.sin(2 * np.pi * 620 * t)
    else:
        greeting = min(int(0.42 * sample_rate), sample_count)
        greeting_t = np.linspace(0, greeting / sample_rate, greeting, endpoint=False)
        burst = 0.35 * np.sin(2 * np.pi * 320 * greeting_t)
        burst *= np.hanning(greeting)
        audio[:greeting] = burst
        silence_start = greeting + int(0.15 * sample_rate)
        if silence_start < sample_count:
            tail = sample_count - silence_start
            tail_t = np.linspace(0, tail / sample_rate, tail, endpoint=False)
            audio[silence_start:] = 0.08 * np.sin(2 * np.pi * 250 * tail_t) * np.hanning(tail)

    pcm16 = float32_to_pcm16_bytes(audio)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16)
