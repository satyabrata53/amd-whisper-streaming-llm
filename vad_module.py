"""Voice activity detection and conversational timing features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from audio_stream import CHUNK_MS, SAMPLE_RATE

try:
    import webrtcvad  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    webrtcvad = None


@dataclass(slots=True)
class VADStats:
    speech_duration: float
    silence_duration: float
    pause_count: int
    longest_silence: float
    longest_speech_run: float
    speech_frames: int
    silence_frames: int
    speech_started: bool
    last_gap: float


class StreamingVAD:
    """WebRTC VAD with a simple energy fallback and streaming stats."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = CHUNK_MS,
        aggressiveness: int = 2,
        energy_threshold: float = 0.018,
        pause_threshold_ms: int = 160,
    ) -> None:
        if frame_ms not in (10, 20, 30):
            raise ValueError("webrtcvad supports 10, 20, or 30 ms frames only")

        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_duration = frame_ms / 1000.0
        self.energy_threshold = energy_threshold
        self.pause_threshold = pause_threshold_ms / 1000.0

        self._vad = webrtcvad.Vad(aggressiveness) if webrtcvad is not None else None
        self.reset()

    def reset(self) -> None:
        self._speech_duration = 0.0
        self._silence_duration = 0.0
        self._pause_count = 0
        self._longest_silence = 0.0
        self._longest_speech_run = 0.0
        self._current_speech_run = 0.0
        self._current_silence_run = 0.0
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_started = False
        self._last_gap = 0.0

    def process_chunk(self, pcm16: bytes, samples: np.ndarray) -> bool:
        is_speech = self._detect_speech(pcm16, samples)
        if is_speech:
            self._speech_frames += 1
            self._speech_duration += self.frame_duration
            self._current_speech_run += self.frame_duration
            self._longest_speech_run = max(self._longest_speech_run, self._current_speech_run)

            if self._current_silence_run >= self.pause_threshold and self._speech_started:
                self._pause_count += 1
            self._last_gap = self._current_silence_run
            self._current_silence_run = 0.0
            self._speech_started = True
        else:
            self._silence_frames += 1
            self._silence_duration += self.frame_duration
            self._current_silence_run += self.frame_duration
            self._longest_silence = max(self._longest_silence, self._current_silence_run)
            self._current_speech_run = 0.0

        return is_speech

    def snapshot(self) -> VADStats:
        return VADStats(
            speech_duration=self._speech_duration,
            silence_duration=self._silence_duration,
            pause_count=self._pause_count,
            longest_silence=self._longest_silence,
            longest_speech_run=self._longest_speech_run,
            speech_frames=self._speech_frames,
            silence_frames=self._silence_frames,
            speech_started=self._speech_started,
            last_gap=self._last_gap,
        )

    def _detect_speech(self, pcm16: bytes, samples: np.ndarray) -> bool:
        if self._vad is not None:
            try:
                return bool(self._vad.is_speech(pcm16, self.sample_rate))
            except Exception:
                pass

        if len(samples) == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(samples))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.int8))))) if len(samples) > 1 else 0.0
        return rms >= self.energy_threshold or (rms >= self.energy_threshold * 0.75 and zcr > 0.05)
