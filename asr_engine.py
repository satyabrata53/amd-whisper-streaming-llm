"""Streaming ASR wrapper around faster-whisper with graceful degradation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger("amd.asr")


@dataclass(slots=True)
class ASRUpdate:
    text: str
    delta_text: str
    latency_ms: float
    degraded: bool


class StreamingASREngine:
    """
    Re-decodes only the rolling window for low latency.

    faster-whisper does not expose persistent decoder state for this use case,
    so we keep the last 2 seconds of audio and produce incremental transcript
    updates from that short window.
    """

    def __init__(
        self,
        model_size: str = "tiny",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: str = "en",
        min_decode_interval_ms: int = 320,
        rolling_window_s: float = 2.0,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.min_decode_interval_ms = min_decode_interval_ms
        self.rolling_window_s = rolling_window_s

        self._model = None
        self._last_decode_at = 0.0
        self._last_text = ""
        self._available = False
        self._load_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # pragma: no cover - optional dependency
            self._load_error = f"faster-whisper unavailable: {exc}"
            logger.warning(self._load_error)
            return

        selected_device = self.device or "cpu"
        selected_compute_type = self.compute_type or "int8"
        try:
            import torch  # type: ignore

            if self.device is None and torch.cuda.is_available():
                selected_device = "cuda"
                selected_compute_type = self.compute_type or "float16"
        except Exception:
            pass

        try:
            self._model = WhisperModel(
                self.model_size,
                device=selected_device,
                compute_type=selected_compute_type,
                num_workers=1,
            )
            self.device = selected_device
            self.compute_type = selected_compute_type
            self._available = True
            logger.info("Loaded faster-whisper model size=%s device=%s compute=%s", self.model_size, self.device, self.compute_type)
        except Exception as exc:  # pragma: no cover - optional dependency
            self._load_error = f"failed to load faster-whisper: {exc}"
            logger.warning(self._load_error)
            self._model = None

    def clone_for_session(self) -> "StreamingASREngine":
        clone = StreamingASREngine(
            model_size=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            language=self.language,
            min_decode_interval_ms=self.min_decode_interval_ms,
            rolling_window_s=self.rolling_window_s,
        )
        clone._model = self._model
        clone._available = self._available
        clone._load_error = self._load_error
        return clone

    def should_decode(self, elapsed_s: float, buffered_s: float) -> bool:
        if buffered_s < 0.3:
            return False
        now = time.perf_counter()
        if (now - self._last_decode_at) * 1000.0 < self.min_decode_interval_ms:
            return False
        return True

    def decode(self, audio: np.ndarray) -> ASRUpdate:
        if not self._available or self._model is None:
            return ASRUpdate(text=self._last_text, delta_text="", latency_ms=0.0, degraded=True)

        started = time.perf_counter()
        try:
            segments, _ = self._model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip().lower()
        except Exception as exc:  # pragma: no cover - runtime dependency
            logger.warning("ASR decode failed: %s", exc)
            return ASRUpdate(text=self._last_text, delta_text="", latency_ms=0.0, degraded=True)

        self._last_decode_at = time.perf_counter()
        latency_ms = (self._last_decode_at - started) * 1000.0
        delta_text = self._compute_delta(self._last_text, text)
        self._last_text = text
        return ASRUpdate(text=text, delta_text=delta_text, latency_ms=latency_ms, degraded=False)

    @staticmethod
    def _compute_delta(previous: str, current: str) -> str:
        if not previous:
            return current
        if current.startswith(previous):
            return current[len(previous) :].strip()

        previous_words = previous.split()
        current_words = current.split()
        overlap = 0
        max_overlap = min(len(previous_words), len(current_words))
        for size in range(max_overlap, 0, -1):
            if previous_words[-size:] == current_words[:size]:
                overlap = size
                break
        return " ".join(current_words[overlap:])
