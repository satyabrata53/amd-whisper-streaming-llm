"""
asr_engine.py — GPU-accelerated streaming ASR using faster-whisper.

Runs Whisper inference every 200–300 ms on the rolling audio buffer.
Produces partial transcripts without waiting for segment completion.
Falls back gracefully when CUDA is unavailable (CPU float32).
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Optional, Callable, List

import numpy as np

logger = logging.getLogger("asr_engine")


# ------------------------------------------------------------------ #
@dataclass
class ASRResult:
    timestamp:  float          # seconds from stream start
    text:       str            # partial transcript (lower-cased, stripped)
    is_partial: bool = True
    latency_ms: float = 0.0   # inference wall-clock time


class ASREngine:
    """
    Wraps faster-whisper for low-latency streaming transcription.

    * Pre-loads model at init (no per-call warm-up).
    * Polls the audio buffer every `interval_ms` (200–300 ms).
    * Calls `on_transcript(ASRResult)` in its own thread.
    * Falls back to CPU if CUDA is not available.
    """

    INTERVAL_MS_MIN = 200
    INTERVAL_MS_MAX = 300

    def __init__(
        self,
        model_size:   str = "tiny",
        on_transcript: Optional[Callable[[ASRResult], None]] = None,
        interval_ms:  int = 250,
    ):
        self.model_size    = model_size
        self.on_transcript = on_transcript
        self.interval_ms   = max(self.INTERVAL_MS_MIN,
                                 min(self.INTERVAL_MS_MAX, interval_ms))
        self._model        = None
        self._device       = "cpu"
        self._compute_type = "int8"

        self._buffer_ref:  Optional["AudioBuffer"] = None  # set via attach()
        self._t_start:     Optional[float] = None
        self._stop         = threading.Event()
        self._thread:      Optional[threading.Thread] = None
        self._last_text:   str = ""
        self._lock         = threading.Lock()

    # ------------------------------------------------------------------ #
    def load_model(self) -> None:
        """Pre-load Whisper model.  Must be called before start()."""
        try:
            from faster_whisper import WhisperModel
            import torch
            if torch.cuda.is_available():
                self._device       = "cuda"
                self._compute_type = "float16"
                logger.info("CUDA available — using GPU float16")
            else:
                logger.warning("CUDA not available — falling back to CPU int8")
        except ImportError:
            logger.warning("torch not found — falling back to CPU int8")

        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.model_size,
                device=self._device,
                compute_type=self._compute_type,
                num_workers=1,
            )
            logger.info(f"Whisper '{self.model_size}' loaded on {self._device}/{self._compute_type}")
        except Exception as exc:
            logger.error(f"Failed to load faster-whisper: {exc}")
            self._model = None

    # ------------------------------------------------------------------ #
    def attach(self, buffer: "AudioBuffer", t_start: float) -> None:
        self._buffer_ref = buffer
        self._t_start    = t_start

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if not self._buffer_ref:
            raise RuntimeError("Call attach() before start()")
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="ASREngine"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    # ------------------------------------------------------------------ #
    def _transcribe(self, audio: np.ndarray) -> str:
        if self._model is None:
            return ""
        try:
            t0 = time.perf_counter()
            segments, _ = self._model.transcribe(
                audio,
                language="en",
                beam_size=1,            # MANDATORY — speed critical
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,       # we do our own VAD-like logic
                without_timestamps=True,
            )
            text = " ".join(seg.text for seg in segments).strip().lower()
            ms   = (time.perf_counter() - t0) * 1000
            logger.debug(f"ASR [{ms:.0f}ms] → '{text}'")
            return text
        except Exception as exc:
            logger.warning(f"ASR transcribe error: {exc}")
            return ""

    # ------------------------------------------------------------------ #
    def _run_loop(self) -> None:
        interval_s = self.interval_ms / 1000.0
        while not self._stop.is_set():
            t_loop = time.perf_counter()

            if self._buffer_ref and self._buffer_ref.total_seconds() >= 0.2:
                audio   = self._buffer_ref.snapshot()
                t_inf   = time.perf_counter()
                text    = self._transcribe(audio)
                lat_ms  = (time.perf_counter() - t_inf) * 1000

                if text:
                    ts = time.perf_counter() - self._t_start
                    result = ASRResult(
                        timestamp  = ts,
                        text       = text,
                        is_partial = True,
                        latency_ms = lat_ms,
                    )
                    with self._lock:
                        self._last_text = text
                    if self.on_transcript:
                        self.on_transcript(result)

            elapsed  = time.perf_counter() - t_loop
            leftover = interval_s - elapsed
            if leftover > 0:
                time.sleep(leftover)

    # ------------------------------------------------------------------ #
    @property
    def last_text(self) -> str:
        with self._lock:
            return self._last_text


# ------------------------------------------------------------------ #
# Stub ASR (no faster-whisper installed) for CI / unit tests
# ------------------------------------------------------------------ #

class StubASREngine(ASREngine):
    """
    Deterministic stub that replays pre-set transcripts at fixed timestamps.
    Useful for testing the pipeline without a real model.
    """

    def __init__(
        self,
        script: List[tuple],           # [(delay_s, text), ...]
        on_transcript: Optional[Callable[[ASRResult], None]] = None,
    ):
        super().__init__(model_size="stub", on_transcript=on_transcript)
        self._script = script

    def load_model(self) -> None:
        logger.info("StubASREngine: model load skipped")

    def _run_loop(self) -> None:
        for delay_s, text in self._script:
            if self._stop.is_set():
                break
            time.sleep(delay_s)
            ts = time.perf_counter() - self._t_start
            result = ASRResult(timestamp=ts, text=text, is_partial=True, latency_ms=0.0)
            with self._lock:
                self._last_text = text
            if self.on_transcript:
                self.on_transcript(result)
