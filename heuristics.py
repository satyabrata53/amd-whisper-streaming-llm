"""
heuristics.py — Text + audio heuristic scoring for AMD.

All rules run synchronously on every partial transcript update.
Returns a (label, confidence) tuple that feeds the decision engine.
"""

import re
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Tuple, List, Optional

import numpy as np

logger = logging.getLogger("heuristics")

# ------------------------------------------------------------------ #
# Label constants
# ------------------------------------------------------------------ #
MACHINE  = "MACHINE"
HUMAN    = "HUMAN"
NOTSURE  = "NOTSURE"

# ------------------------------------------------------------------ #
# Pattern tables
# ------------------------------------------------------------------ #

# Prefix patterns — matched from start-of-transcript (after stripping)
_MACHINE_PREFIX_PATTERNS: List[Tuple[str, float]] = [
    ("leave your message",  0.97),
    ("after the tone",      0.97),
    ("leave your",          0.96),
    ("not available",       0.95),
    ("voicemail",           0.97),
    ("press 1",             0.95),
    ("please leave",        0.95),
    ("leave a message",     0.97),
    ("at the tone",         0.96),
    ("your call",           0.93),
    ("cannot take",         0.94),
    ("is not available",    0.95),
    ("leave me a",          0.94),
    ("record your message", 0.96),
    ("you have reached",    0.95),
    ("we are unable",       0.94),
    ("thank you for calling", 0.94),
]

# Substring patterns (anywhere in transcript)
_MACHINE_SUBSTR_PATTERNS: List[Tuple[str, float]] = [
    ("voicemail",        0.97),
    ("after the beep",   0.97),
    ("after the tone",   0.97),
    ("please leave",     0.95),
    ("leave a message",  0.97),
    ("not available",    0.95),
    ("press 1",          0.95),
    ("press one",        0.95),
    ("automated",        0.92),
    ("this is a recording", 0.96),
]

# Human patterns (short greetings → high confidence when text is short)
_HUMAN_PATTERNS: List[Tuple[str, float]] = [
    ("hello",       0.88),
    ("hi ",         0.87),
    ("hi,",         0.87),
    ("^hi$",        0.87),
    ("yes",         0.85),
    ("who is this", 0.90),
    ("who's calling", 0.90),
    ("speaking",    0.86),
    ("this is",     0.82),      # "this is [name]"
]


# ------------------------------------------------------------------ #
@dataclass
class HeuristicResult:
    label:      str    = NOTSURE
    confidence: float  = 0.0
    reason:     str    = ""
    timestamp:  float  = 0.0


# ------------------------------------------------------------------ #
class SpeechActivityDetector:
    """
    Lightweight energy-based speech/silence detector.
    Tracks cumulative speech duration and detects silence→burst patterns.
    """

    ENERGY_THRESHOLD = 0.02        # RMS threshold for "speech"
    SILENCE_MIN_S    = 0.10        # min silence gap to register
    BURST_MAX_S      = 0.60        # short burst ≤ this → human-like

    def __init__(self, sample_rate: int = 16_000, chunk_ms: int = 20):
        self._sr        = sample_rate
        self._chunk_s   = chunk_ms / 1000.0
        self._history:  deque = deque(maxlen=200)   # 200 × 20ms = 4 s
        self._speech_s  = 0.0
        self._silence_s = 0.0
        self._in_silence = False
        self._bursts:   List[float] = []             # burst durations (s)

    def push_rms(self, rms: float) -> None:
        is_speech = rms >= self.ENERGY_THRESHOLD
        self._history.append(is_speech)
        if is_speech:
            self._speech_s  += self._chunk_s
            if self._in_silence:
                # silence → speech transition: new burst
                self._in_silence = False
                self._bursts.append(0.0)
            if self._bursts:
                self._bursts[-1] += self._chunk_s
        else:
            self._silence_s  += self._chunk_s
            self._in_silence  = True

    # ------------------------------------------------------------------ #
    def machine_bias(self) -> float:
        """
        Returns extra confidence bonus toward MACHINE.
        Continuous speech > 1.2 s with no silence → machine greeting.
        """
        if self._speech_s >= 1.2 and self._silence_s < 0.05:
            return 0.08
        if self._speech_s >= 0.8 and self._silence_s < 0.03:
            return 0.04
        return 0.0

    def human_bias(self) -> float:
        """
        Returns extra confidence bonus toward HUMAN.
        Short burst (< 0.6 s) preceded by silence → human pickup.
        """
        if len(self._bursts) >= 1:
            latest = self._bursts[-1]
            if latest <= self.BURST_MAX_S and self._silence_s >= self.SILENCE_MIN_S:
                return 0.05
        return 0.0

    @property
    def speech_seconds(self) -> float:
        return self._speech_s

    @property
    def silence_seconds(self) -> float:
        return self._silence_s


# ------------------------------------------------------------------ #

class HeuristicEngine:
    """
    Stateful heuristic engine.
    Call evaluate(text, elapsed_s) after each ASR update.
    Call push_audio(rms) for every 20ms chunk to feed SAD.
    """

    def __init__(self):
        self._sad              = SpeechActivityDetector()
        self._best:            Optional[HeuristicResult] = None
        self._machine_prefixed = False   # whether a machine prefix was matched

    # ------------------------------------------------------------------ #
    def push_audio(self, rms: float) -> None:
        self._sad.push_rms(rms)

    # ------------------------------------------------------------------ #
    def evaluate(self, text: str, elapsed_s: float) -> HeuristicResult:
        text = text.strip().lower()

        # ── 1. Machine prefix match (highest priority) ──────────────── #
        for pattern, base_conf in _MACHINE_PREFIX_PATTERNS:
            if text.startswith(pattern) or pattern in text[:40]:
                conf   = min(1.0, base_conf + self._sad.machine_bias())
                reason = f"machine_prefix:'{pattern}'"
                result = HeuristicResult(MACHINE, conf, reason, elapsed_s)
                self._best = result
                logger.debug(f"[{elapsed_s:.2f}s] {reason} → {conf:.2f}")
                return result

        # ── 2. Machine substring match ───────────────────────────────── #
        for pattern, base_conf in _MACHINE_SUBSTR_PATTERNS:
            if re.search(re.escape(pattern), text):
                conf   = min(1.0, base_conf + self._sad.machine_bias())
                reason = f"machine_substr:'{pattern}'"
                result = HeuristicResult(MACHINE, conf, reason, elapsed_s)
                self._best = result
                logger.debug(f"[{elapsed_s:.2f}s] {reason} → {conf:.2f}")
                return result

        # ── 3. Human greeting match ──────────────────────────────────── #
        for pattern, base_conf in _HUMAN_PATTERNS:
            if re.search(pattern, text):
                # bonus if transcript is short (short = direct greeting)
                length_bonus = 0.05 if len(text) < 15 else 0.0
                conf         = min(1.0, base_conf + length_bonus + self._sad.human_bias())
                reason       = f"human_pattern:'{pattern}'"
                result       = HeuristicResult(HUMAN, conf, reason, elapsed_s)
                if self._best is None or conf > self._best.confidence:
                    self._best = result
                logger.debug(f"[{elapsed_s:.2f}s] {reason} → {conf:.2f}")
                return result

        # ── 4. Audio-only signals (no text match) ───────────────────── #
        m_bias = self._sad.machine_bias()
        h_bias = self._sad.human_bias()

        if m_bias > 0:
            conf   = 0.55 + m_bias
            reason = "audio:continuous_speech"
            result = HeuristicResult(MACHINE, conf, reason, elapsed_s)
            if self._best is None or conf > self._best.confidence:
                self._best = result
            return result

        if h_bias > 0:
            conf   = 0.55 + h_bias
            reason = "audio:silence_burst"
            result = HeuristicResult(HUMAN, conf, reason, elapsed_s)
            if self._best is None or conf > self._best.confidence:
                self._best = result
            return result

        # ── 5. NOTSURE fallback ──────────────────────────────────────── #
        result = HeuristicResult(NOTSURE, 0.45, "no_match", elapsed_s)
        if self._best is None:
            self._best = result
        return result

    # ------------------------------------------------------------------ #
    @property
    def best(self) -> Optional[HeuristicResult]:
        return self._best

    @property
    def sad(self) -> SpeechActivityDetector:
        return self._sad
