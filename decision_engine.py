"""
decision_engine.py — Timing-controlled AMD decision engine.

Strict rules:
  • confidence ≥ 0.95              → RETURN IMMEDIATELY
  • time ≥ 1.5 s AND conf ≥ 0.85  → RETURN
  • HARD TIMEOUT 2.0 s             → RETURN BEST (or NOTSURE)

Thread-safe; can be polled or driven by callbacks.
"""

import time
import threading
import logging
from dataclasses import dataclass
from typing import Optional, Callable

from heuristics import HeuristicResult, MACHINE, HUMAN, NOTSURE

logger = logging.getLogger("decision_engine")

# ------------------------------------------------------------------ #
TIMEOUT_HARD_S   = 2.0
TIMEOUT_EARLY_S  = 1.5
CONF_IMMEDIATE   = 0.95
CONF_EARLY       = 0.85


@dataclass
class Decision:
    label:      str
    confidence: float
    reason:     str
    elapsed_s:  float
    trigger:    str      # "immediate" | "early" | "timeout"

    def __str__(self) -> str:
        return (
            f"[{self.elapsed_s:.2f}s] DECISION: {self.label} "
            f"(conf={self.confidence:.2f}, trigger={self.trigger}, reason={self.reason})"
        )


# ------------------------------------------------------------------ #

class DecisionEngine:
    """
    Consumes HeuristicResult updates and fires a Decision exactly once.

    Usage:
        engine = DecisionEngine(on_decision=my_callback)
        engine.start()
        # feed updates:
        engine.update(heuristic_result)
        # ... at 2.0 s the timeout fires automatically
    """

    def __init__(
        self,
        on_decision: Optional[Callable[[Decision], None]] = None,
    ):
        self._on_decision = on_decision
        self._t_start:     Optional[float] = None
        self._decided      = threading.Event()
        self._decision:    Optional[Decision] = None
        self._lock         = threading.Lock()

        # Watchdog thread fires hard timeout
        self._watchdog:    Optional[threading.Thread] = None
        self._latest_hr:   Optional[HeuristicResult] = None

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self._t_start = time.perf_counter()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="DecisionWatchdog"
        )
        self._watchdog.start()
        logger.info("DecisionEngine started — hard timeout in 2.0 s")

    # ------------------------------------------------------------------ #
    def update(self, hr: HeuristicResult) -> None:
        """Feed a new heuristic result.  May trigger an immediate decision."""
        if self._decided.is_set():
            return

        with self._lock:
            self._latest_hr = hr

        elapsed = self._elapsed()
        label   = hr.label
        conf    = hr.confidence

        # Rule 1: Immediate (any time) — conf ≥ 0.95
        if conf >= CONF_IMMEDIATE and label != NOTSURE:
            self._emit(label, conf, hr.reason, "immediate")
            return

        # Rule 2: Early return — time ≥ 1.5 s AND conf ≥ 0.85
        if elapsed >= TIMEOUT_EARLY_S and conf >= CONF_EARLY and label != NOTSURE:
            self._emit(label, conf, hr.reason, "early")
            return

    # ------------------------------------------------------------------ #
    def _watchdog_loop(self) -> None:
        """Fires the hard 2.0 s timeout."""
        deadline = self._t_start + TIMEOUT_HARD_S
        while not self._decided.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                self._fire_timeout()
                return
            # sleep in short increments to stay responsive
            time.sleep(min(remaining, 0.05))

    def _fire_timeout(self) -> None:
        if self._decided.is_set():
            return
        with self._lock:
            hr = self._latest_hr

        if hr and hr.label != NOTSURE:
            self._emit(hr.label, hr.confidence, hr.reason + "+timeout", "timeout")
        else:
            self._emit(NOTSURE, 0.0, "hard_timeout_no_signal", "timeout")

    # ------------------------------------------------------------------ #
    def _emit(self, label: str, conf: float, reason: str, trigger: str) -> None:
        if self._decided.is_set():
            return
        elapsed = self._elapsed()
        decision = Decision(
            label      = label,
            confidence = conf,
            reason     = reason,
            elapsed_s  = elapsed,
            trigger    = trigger,
        )
        with self._lock:
            self._decision = decision
        self._decided.set()
        logger.info(str(decision))
        if self._on_decision:
            self._on_decision(decision)

    # ------------------------------------------------------------------ #
    def wait(self, timeout: float = TIMEOUT_HARD_S + 0.5) -> Optional[Decision]:
        """Block until a decision is made (or timeout + buffer)."""
        self._decided.wait(timeout=timeout)
        with self._lock:
            return self._decision

    @property
    def is_decided(self) -> bool:
        return self._decided.is_set()

    @property
    def decision(self) -> Optional[Decision]:
        with self._lock:
            return self._decision

    def _elapsed(self) -> float:
        if self._t_start is None:
            return 0.0
        return time.perf_counter() - self._t_start

    # ------------------------------------------------------------------ #
    # Allow LLM to submit a late result (ignored if already decided)
    # ------------------------------------------------------------------ #
    def submit_llm_result(self, label: str, conf: float) -> bool:
        """
        Returns True if the LLM result was accepted (influenced the decision),
        False if it arrived too late and was discarded.
        """
        if self._decided.is_set():
            logger.debug(f"LLM result ({label} {conf:.2f}) arrived AFTER decision — ignored")
            return False
        # treat as a heuristic update
        from heuristics import HeuristicResult
        hr = HeuristicResult(
            label      = label,
            confidence = conf,
            reason     = "llm_fallback",
            timestamp  = self._elapsed(),
        )
        self.update(hr)
        return True
