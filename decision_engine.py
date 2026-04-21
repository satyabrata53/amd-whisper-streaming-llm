"""Confidence aggregation and final decision rules for streaming AMD."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from heuristics import HUMAN, MACHINE, NOTSURE


EARLY_DECISION_CONFIDENCE = 0.90
EARLY_DECISION_TIME = 1.5
FINAL_DECISION_TIME = 2.0
FLIP_MARGIN = 0.12


@dataclass(slots=True)
class ScoreFrame:
    timestamp: float
    machine: float
    human: float
    source: str
    reasons: List[str] = field(default_factory=list)


@dataclass(slots=True)
class AggregateState:
    timestamp: float
    label: str
    confidence: float
    ema_scores: Dict[str, float]
    raw_scores: Dict[str, float]
    source: str
    reasons: List[str]


@dataclass(slots=True)
class FinalDecision:
    label: str
    confidence: float
    timestamp: float
    trigger: str
    reasons: List[str]


class DecisionEngine:
    """Stabilize noisy streaming scores and guarantee a result by 2 seconds."""

    def __init__(self, ema_alpha: float = 0.38, history_limit: int = 32) -> None:
        self.ema_alpha = ema_alpha
        self.history: Deque[ScoreFrame] = deque(maxlen=history_limit)
        self.ema_scores = {MACHINE: 0.5, HUMAN: 0.5}
        self.best_state: Optional[AggregateState] = None
        self.final_decision: Optional[FinalDecision] = None
        self._locked_label: Optional[str] = None

    def update(self, machine: float, human: float, timestamp: float, source: str, reasons: List[str]) -> AggregateState:
        total = max(machine + human, 1e-6)
        machine_norm = machine / total
        human_norm = human / total
        self.history.append(ScoreFrame(timestamp, machine_norm, human_norm, source, reasons))

        self.ema_scores[MACHINE] = (self.ema_alpha * machine_norm) + ((1 - self.ema_alpha) * self.ema_scores[MACHINE])
        self.ema_scores[HUMAN] = (self.ema_alpha * human_norm) + ((1 - self.ema_alpha) * self.ema_scores[HUMAN])

        label = MACHINE if self.ema_scores[MACHINE] >= self.ema_scores[HUMAN] else HUMAN
        confidence = max(self.ema_scores[MACHINE], self.ema_scores[HUMAN])
        label, confidence = self._stabilize_label(label, confidence)

        state = AggregateState(
            timestamp=timestamp,
            label=label,
            confidence=confidence,
            ema_scores=dict(self.ema_scores),
            raw_scores={MACHINE: machine_norm, HUMAN: human_norm},
            source=source,
            reasons=list(reasons),
        )

        if self.best_state is None or state.confidence >= self.best_state.confidence:
            self.best_state = state
        return state

    def maybe_finalize(self, state: AggregateState) -> Optional[FinalDecision]:
        if self.final_decision is not None:
            return self.final_decision

        if state.confidence >= EARLY_DECISION_CONFIDENCE and state.timestamp <= EARLY_DECISION_TIME:
            return self._finalize(state, "early")
        if state.timestamp >= FINAL_DECISION_TIME:
            return self.finalize_timeout(state.timestamp)
        return None

    def finalize_timeout(self, timestamp: float) -> FinalDecision:
        if self.final_decision is not None:
            return self.final_decision

        if self.best_state is None:
            self.final_decision = FinalDecision(
                label=NOTSURE,
                confidence=0.5,
                timestamp=timestamp,
                trigger="timeout",
                reasons=["timeout_without_signal"],
            )
            return self.final_decision

        state = self.best_state
        return self._finalize(
            AggregateState(
                timestamp=timestamp,
                label=state.label,
                confidence=state.confidence,
                ema_scores=state.ema_scores,
                raw_scores=state.raw_scores,
                source=state.source,
                reasons=state.reasons + ["timeout_best_available"],
            ),
            "timeout",
        )

    def apply_fallback_result(self, label: str, confidence: float, timestamp: float, source: str) -> AggregateState:
        if label == MACHINE:
            machine = confidence
            human = max(0.05, 1.0 - confidence)
        elif label == HUMAN:
            human = confidence
            machine = max(0.05, 1.0 - confidence)
        else:
            machine = human = 0.5
        return self.update(machine, human, timestamp, source, [f"{source}:{label.lower()}"])

    def _finalize(self, state: AggregateState, trigger: str) -> FinalDecision:
        self.final_decision = FinalDecision(
            label=state.label,
            confidence=state.confidence,
            timestamp=state.timestamp,
            trigger=trigger,
            reasons=list(state.reasons),
        )
        return self.final_decision

    def _stabilize_label(self, current_label: str, current_confidence: float) -> tuple[str, float]:
        other_label = HUMAN if current_label == MACHINE else MACHINE
        margin = self.ema_scores[current_label] - self.ema_scores[other_label]

        if self._locked_label is None and current_confidence >= 0.78:
            self._locked_label = current_label
            return current_label, current_confidence

        if self._locked_label is None:
            return current_label, current_confidence

        if current_label != self._locked_label and margin < FLIP_MARGIN:
            locked_confidence = self.ema_scores[self._locked_label]
            return self._locked_label, locked_confidence

        if current_label != self._locked_label and margin >= FLIP_MARGIN:
            self._locked_label = current_label

        return current_label, current_confidence
