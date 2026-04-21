"""Heuristic scoring for real-time answering machine detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List

from vad_module import VADStats

HUMAN = "HUMAN"
MACHINE = "MACHINE"
NOTSURE = "NOTSURE"


@dataclass(frozen=True, slots=True)
class PatternRule:
    value: str
    score: float
    mode: str = "substring"


@dataclass(slots=True)
class HeuristicOutcome:
    text: str
    scores: Dict[str, float]
    top_label: str
    top_confidence: float
    reasons: List[str] = field(default_factory=list)


MACHINE_RULES: tuple[PatternRule, ...] = (
    PatternRule("leave a message", 0.72, "substring"),
    PatternRule("leave your message", 0.75, "substring"),
    PatternRule("after the beep", 0.82, "substring"),
    PatternRule("after the tone", 0.82, "substring"),
    PatternRule("not available", 0.74, "substring"),
    PatternRule("record your message", 0.84, "substring"),
    PatternRule("press", 0.68, "substring"),
    PatternRule("you have reached", 0.74, "prefix"),
    PatternRule(r"\bmailbox\b", 0.76, "regex"),
    PatternRule(r"\bvoicemail\b", 0.86, "regex"),
    PatternRule(r"\bautomated\b", 0.70, "regex"),
)

HUMAN_RULES: tuple[PatternRule, ...] = (
    PatternRule("hello", 0.72, "prefix"),
    PatternRule("hi", 0.68, "prefix"),
    PatternRule("yes", 0.66, "prefix"),
    PatternRule("who is this", 0.83, "substring"),
    PatternRule("who's this", 0.83, "substring"),
    PatternRule("who is calling", 0.78, "substring"),
    PatternRule("speaking", 0.62, "substring"),
    PatternRule(r"^\b(hello|hi|yes)\b[\s\.\!\?]*$", 0.82, "regex"),
)


class HeuristicEngine:
    """Blend transcript phrases with conversational timing cues."""

    def __init__(self) -> None:
        self._last_text = ""

    def evaluate(self, text: str, vad: VADStats) -> HeuristicOutcome:
        normalized = self._normalize(text)
        machine_score = 0.0
        human_score = 0.0
        reasons: list[str] = []

        if normalized:
            for rule in MACHINE_RULES:
                if self._matches(rule, normalized):
                    machine_score += rule.score
                    reasons.append(f"machine_{rule.mode}:{rule.value}")

            for rule in HUMAN_RULES:
                if self._matches(rule, normalized):
                    human_score += rule.score
                    reasons.append(f"human_{rule.mode}:{rule.value}")

        behavior_machine, behavior_human, behavior_reasons = self._behavior_score(normalized, vad)
        machine_score += behavior_machine
        human_score += behavior_human
        reasons.extend(behavior_reasons)

        machine_score = min(machine_score, 1.0)
        human_score = min(human_score, 1.0)
        if machine_score == 0.0 and human_score == 0.0:
            top_label = NOTSURE
            top_confidence = 0.5
        elif machine_score >= human_score:
            top_label = MACHINE
            top_confidence = machine_score
        else:
            top_label = HUMAN
            top_confidence = human_score

        self._last_text = normalized or self._last_text
        return HeuristicOutcome(
            text=normalized,
            scores={MACHINE: machine_score, HUMAN: human_score},
            top_label=top_label,
            top_confidence=top_confidence,
            reasons=reasons or ["no_match"],
        )

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    @staticmethod
    def _matches(rule: PatternRule, text: str) -> bool:
        if rule.mode == "prefix":
            return text.startswith(rule.value)
        if rule.mode == "regex":
            return bool(re.search(rule.value, text))
        return rule.value in text

    def _behavior_score(self, text: str, vad: VADStats) -> tuple[float, float, list[str]]:
        machine_score = 0.0
        human_score = 0.0
        reasons: list[str] = []

        if vad.longest_speech_run >= 1.2 and vad.pause_count == 0:
            machine_score += 0.26
            reasons.append("behavior:continuous_speech")
        elif vad.longest_speech_run >= 0.85 and vad.pause_count == 0:
            machine_score += 0.14
            reasons.append("behavior:extended_greeting")

        if vad.speech_duration <= 0.65 and vad.longest_silence >= 0.2 and vad.speech_started:
            human_score += 0.24
            reasons.append("behavior:short_greeting_pause")

        if text in {"hello", "hi", "yes"} and vad.longest_silence >= 0.18:
            human_score += 0.14
            reasons.append("behavior:direct_human_pickup")

        if len(text.split()) > 7 and vad.longest_silence < 0.1:
            machine_score += 0.18
            reasons.append("behavior:long_no_pause_transcript")

        if vad.speech_duration == 0 and vad.silence_duration >= 1.0:
            reasons.append("behavior:silence_only")

        return machine_score, human_score, reasons
