"""Optional lightweight transcript classifier for ambiguous calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from heuristics import HUMAN, MACHINE

SEED_DATA = [
    ("please leave a message after the beep", MACHINE),
    ("you have reached the voicemail box", MACHINE),
    ("record your message after the tone", MACHINE),
    ("press 1 for sales", MACHINE),
    ("the person you called is not available", MACHINE),
    ("hello", HUMAN),
    ("hi", HUMAN),
    ("yes speaking", HUMAN),
    ("who is this", HUMAN),
    ("hello this is alex", HUMAN),
]


@dataclass(slots=True)
class ClassifierResult:
    machine_probability: float
    human_probability: float
    available: bool
    source: str


class LightweightAMDClassifier:
    def __init__(self) -> None:
        self._model = None
        self._vectorizer = None
        self._available = False
        self._source = "keyword"
        self._bootstrap()

    @property
    def available(self) -> bool:
        return self._available

    def _bootstrap(self) -> None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
        except Exception:
            self._available = True
            self._source = "keyword"
            return

        texts = [text for text, _ in SEED_DATA]
        labels = [1 if label == MACHINE else 0 for _, label in SEED_DATA]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        features = self._vectorizer.fit_transform(texts)
        self._model = LogisticRegression(max_iter=500)
        self._model.fit(features, labels)
        self._available = True
        self._source = "tfidf_logreg"

    def predict(self, text: str) -> Optional[ClassifierResult]:
        normalized = text.strip().lower()
        if not normalized or not self._available:
            return None

        if self._model is not None and self._vectorizer is not None:
            features = self._vectorizer.transform([normalized])
            machine_probability = float(self._model.predict_proba(features)[0][1])
        else:
            machine_probability = self._keyword_probability(normalized)

        human_probability = 1.0 - machine_probability
        return ClassifierResult(
            machine_probability=machine_probability,
            human_probability=human_probability,
            available=True,
            source=self._source,
        )

    @staticmethod
    def _keyword_probability(text: str) -> float:
        machine_hits = sum(1 for phrase, label in SEED_DATA if label == MACHINE and phrase.split()[0] in text)
        human_hits = sum(1 for phrase, label in SEED_DATA if label == HUMAN and phrase.split()[0] in text)
        total = max(machine_hits + human_hits, 1)
        base = machine_hits / total
        return min(max(0.2 + (0.6 * base), 0.05), 0.95)
