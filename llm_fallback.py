"""Asynchronous cached LLM fallback for uncertain AMD sessions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional

from heuristics import HUMAN, MACHINE, NOTSURE

logger = logging.getLogger("amd.llm")

LLM_TRIGGER_MIN = 0.55
LLM_TRIGGER_MAX = 0.82
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("AMD_LLM_MODEL", "phi3:mini")

SYSTEM_PROMPT = (
    "You are an answering machine detector for short phone-call openings. "
    "Classify the transcript as HUMAN or MACHINE. "
    "Return exactly one token: HUMAN or MACHINE."
)


@dataclass(slots=True)
class LLMResult:
    label: str
    confidence: float
    cached: bool = False


class AsyncLLMFallback:
    """Optional non-blocking fallback. Safe to ignore when unavailable."""

    def __init__(self, timeout_s: float = 0.8) -> None:
        self.timeout_s = timeout_s
        self._cache: Dict[str, LLMResult] = {}
        self._task: Optional[asyncio.Task[LLMResult]] = None
        self._triggered = False

    def should_trigger(self, confidence: float, transcript: str) -> bool:
        return bool(transcript.strip()) and LLM_TRIGGER_MIN <= confidence <= LLM_TRIGGER_MAX

    def start(self, transcript: str) -> None:
        if self._triggered:
            return
        self._triggered = True
        self._task = asyncio.create_task(self._classify(transcript))

    async def poll(self) -> Optional[LLMResult]:
        if self._task is None:
            return None
        if not self._task.done():
            return None
        try:
            return self._task.result()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("LLM fallback failed: %s", exc)
            return None

    async def _classify(self, transcript: str) -> LLMResult:
        cache_key = hashlib.sha1(transcript.strip().lower().encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return LLMResult(label=cached.label, confidence=cached.confidence, cached=True)

        result = await asyncio.wait_for(asyncio.to_thread(self._sync_classify, transcript), timeout=self.timeout_s)
        self._cache[cache_key] = result
        return result

    def _sync_classify(self, transcript: str) -> LLMResult:
        backend = os.getenv("AMD_LLM_BACKEND", "ollama").strip().lower()
        if backend == "ollama":
            return self._classify_with_ollama(transcript)

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return LLMResult(label=NOTSURE, confidence=0.5)

        return self._classify_with_openai(transcript, api_key)

    def _classify_with_openai(self, transcript: str, api_key: str) -> LLMResult:
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional dependency
            logger.warning("openai package unavailable: %s", exc)
            return LLMResult(label=NOTSURE, confidence=0.5)

        try:
            client = OpenAI(api_key=api_key)
            response = client.responses.create(
                model=os.getenv("AMD_LLM_MODEL", "gpt-4.1-mini"),
                temperature=0,
                max_output_tokens=3,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcript},
                ],
            )
            output = (response.output_text or "").strip().upper()
            if output.startswith(MACHINE):
                return LLMResult(label=MACHINE, confidence=0.72)
            if output.startswith(HUMAN):
                return LLMResult(label=HUMAN, confidence=0.72)
        except Exception as exc:  # pragma: no cover - network dependency
            logger.warning("LLM request failed: %s", exc)

        return LLMResult(label=NOTSURE, confidence=0.5)

    def _classify_with_ollama(self, transcript: str) -> LLMResult:
        payload = json.dumps(
            {
                "model": OLLAMA_MODEL,
                "prompt": f"{SYSTEM_PROMPT}\n\nTranscript: {transcript}",
                "stream": False,
                "options": {"temperature": 0, "num_predict": 4},
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            logger.warning("Ollama request failed: %s", exc)
            return LLMResult(label=NOTSURE, confidence=0.5)

        output = str(body.get("response", "")).strip().upper()
        if output.startswith("MACHINE"):
            return LLMResult(label=MACHINE, confidence=0.72)
        if output.startswith("HUMAN"):
            return LLMResult(label=HUMAN, confidence=0.72)
        return LLMResult(label=NOTSURE, confidence=0.5)
