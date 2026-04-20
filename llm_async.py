"""
llm_async.py — Non-blocking LLM fallback via Ollama (phi3 / llama3).

CRITICAL CONTRACT:
  • LLM runs in a separate daemon thread.
  • LLM NEVER blocks the main decision loop.
  • If the decision is already made when the result arrives → discarded.
"""

import time
import threading
import logging
import json
from typing import Optional, Callable

logger = logging.getLogger("llm_async")

# ------------------------------------------------------------------ #
OLLAMA_URL   = "http://localhost:11434/api/generate"
LLM_MODEL    = "phi3"          # lightweight, fast on CPU
LLM_TIMEOUT  = 1.5             # hard request timeout (s)

TRIGGER_LOW  = 0.50            # only call LLM if confidence is in [0.50, 0.90)
TRIGGER_HIGH = 0.90


SYSTEM_PROMPT = (
    "You are an answering machine detector. "
    "Given a phone call transcript snippet, respond ONLY with a JSON object: "
    '{"label": "MACHINE" | "HUMAN" | "NOTSURE", "confidence": 0.0-1.0}. '
    "No explanation, no markdown, just the JSON object."
)


# ------------------------------------------------------------------ #

class LLMAsync:
    """
    Fires an Ollama request in a background thread.
    Calls `on_result(label, confidence)` when complete — caller is
    responsible for ignoring stale results (see DecisionEngine.submit_llm_result).
    """

    def __init__(
        self,
        on_result: Optional[Callable[[str, float], None]] = None,
        model:     str = LLM_MODEL,
    ):
        self._on_result  = on_result
        self._model      = model
        self._triggered  = False
        self._lock       = threading.Lock()

    # ------------------------------------------------------------------ #
    def maybe_trigger(self, transcript: str, confidence: float) -> bool:
        """
        Trigger LLM only if confidence is in the ambiguous range.
        Returns True if a request was fired.
        """
        if confidence < TRIGGER_LOW or confidence >= TRIGGER_HIGH:
            return False
        with self._lock:
            if self._triggered:
                return False
            self._triggered = True

        logger.info(f"LLM triggered (conf={confidence:.2f}, text='{transcript[:60]}')")
        t = threading.Thread(
            target=self._call_ollama,
            args=(transcript,),
            daemon=True,
            name="LLMAsync",
        )
        t.start()
        return True

    # ------------------------------------------------------------------ #
    def _call_ollama(self, transcript: str) -> None:
        try:
            import urllib.request

            prompt  = f"Transcript: \"{transcript}\""
            payload = json.dumps({
                "model":  self._model,
                "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 60},
            }).encode()

            req = urllib.request.Request(
                OLLAMA_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
                body = json.loads(resp.read().decode())
            raw  = body.get("response", "").strip()
            self._parse_and_deliver(raw)

        except Exception as exc:
            logger.warning(f"LLM call failed: {exc}")
            # Deliver NOTSURE so engine can ignore gracefully
            if self._on_result:
                self._on_result("NOTSURE", 0.0)

    # ------------------------------------------------------------------ #
    def _parse_and_deliver(self, raw: str) -> None:
        try:
            # strip markdown fences if model added them
            clean = raw.replace("```json", "").replace("```", "").strip()
            data  = json.loads(clean)
            label = str(data.get("label", "NOTSURE")).upper()
            conf  = float(data.get("confidence", 0.5))
            if label not in ("MACHINE", "HUMAN", "NOTSURE"):
                label = "NOTSURE"
            logger.info(f"LLM result: {label} ({conf:.2f})")
            if self._on_result:
                self._on_result(label, conf)
        except Exception as exc:
            logger.warning(f"LLM parse error: {exc} | raw='{raw}'")
            if self._on_result:
                self._on_result("NOTSURE", 0.0)


# ------------------------------------------------------------------ #
# Stub for testing without Ollama running
# ------------------------------------------------------------------ #

class StubLLMAsync(LLMAsync):
    """Returns a fixed canned response after a configurable delay."""

    def __init__(
        self,
        canned_label: str   = "NOTSURE",
        canned_conf:  float = 0.60,
        delay_s:      float = 0.8,
        on_result: Optional[Callable[[str, float], None]] = None,
    ):
        super().__init__(on_result=on_result)
        self._canned_label = canned_label
        self._canned_conf  = canned_conf
        self._delay_s      = delay_s

    def _call_ollama(self, transcript: str) -> None:
        time.sleep(self._delay_s)
        logger.info(f"StubLLM result: {self._canned_label} ({self._canned_conf:.2f})")
        if self._on_result:
            self._on_result(self._canned_label, self._canned_conf)
