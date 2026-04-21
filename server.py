"""FastAPI WebSocket server for real-time streaming AMD."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from asr_engine import StreamingASREngine
from audio_stream import ROLLING_WINDOW_SECONDS, RollingAudioBuffer, build_chunk, decode_ws_message
from classifier import LightweightAMDClassifier
from decision_engine import DecisionEngine, FINAL_DECISION_TIME
from heuristics import HUMAN, MACHINE, HeuristicEngine
from llm_fallback import AsyncLLMFallback
from vad_module import StreamingVAD


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "event"):
            payload["event"] = record.event
        if hasattr(record, "session_id"):
            payload["session_id"] = record.session_id
        if hasattr(record, "extra_data"):
            payload.update(record.extra_data)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)


configure_logging()
logger = logging.getLogger("amd.server")


@dataclass(slots=True)
class AMDConfig:
    decode_window_s: float = 2.0
    websocket_route: str = "/ws/amd"
    debug: bool = os.getenv("AMD_DEBUG", "0") == "1"


class AMDStreamingSession:
    def __init__(self, session_id: str, asr_template: StreamingASREngine, classifier: LightweightAMDClassifier, config: AMDConfig) -> None:
        self.session_id = session_id
        self.started_at = time.perf_counter()
        self.config = config

        self.buffer = RollingAudioBuffer(window_seconds=config.decode_window_s)
        self.vad = StreamingVAD()
        self.heuristics = HeuristicEngine()
        self.decision_engine = DecisionEngine()
        self.classifier = classifier
        self.llm_fallback = AsyncLLMFallback()
        self.asr = asr_template.clone_for_session()

        self._chunk_index = 0
        self._finalized = asyncio.Event()

    async def receive_audio(self, websocket: WebSocket, pcm16: bytes) -> None:
        elapsed = time.perf_counter() - self.started_at
        chunk = build_chunk(self._chunk_index, elapsed, pcm16)
        self._chunk_index += 1

        self.buffer.add_chunk(chunk)
        self.vad.process_chunk(chunk.pcm16, chunk.samples)

        llm_result = await self.llm_fallback.poll()
        if llm_result is not None and self.decision_engine.final_decision is None:
            state = self.decision_engine.apply_fallback_result(
                label=llm_result.label,
                confidence=llm_result.confidence,
                timestamp=elapsed,
                source="llm_cached" if llm_result.cached else "llm",
            )
            final = self.decision_engine.maybe_finalize(state)
            if final is not None:
                await self._send_final(websocket, final)
                return

        if not self.asr.should_decode(elapsed_s=elapsed, buffered_s=self.buffer.total_duration()):
            if elapsed >= FINAL_DECISION_TIME:
                await self._force_timeout(websocket)
            return

        update = self.asr.decode(self.buffer.get_audio(max_seconds=ROLLING_WINDOW_SECONDS))
        transcript = update.text
        vad_stats = self.vad.snapshot()
        heuristic = self.heuristics.evaluate(transcript, vad_stats)

        machine_score = heuristic.scores[MACHINE]
        human_score = heuristic.scores[HUMAN]
        source = "heuristic"
        reasons = list(heuristic.reasons)

        classifier_result = self.classifier.predict(transcript)
        if classifier_result is not None:
            machine_score = min(1.0, (0.7 * machine_score) + (0.3 * classifier_result.machine_probability))
            human_score = min(1.0, (0.7 * human_score) + (0.3 * classifier_result.human_probability))
            source = f"{source}+{classifier_result.source}"
            reasons.append(f"classifier:{classifier_result.source}")

        state = self.decision_engine.update(
            machine=machine_score,
            human=human_score,
            timestamp=elapsed,
            source=source,
            reasons=reasons,
        )

        partial_payload = {
            "type": "partial",
            "text": transcript,
            "confidence": round(state.confidence, 4),
            "time": round(elapsed, 3),
        }
        if self.config.debug:
            partial_payload.update(
                {
                    "label": state.label,
                    "machine_score": round(state.ema_scores[MACHINE], 4),
                    "human_score": round(state.ema_scores[HUMAN], 4),
                    "asr_latency_ms": round(update.latency_ms, 1),
                    "reasons": reasons,
                    "vad": asdict(vad_stats),
                }
            )
        await websocket.send_json(partial_payload)

        logger.info(
            "processed chunk",
            extra={
                "event": "partial",
                "session_id": self.session_id,
                "extra_data": {
                    "elapsed_s": round(elapsed, 3),
                    "transcript": transcript,
                    "label": state.label,
                    "confidence": round(state.confidence, 4),
                    "source": source,
                },
            },
        )

        if self.llm_fallback.should_trigger(state.confidence, transcript):
            self.llm_fallback.start(transcript)

        final = self.decision_engine.maybe_finalize(state)
        if final is not None:
            await self._send_final(websocket, final)
            return

        if elapsed >= FINAL_DECISION_TIME:
            await self._force_timeout(websocket)

    async def watchdog(self, websocket: WebSocket) -> None:
        while not self._finalized.is_set():
            await asyncio.sleep(0.05)
            llm_result = await self.llm_fallback.poll()
            if llm_result is not None and self.decision_engine.final_decision is None:
                elapsed = time.perf_counter() - self.started_at
                state = self.decision_engine.apply_fallback_result(
                    label=llm_result.label,
                    confidence=llm_result.confidence,
                    timestamp=elapsed,
                    source="llm_cached" if llm_result.cached else "llm",
                )
                final = self.decision_engine.maybe_finalize(state)
                if final is not None:
                    await self._send_final(websocket, final)
                    return

            if (time.perf_counter() - self.started_at) >= FINAL_DECISION_TIME:
                await self._force_timeout(websocket)
                return

    async def close(self) -> None:
        self._finalized.set()

    async def _force_timeout(self, websocket: WebSocket) -> None:
        final = self.decision_engine.finalize_timeout(time.perf_counter() - self.started_at)
        await self._send_final(websocket, final)

    async def _send_final(self, websocket: WebSocket, final) -> None:
        if self._finalized.is_set():
            return

        self._finalized.set()
        payload = {
            "type": "final",
            "label": final.label,
            "confidence": round(final.confidence, 4),
            "time": round(final.timestamp, 3),
        }
        if self.config.debug:
            payload["reasons"] = final.reasons
            payload["trigger"] = final.trigger

        await websocket.send_json(payload)
        logger.info(
            "final decision",
            extra={
                "event": "final",
                "session_id": self.session_id,
                "extra_data": {
                    "label": final.label,
                    "confidence": round(final.confidence, 4),
                    "elapsed_s": round(final.timestamp, 3),
                    "trigger": final.trigger,
                    "reasons": final.reasons,
                },
            },
        )


config = AMDConfig()
shared_asr = StreamingASREngine(
    model_size=os.getenv("AMD_WHISPER_MODEL", "tiny"),
    min_decode_interval_ms=int(os.getenv("AMD_ASR_INTERVAL_MS", "350")),
)
shared_classifier = LightweightAMDClassifier()

app = FastAPI(title="Real-Time AMD Service", version="1.0.0")


@app.on_event("startup")
async def startup_event() -> None:
    shared_asr.load()
    logger.info(
        "service started",
        extra={
            "event": "startup",
            "extra_data": {
                "asr_available": shared_asr.available,
                "asr_device": shared_asr.device,
                "classifier_available": shared_classifier.available,
            },
        },
    )


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "asr_available": shared_asr.available,
            "asr_device": shared_asr.device,
            "classifier_available": shared_classifier.available,
            "debug": config.debug,
        }
    )


@app.websocket(config.websocket_route)
async def amd_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    session = AMDStreamingSession(
        session_id=str(uuid.uuid4()),
        asr_template=shared_asr,
        classifier=shared_classifier,
        config=config,
    )
    watchdog = asyncio.create_task(session.watchdog(websocket))

    try:
        while not session._finalized.is_set():
            message = await websocket.receive_text()
            event, pcm16, _ = decode_ws_message(message)
            if event in {"end", "eof", "finalize"}:
                await session._force_timeout(websocket)
                break
            if pcm16 is None:
                continue
            await session.receive_audio(websocket, pcm16)
    except WebSocketDisconnect:
        logger.info("client disconnected", extra={"event": "disconnect", "session_id": session.session_id})
    except Exception as exc:
        logger.exception(
            "session error",
            extra={"event": "error", "session_id": session.session_id, "extra_data": {"error": str(exc)}},
        )
        if not session._finalized.is_set():
            await websocket.send_json(
                {
                    "type": "final",
                    "label": "NOTSURE",
                    "confidence": 0.5,
                    "time": round(time.perf_counter() - session.started_at, 3),
                    "error": "session_failure",
                }
            )
    finally:
        watchdog.cancel()
        await session.close()
        try:
            await websocket.close()
        except Exception:
            pass
