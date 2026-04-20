"""
main.py — AMD Pipeline Orchestrator + Streaming Test Harness

Usage:
    python main.py [--wav FILE] [--scenario machine|human|ambiguous] [--no-gpu]

Without --wav, a synthetic test signal is generated in memory.
"""

import sys
import os
import time
import logging
import argparse
import threading
import tempfile
from typing import Optional

# ── Ensure local imports resolve ──────────────────────────────────── #
sys.path.insert(0, os.path.dirname(__file__))

from audio_stream   import AudioStreamer, AudioBuffer, AudioChunk, generate_test_wav
from asr_engine     import ASREngine, ASRResult, StubASREngine
from heuristics     import HeuristicEngine, HeuristicResult
from decision_engine import DecisionEngine, Decision
from llm_async      import LLMAsync, StubLLMAsync


# ------------------------------------------------------------------ #
# Logging — human-readable, ms precision
# ------------------------------------------------------------------ #

class _MSFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        t = record.created
        ms = int((t - int(t)) * 1000)
        return time.strftime("%H:%M:%S", time.localtime(t)) + f".{ms:03d}"


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt   = _MSFormatter("[%(asctime)s] %(levelname)-5s %(name)-16s %(message)s")
    h     = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    logging.root.setLevel(level)
    logging.root.addHandler(h)


# ------------------------------------------------------------------ #
# Canned ASR scripts for synthetic test scenarios
# ------------------------------------------------------------------ #

SCRIPTS = {
    "machine": [
        (0.20, "please"),
        (0.45, "please lea"),
        (0.65, "please leave your"),
        (0.85, "please leave your message after the tone"),
    ],
    "human": [
        (0.30, "hel"),
        (0.55, "hello"),
        (0.80, "hello yes"),
    ],
    "ambiguous": [
        (0.40, "um"),
        (0.70, "um okay"),
        (1.10, "okay speaking"),
        (1.50, "okay speaking yes"),
    ],
}

# ------------------------------------------------------------------ #

class AMDPipeline:
    """
    Wires all components together.
    Designed to be reusable: call run() once per call.
    """

    def __init__(
        self,
        wav_path:   Optional[str] = None,
        scenario:   str           = "machine",
        use_real_asr: bool        = False,
        verbose:    bool          = False,
    ):
        self.wav_path     = wav_path
        self.scenario     = scenario
        self.use_real_asr = use_real_asr
        self.verbose      = verbose
        self._log         = logging.getLogger("AMDPipeline")

        # shared state
        self._buffer      = AudioBuffer()
        self._heuristics  = HeuristicEngine()
        self._t_start:    Optional[float] = None

        # decision engine (drives callbacks)
        self._decision_engine = DecisionEngine(on_decision=self._on_decision)

        # LLM fallback
        self._llm = StubLLMAsync(
            canned_label="NOTSURE",
            canned_conf=0.60,
            delay_s=0.8,
            on_result=self._on_llm_result,
        )

        # tracking
        self._chunk_count     = 0
        self._asr_calls       = 0
        self._final_decision: Optional[Decision] = None

    # ------------------------------------------------------------------ #
    # Pre-load models (call once at process startup)
    # ------------------------------------------------------------------ #
    def preload(self) -> None:
        if self.use_real_asr:
            self._log.info("Pre-loading Whisper model…")
            self._asr = ASREngine(
                model_size="tiny",
                on_transcript=self._on_transcript,
                interval_ms=250,
            )
            self._asr.load_model()
        else:
            script = SCRIPTS.get(self.scenario, SCRIPTS["machine"])
            self._asr = StubASREngine(
                script=script,
                on_transcript=self._on_transcript,
            )
            self._asr.load_model()

    # ------------------------------------------------------------------ #
    # Main run loop
    # ------------------------------------------------------------------ #
    def run(self) -> Decision:
        self._log.info("=" * 60)
        self._log.info(f"AMD Pipeline starting — scenario='{self.scenario}'")
        self._log.info("=" * 60)

        self._t_start = time.perf_counter()

        # Attach ASR to buffer
        self._asr.attach(self._buffer, self._t_start)

        # Start decision engine watchdog
        self._decision_engine.start()

        # Start ASR polling thread
        self._asr.start()

        # Start audio streamer
        if self.wav_path:
            self._streamer = AudioStreamer(
                wav_path=self.wav_path,
                buffer=self._buffer,
                on_chunk=self._on_chunk,
                realtime=True,
            )
            self._streamer.start()
        else:
            # No WAV — just let StubASR drive everything
            # We still need to feed some fake RMS data to SAD
            self._streamer = None
            threading.Thread(
                target=self._fake_audio_feeder, daemon=True
            ).start()

        # Wait for decision (max 2.5 s safety margin)
        decision = self._decision_engine.wait(timeout=2.5)
        if decision is None:
            self._log.error("Pipeline produced no decision — BUG")
            from heuristics import NOTSURE
            decision = Decision(NOTSURE, 0.0, "pipeline_bug", 2.5, "timeout")

        self._print_decision(decision)
        self._print_summary(decision)

        if self._streamer:
            self._streamer.stop()
        self._asr.stop()

        return decision

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    def _on_chunk(self, chunk: AudioChunk) -> None:
        self._chunk_count += 1
        self._heuristics.push_audio(chunk.rms)

        if self.verbose:
            elapsed = chunk.timestamp
            self._log.debug(
                f"[{elapsed:.3f}s] chunk={chunk.index:04d} "
                f"rms={chunk.rms:.4f} buf={self._buffer.total_seconds():.2f}s"
            )

    # ------------------------------------------------------------------ #
    def _on_transcript(self, result: ASRResult) -> None:
        self._asr_calls += 1
        elapsed = result.timestamp

        hr = self._heuristics.evaluate(result.text, elapsed)

        self._log.info(
            f"[{elapsed:.2f}s] asr='{result.text}' "
            f"→ {hr.label} ({hr.confidence:.2f}) [{hr.reason}]"
        )

        # Trigger LLM if in ambiguous range (non-blocking)
        self._llm.maybe_trigger(result.text, hr.confidence)

        # Feed decision engine
        self._decision_engine.update(hr)

    # ------------------------------------------------------------------ #
    def _on_decision(self, decision: Decision) -> None:
        self._final_decision = decision
        # stop ASR as soon as we have a decision
        try:
            self._asr.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    def _on_llm_result(self, label: str, conf: float) -> None:
        elapsed = time.perf_counter() - self._t_start
        accepted = self._decision_engine.submit_llm_result(label, conf)
        status   = "accepted" if accepted else "IGNORED (too late)"
        self._log.info(f"[{elapsed:.2f}s] LLM: {label} ({conf:.2f}) — {status}")

    # ------------------------------------------------------------------ #
    def _fake_audio_feeder(self) -> None:
        """Pushes synthetic RMS values when no WAV is available."""
        import numpy as np
        chunk_s = 0.020
        t       = 0.0
        i       = 0
        while not self._decision_engine.is_decided:
            # simulate varying energy
            rms = 0.05 + 0.03 * abs(np.sin(2 * np.pi * 3.5 * t))
            from audio_stream import AudioChunk, SAMPLES_PER_CHUNK
            fake = AudioChunk(i, t, np.zeros(SAMPLES_PER_CHUNK, np.float32), rms)
            self._buffer.push(fake)
            self._heuristics.push_audio(rms)
            t += chunk_s
            i += 1
            time.sleep(chunk_s)

    # ------------------------------------------------------------------ #
    def _print_decision(self, d: Decision) -> None:
        bar = "=" * 60
        self._log.info(bar)
        self._log.info(f"  ✅  FINAL DECISION: {d.label}")
        self._log.info(f"      confidence : {d.confidence:.2f}")
        self._log.info(f"      elapsed    : {d.elapsed_s:.3f}s")
        self._log.info(f"      trigger    : {d.trigger}")
        self._log.info(f"      reason     : {d.reason}")
        self._log.info(bar)

    def _print_summary(self, d: Decision) -> None:
        wall = time.perf_counter() - self._t_start
        self._log.info(
            f"Summary: chunks_received={self._chunk_count} "
            f"asr_calls={self._asr_calls} "
            f"wall_time={wall:.3f}s "
            f"decision_at={d.elapsed_s:.3f}s"
        )
        if d.elapsed_s <= 1.5:
            self._log.info("🚀  Early detection achieved (<= 1.5 s)")
        elif d.elapsed_s <= 2.0:
            self._log.info("✅  Within hard limit (<= 2.0 s)")
        else:
            self._log.warning("⚠️  EXCEEDED 2.0 s hard limit — investigate!")


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser(description="AMD Pipeline — Answering Machine Detector")
    p.add_argument("--wav",      type=str,   default=None,
                   help="Path to input WAV file (default: synthetic)")
    p.add_argument("--scenario", type=str,   default="machine",
                   choices=["machine", "human", "ambiguous"],
                   help="Synthetic scenario when --wav is not given")
    p.add_argument("--real-asr", action="store_true",
                   help="Use real faster-whisper (requires GPU + model)")
    p.add_argument("--verbose",  action="store_true",
                   help="Debug-level logging")
    p.add_argument("--all",      action="store_true",
                   help="Run all three scenarios sequentially")
    return p.parse_args()


def run_scenario(scenario: str, wav_path: Optional[str], real_asr: bool, verbose: bool) -> None:
    setup_logging(verbose)
    logging.getLogger().handlers = []      # reset handlers for clean re-run
    setup_logging(verbose)

    pipeline = AMDPipeline(
        wav_path=wav_path,
        scenario=scenario,
        use_real_asr=real_asr,
        verbose=verbose,
    )
    pipeline.preload()
    pipeline.run()


def main():
    args = parse_args()
    setup_logging(args.verbose)

    if args.all:
        for scenario in ["machine", "human", "ambiguous"]:
            print(f"\n{'#'*60}")
            print(f"# SCENARIO: {scenario.upper()}")
            print(f"{'#'*60}\n")
            time.sleep(0.1)
            run_scenario(scenario, args.wav, args.real_asr, args.verbose)
            time.sleep(0.3)   # brief pause between scenarios
    else:
        # generate synthetic WAV if no file given and real ASR requested
        wav = args.wav
        if wav is None and args.real_asr:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav = f.name
            generate_test_wav(
                wav,
                text_type="machine" if args.scenario == "machine" else "human",
                duration=3.0,
            )
            logging.getLogger().info(f"Generated synthetic WAV: {wav}")

        pipeline = AMDPipeline(
            wav_path=wav,
            scenario=args.scenario,
            use_real_asr=args.real_asr,
            verbose=args.verbose,
        )
        pipeline.preload()
        pipeline.run()


if __name__ == "__main__":
    main()
