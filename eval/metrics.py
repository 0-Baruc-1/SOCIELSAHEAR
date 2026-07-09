"""Objective speech-quality metrics for the enhancement eval harness.

Two hard metrics, both computed at 16 kHz against the clean reference signal:

  - STOI (Short-Time Objective Intelligibility), 0..1, higher = better. Pure
    Python (pystoi), always available.
  - PESQ (Perceptual Evaluation of Speech Quality), ~-0.5..4.5, higher = better.
    A C extension (`pesq`); on a host without a wheel/compiler it is simply
    marked unavailable and skipped, so the harness still runs and reports STOI.

Each metric self-reports availability, matching the harness's graceful-degradation
style (see also the pending "personalized" condition in run_eval.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Make the repo root importable so we can reuse the audio pipeline.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio.voice_enhancement import load_waveform, resample, to_mono

# Both metrics run at 16 kHz (PESQ wideband mode requires 16 kHz).
METRIC_SAMPLE_RATE = 16000

try:
    from pystoi import stoi as _stoi

    STOI_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    STOI_AVAILABLE = False

try:
    from pesq import pesq as _pesq

    PESQ_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    PESQ_AVAILABLE = False


def load_mono_16k(path: str | Path) -> np.ndarray:
    """Load any supported audio as a 1-D 16 kHz mono float array (reuses Layer 2)."""
    waveform, sample_rate = load_waveform(path)
    waveform = to_mono(waveform)
    waveform = resample(waveform, sample_rate, METRIC_SAMPLE_RATE)
    return waveform.squeeze(0).contiguous().numpy().astype(np.float64)


def _align(clean: np.ndarray, degraded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim both signals to the same length (enhancement can change length slightly)."""
    n = min(len(clean), len(degraded))
    return clean[:n], degraded[:n]


def compute_stoi(clean: np.ndarray, degraded: np.ndarray, fs: int = METRIC_SAMPLE_RATE) -> float:
    clean, degraded = _align(clean, degraded)
    return float(_stoi(clean, degraded, fs, extended=False))


def compute_pesq(clean: np.ndarray, degraded: np.ndarray, fs: int = METRIC_SAMPLE_RATE) -> float:
    clean, degraded = _align(clean, degraded)
    mode = "wb" if fs == 16000 else "nb"
    return float(_pesq(fs, clean.astype(np.float32), degraded.astype(np.float32), mode))


# Metric registry: name -> spec. Add a metric here and every condition reports it.
METRICS = {
    "STOI": {
        "available": STOI_AVAILABLE,
        "fn": compute_stoi if STOI_AVAILABLE else None,
        "range": "0..1",
        "note": "" if STOI_AVAILABLE else "pystoi not installed",
    },
    "PESQ": {
        "available": PESQ_AVAILABLE,
        "fn": compute_pesq if PESQ_AVAILABLE else None,
        "range": "-0.5..4.5",
        "note": "" if PESQ_AVAILABLE else "pesq not installed (needs a C compiler/wheel)",
    },
}


def available_metrics() -> list[str]:
    return [name for name, spec in METRICS.items() if spec["available"]]


def compute_metrics(clean: np.ndarray, degraded: np.ndarray, fs: int = METRIC_SAMPLE_RATE) -> dict:
    """Compute every available metric; failures for a single pair become NaN."""
    results: dict[str, float] = {}
    for name, spec in METRICS.items():
        if not spec["available"]:
            continue
        try:
            results[name] = spec["fn"](clean, degraded, fs)
        except Exception as exc:  # a single bad pair should not abort the run
            print(f"  ! {name} failed on one pair: {exc}", file=sys.stderr)
            results[name] = float("nan")
    return results
