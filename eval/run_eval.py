"""Objective evaluation harness: how much does enhancement improve the audio?

Compares three conditions on a small clean+noise dataset, reporting mean STOI
and PESQ per condition (hard numbers for the pitch):

  1. noisy_baseline          - raw noisy audio, no processing.          (runs today)
  2. enhanced_generic        - generic denoiser (dns48), Layer 2.       (runs today)
  3. enhanced_personalized   - audiogram-personalized denoiser, fine-tuned
                               (locally for a smoke test, on the AMD MI300X for real).

Condition 3 runs automatically when a fine-tuned checkpoint exists at
models/personalized_dns48.th (or $SOCIELSA_PERSONALIZED_MODEL); otherwise it is
marked "pending" and skipped with a clear notice, so the harness still runs on
machines without a fine-tune.

Run:
    python -m eval.make_dataset        # build the dataset first
    python -m eval.run_eval            # then evaluate
    python -m eval.run_eval --plot     # also save a bar chart
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio.voice_enhancement as voice_enhancement
from audio.voice_enhancement import enhance_audio
from audio.personalization.finetune import load_finetuned_model
from eval.metrics import METRICS, available_metrics, compute_metrics, load_mono_16k

EVAL_DIR = Path(__file__).resolve().parent
MANIFEST = EVAL_DIR / "data" / "manifest.json"
RESULTS_DIR = EVAL_DIR / "results"


class PendingCondition(Exception):
    """Raised by a condition whose model/dependency is not available yet."""


@dataclass
class Condition:
    key: str
    label: str
    # runner(sample, workdir) -> path to the degraded audio to score.
    runner: Callable[[dict, Path], Path]


# --- Condition runners -----------------------------------------------------


def run_baseline(sample: dict, _workdir: Path) -> Path:
    """No processing: score the noisy mix directly against the clean reference."""
    return Path(sample["noisy"])


def run_generic(sample: dict, workdir: Path) -> Path:
    """Layer 2 generic enhancement (dns48)."""
    out = workdir / (Path(sample["noisy"]).stem + "_generic.wav")
    enhance_audio(sample["noisy"], out)  # reuse Layer 2, no band gains
    return out


def personalized_model_path() -> str | None:
    """Return the personalized fine-tuned checkpoint path, or None if not ready.

    The audiogram-conditioned model is trained later on the AMD MI300X. When it
    exists, point SOCIELSA_PERSONALIZED_MODEL at the checkpoint (or drop it at
    models/personalized_dns48.th) and this condition runs automatically.
    """
    env = os.environ.get("SOCIELSA_PERSONALIZED_MODEL")
    if env and Path(env).exists():
        return env
    default = EVAL_DIR.parent / "models" / "personalized_dns48.th"
    return str(default) if default.exists() else None


_PERSONALIZED_READY = False


def _ensure_personalized_model(model_path: str) -> None:
    """Load the fine-tuned checkpoint once and inject it into the enhance model
    cache, so ``enhance_audio`` uses it as a drop-in for the generic denoiser —
    exactly the mechanism the fine-tune smoke test verified.
    """
    global _PERSONALIZED_READY
    if _PERSONALIZED_READY:
        return
    device = voice_enhancement.get_device()
    model, audiogram = load_finetuned_model(model_path, device)
    voice_enhancement._MODEL_CACHE[str(device)] = model
    _PERSONALIZED_READY = True
    thresholds = audiogram.get("thresholds_db") if audiogram else None
    print(
        f"Loaded personalized checkpoint: {model_path}"
        + (f" (trained for thresholds {thresholds} dB HL)" if thresholds else "")
    )


def run_personalized(sample: dict, workdir: Path) -> Path:
    """Audiogram-personalized enhancement using the fine-tuned checkpoint.

    Active when models/personalized_dns48.th (or $SOCIELSA_PERSONALIZED_MODEL)
    exists; otherwise the condition stays PENDING and is skipped with a notice.
    """
    model_path = personalized_model_path()
    if model_path is None:
        raise PendingCondition("personalized model not available yet (MI300X fine-tune pending)")
    _ensure_personalized_model(model_path)
    out = workdir / (Path(sample["noisy"]).stem + "_personalized.wav")
    enhance_audio(sample["noisy"], out)  # uses the injected personalized model
    return out


CONDITIONS = [
    Condition("noisy_baseline", "Noisy baseline (raw)", run_baseline),
    Condition("enhanced_generic", "Generic enhancement (dns48)", run_generic),
    Condition("enhanced_personalized", "Personalized (MI300X fine-tune)", run_personalized),
]


# --- Aggregation & reporting ----------------------------------------------


def _mean(values: list[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else float("nan")


def evaluate(samples: list[dict], limit: int | None) -> dict:
    if limit:
        samples = samples[:limit]
    metric_names = available_metrics()
    workdir = Path(tempfile.mkdtemp(prefix="socielsa_eval_"))

    results: dict[str, dict] = {}
    for condition in CONDITIONS:
        per_metric: dict[str, list[float]] = {m: [] for m in metric_names}
        status = "ok"
        for sample in samples:
            clean = load_mono_16k(sample["clean"])
            try:
                degraded_path = condition.runner(sample, workdir)
            except PendingCondition as exc:
                status = f"pending - {exc}"
                break
            degraded = load_mono_16k(degraded_path)
            scores = compute_metrics(clean, degraded)
            for name in metric_names:
                per_metric[name].append(scores.get(name, float("nan")))
        results[condition.key] = {
            "label": condition.label,
            "status": status,
            "means": {m: _mean(v) for m, v in per_metric.items()} if status == "ok" else {},
        }
    return {"metrics": metric_names, "conditions": results, "num_samples": len(samples)}


def print_table(report: dict) -> None:
    metric_names = report["metrics"]
    unavailable = [n for n, s in METRICS.items() if not s["available"]]

    header = f"{'Condition':<38}" + "".join(f"{m:>10}" for m in metric_names)
    print("\n" + header)
    print("-" * len(header))
    for cond in CONDITIONS:
        entry = report["conditions"][cond.key]
        if entry["status"] != "ok":
            print(f"{entry['label']:<38}{'  ' + entry['status']}")
            continue
        row = f"{entry['label']:<38}"
        for m in metric_names:
            row += f"{entry['means'][m]:>10.3f}"
        print(row)
    print("-" * len(header))

    if unavailable:
        print(f"(metrics not available on this host: {', '.join(unavailable)} - "
              f"{METRICS[unavailable[0]]['note']})")

    _print_pitch(report)


def _print_pitch(report: dict) -> None:
    base = report["conditions"]["noisy_baseline"]
    gen = report["conditions"]["enhanced_generic"]
    if base["status"] != "ok" or gen["status"] != "ok":
        return
    print("\nPitch summary:")
    for m in report["metrics"]:
        b, g = base["means"][m], gen["means"][m]
        if math.isnan(b) or math.isnan(g):
            continue
        print(f"  Generic enhancement improves {m}: {b:.3f} -> {g:.3f} ({g - b:+.3f})")


def save_results(report: dict, plot: bool) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # CSV
    lines = ["condition,status," + ",".join(report["metrics"])]
    for cond in CONDITIONS:
        e = report["conditions"][cond.key]
        vals = [f"{e['means'].get(m, ''):.4f}" if e["status"] == "ok" else "" for m in report["metrics"]]
        lines.append(f"{cond.key},{e['status']}," + ",".join(vals))
    (RESULTS_DIR / "metrics.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved: {RESULTS_DIR / 'metrics.json'} and metrics.csv")

    if plot:
        _save_plot(report)


def _save_plot(report: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"(plot skipped: matplotlib unavailable — {exc})")
        return

    ok = [c for c in CONDITIONS if report["conditions"][c.key]["status"] == "ok"]
    metric_names = report["metrics"]
    fig, axes = plt.subplots(1, len(metric_names), figsize=(5 * len(metric_names), 4), squeeze=False)
    for ax, metric in zip(axes[0], metric_names):
        labels = [c.label for c in ok]
        values = [report["conditions"][c.key]["means"][metric] for c in ok]
        ax.bar(labels, values, color=["#5f7883", "#3fd0c9", "#ff7a66"][: len(ok)])
        ax.set_title(f"Mean {metric} ({METRICS[metric]['range']})")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out = RESULTS_DIR / "metrics.png"
    fig.savefig(out, dpi=130)
    print(f"Saved plot: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
    parser.add_argument("--plot", action="store_true", help="Also save a bar chart.")
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise SystemExit(f"No dataset manifest at {MANIFEST}. Run: python -m eval.make_dataset")
    samples = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not samples:
        raise SystemExit("Manifest is empty. Provide clean speech and re-run make_dataset.")

    print(f"Evaluating {len(samples)} samples | metrics available: {available_metrics()}")
    report = evaluate(samples, args.limit)
    print_table(report)
    save_results(report, args.plot)


if __name__ == "__main__":
    main()
