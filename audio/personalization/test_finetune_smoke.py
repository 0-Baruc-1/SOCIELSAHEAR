"""Local smoke test for the audiogram-personalized fine-tune (RTX 5060).

NOT the real training run (that happens on the MI300X with more data). This only
confirms correctness end-to-end:
  1. the loop runs without errors and the loss goes DOWN over a couple of epochs,
  2. it saves a checkpoint at models/personalized_dns48.th, and
  3. the checkpoint LOADS and plugs into enhance_waveform (closing the loop with
     eval/run_eval.py condition 3, which expects exactly that path).

Reuses the small /eval dataset (9 clean/noisy pairs) and a high-frequency-loss
audiogram. Run:

    python audio/personalization/test_finetune_smoke.py
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import audio.voice_enhancement as voice_enhancement  # noqa: E402
from audio.personalization.audiogram_weighting import AUDIOMETRIC_FREQUENCIES  # noqa: E402
from audio.personalization.dataset import NoisyCleanDataset  # noqa: E402
from audio.personalization.finetune import DEFAULT_CHECKPOINT, finetune, load_finetuned_model  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "eval" / "data" / "manifest.json"

# High-frequency loss (right ear) — the personalization target for this smoke run.
TARGET_THRESHOLDS = [15, 20, 30, 45, 60, 70]


def main():
    if not MANIFEST.exists():
        raise SystemExit(f"No eval dataset at {MANIFEST}. Run: python -m eval.make_dataset")

    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pairs = [(e["clean"], e["noisy"]) for e in entries]
    split = max(1, int(len(pairs) * 0.75))
    train_pairs, valid_pairs = pairs[:split], pairs[split:]

    train_ds = NoisyCleanDataset(train_pairs, length=64000, stride=64000)
    valid_ds = NoisyCleanDataset(valid_pairs, length=64000, stride=64000)
    print(f"dataset: {len(train_pairs)} train pairs ({len(train_ds)} segs), "
          f"{len(valid_pairs)} valid pairs ({len(valid_ds)} segs)")

    # --- 1) run 2 epochs; expect the loss to decrease ---
    result = finetune(
        audiogram_freqs=list(AUDIOMETRIC_FREQUENCIES),
        audiogram_thresholds=TARGET_THRESHOLDS,
        train_dataset=train_ds,
        valid_dataset=valid_ds,
        epochs=2,
        lr=3e-4,
        batch_size=4,
        freeze_encoder=True,  # small dataset -> regularize by freezing the encoder
    )
    history = result["history"]
    assert history[-1]["train"] < history[0]["train"], (
        f"train loss did not decrease: {history[0]['train']:.5f} -> {history[-1]['train']:.5f}"
    )
    print(f"  ok  training loss decreased: {history[0]['train']:.5f} -> {history[-1]['train']:.5f}")

    # --- 2) checkpoint saved at the path condition 3 expects ---
    assert Path(DEFAULT_CHECKPOINT).exists(), f"checkpoint not written to {DEFAULT_CHECKPOINT}"
    print(f"  ok  checkpoint saved at {DEFAULT_CHECKPOINT}")

    # --- 3) it loads and plugs into enhance_waveform ---
    device = voice_enhancement.get_device()
    model, audiogram_meta = load_finetuned_model(DEFAULT_CHECKPOINT, device)
    assert audiogram_meta["thresholds_db"] == TARGET_THRESHOLDS, "audiogram metadata round-trips"
    assert model.sample_rate == 16000, "loaded model exposes the enhance interface"

    # Inject the personalized model into the enhance model cache and run enhancement,
    # proving it is a drop-in for the generic denoiser in enhance_waveform.
    voice_enhancement._MODEL_CACHE[str(device)] = model
    enhanced, sr = voice_enhancement.enhance_waveform(torch.randn(1, 16000) * 0.1, 16000, device=device)
    assert enhanced.shape[-1] == 16000 and torch.isfinite(enhanced).all(), "enhance_waveform runs with the model"
    print(f"  ok  checkpoint loads and plugs into enhance_waveform (out {tuple(enhanced.shape)}, sr {sr})")

    print("\nSmoke test passed: loop runs, loss drops, checkpoint saves and re-loads into enhance.")


if __name__ == "__main__":
    main()
