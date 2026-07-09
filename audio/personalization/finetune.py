"""Fine-tune the dns48 denoiser, personalized by audiogram (Approach A).

Joins the three pieces already built:
  - pretrained.dns48()                       (warm start, like continue_pretrained)
  - AudiogramWeightedSTFTLoss                (loss weighted by the target audiogram)
  - NoisyCleanDataset                        (soundfile-based, torchaudio-safe)

The loop mirrors denoiser's ``Solver._run_one_epoch``: estimate = model(noisy),
loss = L1(clean, estimate) + weighted (spectral-convergence + log-magnitude) STFT
loss, Adam. It runs locally (RTX 5060) as a smoke test and on the AMD MI300X as
the real run.

torchaudio gotcha: this uses NoisyCleanDataset (soundfile) and the weighted STFT
loss's own stft shim — never the denoiser's Audioset / stft(), which the cu128
nightly breaks.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from denoiser import pretrained
from denoiser.utils import copy_state, deserialize_model, serialize_model

from audio.voice_enhancement import get_device
from audio.personalization.weighted_stft_loss import AudiogramWeightedSTFTLoss

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "personalized_dns48.th"


def _freeze_encoder(model: torch.nn.Module) -> None:
    """Freeze the encoder; train only the BLSTM + decoder.

    Recommended when fine-tuning on a SMALL dataset: it keeps the pre-trained
    low-level feature extractor intact (regularization, less overfitting) while
    still adapting the temporal model and reconstruction to the target audiogram.
    For a larger dataset a full fine-tune (freeze_encoder=False) usually wins.
    """
    for param in model.encoder.parameters():
        param.requires_grad_(False)


def _run_epoch(model, loader, weighted_loss, optimizer, device, train: bool) -> float:
    model.train(train)
    total = 0.0
    count = 0
    for noisy, clean in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)
        estimate = model(noisy)  # Demucs pads/normalizes internally; same length out
        loss = F.l1_loss(clean, estimate)
        sc_loss, mag_loss = weighted_loss(estimate.squeeze(1), clean.squeeze(1))
        loss = loss + sc_loss + mag_loss

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total += loss.item()
        count += 1
    return total / max(count, 1)


def finetune(
    audiogram_freqs: Sequence[float],
    audiogram_thresholds: Sequence[float],
    train_dataset: Dataset,
    valid_dataset: Dataset | None = None,
    epochs: int = 5,
    lr: float = 3e-4,
    batch_size: int = 4,
    freeze_encoder: bool = False,
    factor_sc: float = 0.1,
    factor_mag: float = 0.1,
    device: torch.device | None = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    num_workers: int = 0,
) -> dict:
    """Fine-tune dns48 for one target audiogram; save best_state as a checkpoint.

    Returns a dict with the training history. The checkpoint (default
    ``models/personalized_dns48.th`` — what eval/run_eval.py condition 3 expects)
    stores the best model plus the audiogram it was trained for.
    """
    device = device or get_device()

    model = pretrained.dns48().to(device)  # warm start from the pre-trained weights
    if freeze_encoder:
        _freeze_encoder(model)

    weighted_loss = AudiogramWeightedSTFTLoss(
        audiogram_freqs,
        audiogram_thresholds,
        sample_rate=model.sample_rate,
        factor_sc=factor_sc,
        factor_mag=factor_mag,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)

    tr_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    cv_loader = (
        DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        if valid_dataset is not None and len(valid_dataset) > 0
        else None
    )

    n_trainable = sum(p.numel() for p in trainable)
    print(
        f"Fine-tuning dns48 on {device} | trainable params {n_trainable:,} "
        f"| encoder {'frozen' if freeze_encoder else 'trainable'} | epochs {epochs}"
    )

    best_metric = float("inf")
    best_state = copy_state(model.state_dict())
    history = []

    for epoch in range(epochs):
        start = time.time()
        train_loss = _run_epoch(model, tr_loader, weighted_loss, optimizer, device, train=True)

        if cv_loader is not None:
            with torch.no_grad():
                valid_loss = _run_epoch(model, cv_loader, weighted_loss, optimizer, device, train=False)
        else:
            valid_loss = train_loss  # no validation set: track the training loss

        history.append({"epoch": epoch + 1, "train": train_loss, "valid": valid_loss})
        is_best = valid_loss < best_metric
        if is_best:
            best_metric = valid_loss
            best_state = copy_state(model.state_dict())

        print(
            f"  epoch {epoch + 1}/{epochs} | train {train_loss:.5f} | valid {valid_loss:.5f}"
            f" | {time.time() - start:.1f}s{'  <- best' if is_best else ''}"
        )

    _save_checkpoint(
        model, best_state, audiogram_freqs, audiogram_thresholds, history, checkpoint_path,
        {"lr": lr, "epochs": epochs, "freeze_encoder": freeze_encoder,
         "factor_sc": factor_sc, "factor_mag": factor_mag},
    )
    print(f"Saved best checkpoint (valid {best_metric:.5f}) -> {checkpoint_path}")
    return {"history": history, "best_valid": best_metric, "checkpoint": str(checkpoint_path)}


def _save_checkpoint(model, best_state, freqs, thresholds, history, path, config) -> None:
    package = serialize_model(model)  # {class, args, kwargs, state}
    package["state"] = best_state  # store the BEST weights, not the last
    checkpoint = {
        "model": package,  # deserialize_model(checkpoint["model"]) rebuilds the Demucs
        "best_state": best_state,
        "audiogram": {
            "frequencies_hz": list(freqs),
            "thresholds_db": list(thresholds),
        },
        "history": history,
        "config": config,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_finetuned_model(
    path: str | Path = DEFAULT_CHECKPOINT, device: torch.device | None = None
) -> tuple[torch.nn.Module, dict | None]:
    """Load a fine-tuned checkpoint into a Demucs model (drop-in for the denoiser
    used by enhance_waveform / eval condition 3). Returns (model, audiogram_meta)."""
    device = device or get_device()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = deserialize_model(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint.get("audiogram")
