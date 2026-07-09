"""Test for NoisyCleanDataset: shapes, alignment, padding, resampling, manifest.

Creates a few synthetic pairs (incl. a short clip and an 8 kHz clip to exercise
padding and resampling), builds a DataLoader, and checks the tensors. Runs fully
on soundfile — no torchaudio I/O involved.

    python audio/personalization/test_dataset.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audio.personalization.dataset import NoisyCleanDataset  # noqa: E402
from audio.voice_enhancement import load_waveform, resample, to_mono  # noqa: E402

SR = 16000
LENGTH = 64000  # 4 s @ 16 kHz


def _write_pair(folder: Path, name: str, num_samples: int, sr: int, seed: int):
    """Write a clean sine + noisy (clean+noise) pair as 32-bit float WAV."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / sr
    clean = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    noise = (0.1 * rng.standard_normal(num_samples)).astype(np.float32)
    noisy = (clean + noise).astype(np.float32)
    clean_path = folder / f"{name}_clean.wav"
    noisy_path = folder / f"{name}_noisy.wav"
    sf.write(clean_path, clean, sr, subtype="FLOAT")
    sf.write(noisy_path, noisy, sr, subtype="FLOAT")
    return str(clean_path), str(noisy_path), clean, noise, noisy


def _read_mono(path: str) -> torch.Tensor:
    data, _ = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.mean(axis=1))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="socielsa_ds_"))

    # A: 16 kHz, 100000 samples -> 2 segments (one full + one padded tail)
    a_clean, a_noisy, _, a_noise, _ = _write_pair(tmp, "A", 100000, SR, seed=1)
    # B: 16 kHz, 40000 samples (< LENGTH) -> 1 padded segment
    b_clean, b_noisy, _, _, _ = _write_pair(tmp, "B", 40000, SR, seed=2)
    # C: 8 kHz, 80000 samples -> resampled to 160000 @16k -> 3 segments
    c_clean, c_noisy, _, _, _ = _write_pair(tmp, "C", 80000, 8000, seed=3)

    pairs = [(a_clean, a_noisy), (b_clean, b_noisy), (c_clean, c_noisy)]
    ds = NoisyCleanDataset(pairs, length=LENGTH, stride=LENGTH)

    print("num_examples per pair:", ds.num_examples, "| total:", len(ds))
    assert ds.num_examples == [2, 1, 3], "segment counts (A=2, B=1 padded, C=3 resampled)"
    assert len(ds) == 6

    # --- shapes via DataLoader ---
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batches = 0
    for noisy, clean in loader:
        assert noisy.shape == (min(2, len(ds) - batches * 2), 1, LENGTH), f"noisy batch shape {noisy.shape}"
        assert clean.shape == noisy.shape, "clean/noisy same batch shape"
        assert noisy.dtype == torch.float32
        batches += 1
        if batches == 2:
            break
    print(f"  ok  DataLoader yields (batch, 1, {LENGTH}) float32 tensors")

    # --- alignment on pair A, segment 0 (offset 0) ---
    noisy0, clean0 = ds[0]
    a_clean_full = _read_mono(a_clean)
    a_noisy_full = _read_mono(a_noisy)
    assert torch.allclose(clean0[0], a_clean_full[:LENGTH], atol=1e-5), "clean seg == file window"
    assert torch.allclose(noisy0[0], a_noisy_full[:LENGTH], atol=1e-5), "noisy seg == file window"
    # clean & noisy aligned: (noisy - clean) equals the injected noise for that window
    assert torch.allclose(noisy0[0] - clean0[0], torch.from_numpy(a_noise[:LENGTH]), atol=1e-5), (
        "noisy - clean == noise (aligned offsets)"
    )
    print("  ok  clean/noisy aligned to the same window (noisy - clean == noise)")

    # --- padded tail on pair A, segment 1 (offset 64000, only 36000 real samples) ---
    _, clean1 = ds[1]
    real = 100000 - LENGTH  # 36000
    assert torch.allclose(clean1[0, :real], a_clean_full[LENGTH:100000], atol=1e-5), "tail data preserved"
    assert torch.count_nonzero(clean1[0, real:]) == 0, "tail padded with zeros"
    print(f"  ok  tail segment zero-padded ({real} real + {LENGTH - real} zeros)")

    # --- short clip on pair B (offset 0, 40000 real + padding) ---
    _, clean_b = ds[2]
    assert torch.count_nonzero(clean_b[0, 40000:]) == 0, "short clip padded to length"
    print("  ok  short clip padded to full length")

    # --- resample path on pair C (8 kHz -> 16 kHz), segment 0 ---
    _, clean_c = ds[3]
    wav, sr = load_waveform(c_clean)
    expected_c = resample(to_mono(wav), sr, SR)[0, :LENGTH]
    assert clean_c.shape == (1, LENGTH)
    assert torch.allclose(clean_c[0], expected_c, atol=1e-4), "resampled segment matches reference"
    print("  ok  8 kHz pair resampled to 16 kHz correctly")

    # --- from_manifest (the eval/make_dataset.py format) ---
    manifest = tmp / "manifest.json"
    manifest.write_text(
        json.dumps([{"clean": a_clean, "noisy": a_noisy, "snr_db": 5}]), encoding="utf-8"
    )
    ds_m = NoisyCleanDataset.from_manifest(manifest, length=LENGTH, stride=LENGTH)
    assert len(ds_m) == 2, "manifest loader reads the pair"
    print("  ok  from_manifest reads eval/make_dataset.py output")

    print("\nAll dataset tests passed.")


if __name__ == "__main__":
    main()
