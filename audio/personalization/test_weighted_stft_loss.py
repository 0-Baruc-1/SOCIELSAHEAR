"""Tests for the audiogram-weighted STFT loss.

The CRITICAL test is the regression one: with a uniform weight vector the
weighted loss must equal the denoiser's original loss numerically. That proves
the weighting is implemented correctly (it only redistributes emphasis, it does
not change the underlying metric).

    python audio/personalization/test_weighted_stft_loss.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Denoiser's own components, reused as the ground-truth reference.
from denoiser.stft_loss import LogSTFTMagnitudeLoss, SpectralConvergengeLoss  # noqa: E402

from audio.personalization.audiogram_weighting import AUDIOMETRIC_FREQUENCIES  # noqa: E402
from audio.personalization.weighted_stft_loss import (  # noqa: E402
    AudiogramWeightedSTFTLoss,
    WeightedLogSTFTMagnitudeLoss,
    _stft_magnitude,
)

FREQS = list(AUDIOMETRIC_FREQUENCIES)
FFT_SIZES = (1024, 2048, 512)
HOP_SIZES = (120, 240, 50)
WIN_LENGTHS = (600, 1200, 240)
FACTOR_SC = 0.1
FACTOR_MAG = 0.1


def _signals(seed=0):
    torch.manual_seed(seed)
    return torch.randn(2, 16000), torch.randn(2, 16000)


def _reference_multires(x, y):
    """Faithful reference using the denoiser's own SC + log-magnitude losses."""
    sc_total, mag_total = 0.0, 0.0
    sc_fn, mag_fn = SpectralConvergengeLoss(), LogSTFTMagnitudeLoss()
    for fft_size, hop, win in zip(FFT_SIZES, HOP_SIZES, WIN_LENGTHS):
        window = torch.hann_window(win)
        x_mag = _stft_magnitude(x, fft_size, hop, win, window)
        y_mag = _stft_magnitude(y, fft_size, hop, win, window)
        sc_total += sc_fn(x_mag, y_mag)
        mag_total += mag_fn(x_mag, y_mag)
    n = len(FFT_SIZES)
    return FACTOR_SC * sc_total / n, FACTOR_MAG * mag_total / n


def test_uniform_weight_matches_denoiser_magnitude_loss():
    """CRITICAL: single-resolution weighted log-mag with w==1 == denoiser's."""
    x, y = _signals()
    window = torch.hann_window(600)
    x_mag = _stft_magnitude(x, 1024, 120, 600, window)
    y_mag = _stft_magnitude(y, 1024, 120, 600, window)

    reference = LogSTFTMagnitudeLoss()(x_mag, y_mag)
    weighted = WeightedLogSTFTMagnitudeLoss(torch.ones(x_mag.shape[-1]))(x_mag, y_mag)

    assert torch.allclose(weighted, reference, rtol=1e-4, atol=1e-6), (
        f"uniform-weight loss {weighted.item()} != denoiser loss {reference.item()}"
    )
    print(f"  ok  CRITICAL: uniform weight == denoiser LogSTFTMagnitudeLoss ({reference.item():.6f})")


def test_uniform_multires_matches_denoiser():
    """Full multi-resolution loss with uniform weights == denoiser reference."""
    x, y = _signals(seed=1)
    # thresholds == floor -> all band weights 1.0 -> all bin weights 1.0
    loss = AudiogramWeightedSTFTLoss(FREQS, [20, 20, 20, 20, 20, 20], factor_sc=FACTOR_SC, factor_mag=FACTOR_MAG)
    sc, mag = loss(x, y)
    sc_ref, mag_ref = _reference_multires(x, y)
    assert torch.allclose(sc, sc_ref, rtol=1e-4, atol=1e-6), "spectral-convergence term matches"
    assert torch.allclose(mag, mag_ref, rtol=1e-4, atol=1e-6), "magnitude term matches under uniform weights"
    print(f"  ok  multi-resolution uniform == denoiser (sc={sc.item():.6f}, mag={mag.item():.6f})")


def test_forward_backward_finite_gradients():
    x, y = _signals(seed=2)
    x = x.clone().requires_grad_(True)
    loss = AudiogramWeightedSTFTLoss(FREQS, [15, 20, 30, 45, 60, 70])
    sc, mag = loss(x, y)
    (sc + mag).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all(), "gradients must be finite"
    print(f"  ok  forward/backward OK, finite gradients (grad norm {x.grad.norm().item():.4f})")


def test_weighting_actually_changes_the_loss():
    x, y = _signals(seed=3)
    uniform = AudiogramWeightedSTFTLoss(FREQS, [20, 20, 20, 20, 20, 20])(x, y)[1]
    weighted = AudiogramWeightedSTFTLoss(FREQS, [15, 20, 30, 45, 60, 70])(x, y)[1]
    assert not torch.allclose(uniform, weighted), "a non-uniform audiogram must change the magnitude term"
    print(f"  ok  audiogram weighting changes the loss (uniform {uniform.item():.6f} vs weighted {weighted.item():.6f})")


def main():
    with torch.no_grad():
        test_uniform_weight_matches_denoiser_magnitude_loss()
        test_uniform_multires_matches_denoiser()
    test_forward_backward_finite_gradients()
    with torch.no_grad():
        test_weighting_actually_changes_the_loss()
    print("\nAll weighted-STFT-loss tests passed.")


if __name__ == "__main__":
    main()
