"""Audiogram-weighted multi-resolution STFT loss for personalized fine-tuning.

This reuses the denoiser's own loss components (``SpectralConvergengeLoss`` and,
for reference/regression, ``LogSTFTMagnitudeLoss``) and mirrors the structure of
``denoiser.stft_loss.MultiResolutionSTFTLoss`` exactly, so it is a drop-in
replacement in the denoiser training loop:

    sc_loss, mag_loss = loss(estimate.squeeze(1), clean.squeeze(1))

The ONLY change is that the log-magnitude term is a *weighted* average over
frequency bins (weights derived from the audiogram) instead of a flat average.
With a uniform weight vector it reduces EXACTLY to the original loss (regression
test in test_weighted_stft_loss.py).

Note on ``_stft_magnitude``: ``denoiser.stft_loss.stft`` calls the deprecated
real-output form of ``torch.stft`` (no ``return_complex``), which raises on
modern PyTorch (e.g. the cu128 nightly used locally). ``_stft_magnitude`` is a
minimal shim that is numerically identical to the denoiser version but uses
``return_complex=True``; everything else is reused unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn

# Reused from the denoiser package (these operate on magnitudes, not on stft()).
from denoiser.stft_loss import LogSTFTMagnitudeLoss, SpectralConvergengeLoss  # noqa: F401

from .audiogram_weighting import band_weights, fft_bin_weights


def _stft_magnitude(
    x: torch.Tensor, fft_size: int, hop_size: int, win_length: int, window: torch.Tensor
) -> torch.Tensor:
    """Magnitude spectrogram (B, #frames, #freq_bins).

    Numerically identical to ``denoiser.stft_loss.stft`` (same clamp + transpose),
    but calls ``torch.stft`` with ``return_complex=True`` so it works on modern
    PyTorch, which no longer allows the real-output form.
    """
    spec = torch.stft(x, fft_size, hop_size, win_length, window, return_complex=True)
    mag = torch.sqrt(torch.clamp(spec.real**2 + spec.imag**2, min=1e-7))
    return mag.transpose(2, 1)


class WeightedLogSTFTMagnitudeLoss(nn.Module):
    """Frequency-weighted counterpart of ``denoiser.LogSTFTMagnitudeLoss``.

    The original computes ``mean(|log y - log x|)`` over all frequency bins
    equally. This computes a *weighted* mean over the frequency axis using the
    per-bin ``weights``:

        sum_f( w_f * |log y - log x| ) / sum_f( w_f )     (then mean over B, frames)

    With ``weights == 1`` this equals the original mean exactly.
    """

    def __init__(self, bin_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("weights", bin_weights.float())

    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(torch.log(y_mag) - torch.log(x_mag))  # (B, frames, freq_bins)
        weights = self.weights.view(1, 1, -1)
        return (diff * weights).sum(dim=-1).div(self.weights.sum()).mean()


class WeightedSTFTLoss(nn.Module):
    """Single-resolution STFT loss: unweighted spectral convergence + weighted
    log-magnitude. Mirrors ``denoiser.stft_loss.STFTLoss``."""

    def __init__(
        self,
        fft_size: int,
        shift_size: int,
        win_length: int,
        window: str,
        bin_weights: torch.Tensor,
    ):
        super().__init__()
        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.register_buffer("window", getattr(torch, window)(win_length))
        self.spectral_convergence = SpectralConvergengeLoss()  # reused, unweighted
        self.log_magnitude = WeightedLogSTFTMagnitudeLoss(bin_weights)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_mag = _stft_magnitude(x, self.fft_size, self.shift_size, self.win_length, self.window)
        y_mag = _stft_magnitude(y, self.fft_size, self.shift_size, self.win_length, self.window)
        return self.spectral_convergence(x_mag, y_mag), self.log_magnitude(x_mag, y_mag)


class AudiogramWeightedSTFTLoss(nn.Module):
    """Drop-in replacement for ``denoiser.stft_loss.MultiResolutionSTFTLoss`` that
    weights the log-magnitude term by the patient's audiogram.

    Same constructor factors and same forward signature/return, so it slots into
    the denoiser solver's loss computation unchanged.
    """

    def __init__(
        self,
        freqs_hz: Sequence[float],
        thresholds_db: Sequence[float],
        sample_rate: int = 16000,
        fft_sizes: Sequence[int] = (1024, 2048, 512),
        hop_sizes: Sequence[int] = (120, 240, 50),
        win_lengths: Sequence[int] = (600, 1200, 240),
        window: str = "hann_window",
        factor_sc: float = 0.1,
        factor_mag: float = 0.1,
        **weight_kwargs,
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        band_w = band_weights(thresholds_db, **weight_kwargs)
        self.stft_losses = nn.ModuleList()
        for fft_size, shift_size, win_length in zip(fft_sizes, hop_sizes, win_lengths):
            bins = fft_bin_weights(freqs_hz, band_w, fft_size, sample_rate)
            self.stft_losses.append(
                WeightedSTFTLoss(
                    fft_size,
                    shift_size,
                    win_length,
                    window,
                    torch.from_numpy(np.ascontiguousarray(bins)),
                )
            )
        self.factor_sc = factor_sc
        self.factor_mag = factor_mag

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc_loss = 0.0
        mag_loss = 0.0
        for stft_loss in self.stft_losses:
            sc_l, mag_l = stft_loss(x, y)
            sc_loss += sc_l
            mag_loss += mag_l
        sc_loss /= len(self.stft_losses)
        mag_loss /= len(self.stft_losses)
        return self.factor_sc * sc_loss, self.factor_mag * mag_loss
