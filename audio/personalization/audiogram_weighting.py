"""Audiogram -> frequency-weight curve for personalized denoiser fine-tuning.

Approach A (loss weighting): during fine-tuning we weight the STFT log-magnitude
loss per frequency band according to the patient's audiogram, so the model
spends its capacity where the patient has USABLE residual hearing and does not
waste it reconstructing detail in bands the patient cannot perceive.

This module only builds the weights; the loss that consumes them lives in
weighted_stft_loss.py.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# The 6 audiometric bands Section 1 / the backend use (Hz).
AUDIOMETRIC_FREQUENCIES: tuple[int, ...] = (250, 500, 1000, 2000, 4000, 8000)

# Weighting-curve defaults.
NORMAL_FLOOR_DB = 20.0  # thresholds at/under this are treated as fully useful
DEFAULT_SPAN_DB = 100.0  # dB above the floor that maps down to w_min
DEFAULT_W_MIN = 0.05  # weight floor for dead bands (kept > 0, never fully ignored)


def band_weights(
    thresholds_db: Sequence[float],
    floor_db: float = NORMAL_FLOOR_DB,
    span_db: float = DEFAULT_SPAN_DB,
    w_min: float = DEFAULT_W_MIN,
) -> np.ndarray:
    """Per-band loss weight from hearing thresholds (dB HL) for one ear.

    Heuristic (a documented proxy for audibility, NOT a certified clinical index):

        w(f) = clamp(1 - (threshold_db(f) - floor_db) / span_db, w_min, 1.0)

    So a band with normal hearing (threshold <= floor_db) gets full weight 1.0,
    and a profound loss (threshold >= floor_db + span_db) gets w_min. Milder loss
    -> higher weight, i.e. more emphasis where the patient still hears usefully.

    A small positive w_min keeps dead bands from being completely ignored (which
    would let the model output arbitrary garbage there).
    """
    thresholds = np.asarray(thresholds_db, dtype=np.float64)
    weights = 1.0 - (thresholds - floor_db) / span_db
    return np.clip(weights, w_min, 1.0)


def fft_bin_weights(
    freqs_hz: Sequence[float],
    band_w: Sequence[float],
    fft_size: int,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Interpolate per-band weights onto the FFT bins of one STFT resolution.

    Interpolation is done in LOG-frequency (audiograms are ~log/octave spaced),
    with flat extrapolation below/above the measured range (np.interp clamps to
    the endpoint values). This must be recomputed per resolution: each multi-
    resolution STFT uses a different ``fft_size`` and therefore a different number
    of bins (``fft_size // 2 + 1``) and bin spacing (``sample_rate / fft_size``).

    Returns an array of length ``fft_size // 2 + 1`` aligned with the STFT output.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    weights = np.asarray(band_w, dtype=np.float64)
    order = np.argsort(freqs)
    log_freqs = np.log2(freqs[order])
    ordered_weights = weights[order]

    n_bins = fft_size // 2 + 1
    bin_freqs = np.arange(n_bins, dtype=np.float64) * (sample_rate / fft_size)
    bin_freqs = np.maximum(bin_freqs, 1.0)  # avoid log2(0) at the DC bin

    return np.interp(np.log2(bin_freqs), log_freqs, ordered_weights)
