"""Tests for the audiogram -> weight-curve logic.

Prints the weight curve for three audiograms (normal, high-frequency loss, flat
loss) and asserts the weights make sense. Optionally saves a plot:

    python audio/personalization/test_audiogram_weighting.py [plot.png]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audio.personalization.audiogram_weighting import (  # noqa: E402
    AUDIOMETRIC_FREQUENCIES,
    band_weights,
    fft_bin_weights,
)

CASES = {
    "normal": [10, 10, 5, 10, 15, 15],
    "high_frequency_loss": [15, 20, 30, 45, 60, 70],
    "flat_moderate": [50, 50, 55, 50, 55, 50],
}
FREQS = list(AUDIOMETRIC_FREQUENCIES)


def _bar(value: float, width: int = 24) -> str:
    return "#" * round(value * width)


def print_curves() -> dict[str, np.ndarray]:
    weights = {}
    for name, thresholds in CASES.items():
        w = band_weights(thresholds)
        weights[name] = w
        print(f"\n{name}  (thresholds dB HL: {thresholds})")
        for f, t, wi in zip(FREQS, thresholds, w):
            print(f"  {f:>5} Hz  thr={t:>3}  w={wi:0.3f}  {_bar(wi)}")
    return weights


def test_normal_is_full_weight(weights):
    assert np.allclose(weights["normal"], 1.0), "normal hearing -> all weights ~1.0"
    print("  ok  normal hearing -> full weight everywhere")


def test_high_frequency_loss_downweights_highs(weights):
    w = weights["high_frequency_loss"]
    assert w[0] > w[-1], "less weight at 8k than at 250 Hz"
    assert np.all(np.diff(w) <= 1e-9), "weights are non-increasing as loss worsens with freq"
    assert abs(w[0] - 1.0) < 1e-9 and abs(w[-1] - 0.5) < 1e-9, "endpoints match the formula"
    print("  ok  high-frequency loss -> highs down-weighted (monotonic)")


def test_flat_loss_is_roughly_uniform_and_reduced(weights):
    w = weights["flat_moderate"]
    assert np.all(w < 1.0) and np.all(w > 0.05), "flat moderate loss -> uniformly reduced weights"
    assert (w.max() - w.min()) < 0.06, "flat loss -> nearly uniform weight"
    print("  ok  flat loss -> uniform, reduced weight")


def test_fft_bin_weights_track_the_curve(weights):
    # A high-frequency loss must give higher bin weights at low freq than at high.
    w = weights["high_frequency_loss"]
    fft_size, sr = 1024, 16000
    bins = fft_bin_weights(FREQS, w, fft_size, sr)
    assert len(bins) == fft_size // 2 + 1, "one weight per FFT bin"
    low_bin = round(250 * fft_size / sr)  # ~250 Hz
    high_bin = round(6000 * fft_size / sr)  # ~6 kHz
    assert bins[low_bin] > bins[high_bin], "bin weights follow the curve (low > high)"
    # Flat extrapolation below 250 Hz: DC bin ~ the 250 Hz weight.
    assert abs(bins[0] - w[0]) < 1e-6, "flat extrapolation below the measured range"
    print(f"  ok  fft bin weights track the curve (low={bins[low_bin]:.3f} > high={bins[high_bin]:.3f})")


def maybe_plot(weights, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"(plot skipped: {exc})")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, w in weights.items():
        ax.plot(FREQS, w, marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xticks(FREQS)
    ax.set_xticklabels([str(f) for f in FREQS])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Loss weight w(f)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Audiogram-derived loss weights (Approach A)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nSaved plot: {path}")


def main() -> None:
    weights = print_curves()
    print()
    test_normal_is_full_weight(weights)
    test_high_frequency_loss_downweights_highs(weights)
    test_flat_loss_is_roughly_uniform_and_reduced(weights)
    test_fft_bin_weights_track_the_curve(weights)
    print("\nAll weighting tests passed.")
    if len(sys.argv) > 1:
        maybe_plot(weights, sys.argv[1])


if __name__ == "__main__":
    main()
