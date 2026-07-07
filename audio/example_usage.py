"""Minimal usage example for the audiogram compensation module.

Run from the repo root:

    python -m audio.example_usage
"""

from pathlib import Path

from audio.audiogram_compensation import Ear, derive_hearing_profile, load_audiogram

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    audiogram = load_audiogram(DATA_DIR / "audiogram_high_frequency_loss.json")
    print(f"Patient: {audiogram.patient_id}")
    print(f"Description: {audiogram.description}\n")

    profile = derive_hearing_profile(audiogram, Ear.RIGHT)
    print(f"Right-ear hearing profile:")
    print(f"{'Freq (Hz)':>10} {'Threshold':>10} {'Gain (dB)':>10} {'Severity':>10}")
    for band in profile.bands:
        print(
            f"{band.frequency_hz:>10} {band.threshold_db:>10.0f} "
            f"{band.gain_db:>10.1f} {band.severity.value:>10}"
        )


if __name__ == "__main__":
    main()
