"""Simple tests for the audiogram compensation module.

Runnable two ways (no extra dependencies required):

    python -m pytest audio/test_audiogram_compensation.py     # with pytest
    python audio/test_audiogram_compensation.py               # standalone
"""

import sys
from pathlib import Path

# Allow running as a plain script: make the repo root importable so `audio`
# resolves whether or not pytest set up the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio.audiogram_compensation import (  # noqa: E402
    AUDIOMETRIC_FREQUENCIES,
    Ear,
    Severity,
    classify_severity,
    derive_hearing_profile,
    half_gain,
    load_audiogram,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_half_gain_zero_for_normal_hearing():
    # Thresholds within the normal-hearing floor get no amplification.
    assert half_gain(0) == 0.0
    assert half_gain(20) == 0.0


def test_half_gain_is_half_of_loss_above_floor():
    # 60 dB HL threshold, 20 dB floor -> 40 dB loss -> 20 dB gain.
    assert half_gain(60) == 20.0
    # 40 dB HL threshold -> 20 dB loss -> 10 dB gain.
    assert half_gain(40) == 10.0


def test_half_gain_is_capped():
    # A profound loss would demand >40 dB, but gain is clamped to the max.
    assert half_gain(200) == 40.0


def test_classify_severity_boundaries():
    assert classify_severity(20) == Severity.NORMAL
    assert classify_severity(25) == Severity.NORMAL
    assert classify_severity(26) == Severity.MILD
    assert classify_severity(40) == Severity.MILD
    assert classify_severity(41) == Severity.MODERATE
    assert classify_severity(70) == Severity.MODERATE
    assert classify_severity(71) == Severity.SEVERE
    assert classify_severity(90) == Severity.SEVERE
    assert classify_severity(91) == Severity.PROFOUND


def test_derive_profile_has_one_band_per_frequency():
    audiogram = load_audiogram(DATA_DIR / "audiogram_high_frequency_loss.json")
    profile = derive_hearing_profile(audiogram, Ear.RIGHT)
    assert [band.frequency_hz for band in profile.bands] == list(AUDIOMETRIC_FREQUENCIES)


def test_normal_audiogram_needs_no_gain():
    audiogram = load_audiogram(DATA_DIR / "audiogram_normal.json")
    profile = derive_hearing_profile(audiogram, Ear.RIGHT)
    assert all(band.gain_db == 0.0 for band in profile.bands)
    assert all(band.severity == Severity.NORMAL for band in profile.bands)


def test_high_frequency_loss_gains_increase_with_pitch():
    # A sloping loss should prescribe more gain at higher frequencies.
    audiogram = load_audiogram(DATA_DIR / "audiogram_high_frequency_loss.json")
    profile = derive_hearing_profile(audiogram, Ear.RIGHT)
    gains = [band.gain_db for band in profile.bands]
    assert gains == sorted(gains)
    assert gains[-1] > gains[0]


def test_severe_asymmetric_ears_differ():
    audiogram = load_audiogram(DATA_DIR / "audiogram_severe_asymmetric.json")
    right = derive_hearing_profile(audiogram, Ear.RIGHT)
    left = derive_hearing_profile(audiogram, Ear.LEFT)
    # The worse (right) ear should get at least as much gain in every band.
    for right_band, left_band in zip(right.bands, left.bands):
        assert right_band.gain_db >= left_band.gain_db
    # And its worst band should be classified profound.
    assert any(band.severity == Severity.PROFOUND for band in right.bands)


def _run_all():
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
