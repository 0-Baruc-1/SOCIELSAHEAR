"""SOCIELSA Hear audio pipeline package."""

from audio.audiogram_compensation import (
    AUDIOMETRIC_FREQUENCIES,
    Audiogram,
    BandProfile,
    Ear,
    HearingProfile,
    Severity,
    audiogram_from_dict,
    classify_severity,
    derive_hearing_profile,
    half_gain,
    load_audiogram,
)

__all__ = [
    "AUDIOMETRIC_FREQUENCIES",
    "Audiogram",
    "BandProfile",
    "Ear",
    "HearingProfile",
    "Severity",
    "audiogram_from_dict",
    "classify_severity",
    "derive_hearing_profile",
    "half_gain",
    "load_audiogram",
]
