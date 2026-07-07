"""Layer 1: deterministic audiogram-based gain compensation.

This module turns a patient's audiogram (hearing thresholds in dB HL per
frequency) into a per-band amplification profile, using a simple and documented
prescription rule (a "half-gain rule" approximation).

    audiogram (dB HL per band)  ->  hearing profile (gain in dB per band)

IMPORTANT (clinical disclaimer):
    This is an engineering approximation intended for prototyping the
    personalization pipeline. It is NOT a certified clinical fitting formula
    (such as NAL-NL2 or DSL). Any output must be reviewed and validated by an
    audiologist before clinical use. SOCIELSA Hear is an *assistant*, never an
    autonomous diagnostic tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# Standard audiometric test frequencies, in Hz. These are the pure-tone points a
# clinical audiogram is measured at, from low-pitch to high-pitch.
AUDIOMETRIC_FREQUENCIES: tuple[int, ...] = (250, 500, 1000, 2000, 4000, 8000)

# Thresholds at or below this level (dB HL) are considered within normal limits,
# so no amplification is prescribed for them.
NORMAL_HEARING_THRESHOLD_DB: float = 20.0

# Upper bound on prescribed gain (dB). Real fittings cap gain to keep the signal
# comfortable and to avoid acoustic feedback; profound losses would otherwise
# demand unrealistic amplification.
DEFAULT_MAX_GAIN_DB: float = 40.0


class Ear(str, Enum):
    """Which ear a set of thresholds or a profile belongs to."""

    LEFT = "left"
    RIGHT = "right"


class Severity(str, Enum):
    """Hearing-loss severity category for a single band.

    Boundaries follow a common audiometric classification (dB HL). To keep five
    buckets we fold the clinical "moderately severe" band into MODERATE.
    """

    NORMAL = "normal"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    PROFOUND = "profound"


@dataclass
class Audiogram:
    """A patient's hearing thresholds, per ear.

    Each ear maps every frequency in ``AUDIOMETRIC_FREQUENCIES`` to the quietest
    level (dB HL) the patient can hear at that pitch. Higher numbers mean worse
    hearing (more attenuation before the tone is perceived).
    """

    right_ear: dict[int, float]
    left_ear: dict[int, float]
    patient_id: str = "unknown"
    description: str = ""

    def thresholds(self, ear: Ear) -> dict[int, float]:
        """Return the threshold map for the requested ear."""
        return self.right_ear if ear == Ear.RIGHT else self.left_ear


@dataclass
class BandProfile:
    """Per-frequency result: input threshold, prescribed gain, and severity."""

    frequency_hz: int
    threshold_db: float
    gain_db: float
    severity: Severity


@dataclass
class HearingProfile:
    """The derived personalization profile for a single ear.

    ``bands`` is ordered to match ``AUDIOMETRIC_FREQUENCIES``.
    """

    ear: Ear
    patient_id: str
    bands: list[BandProfile]

    def gains(self) -> dict[int, float]:
        """Convenience view: frequency (Hz) -> prescribed gain (dB)."""
        return {band.frequency_hz: band.gain_db for band in self.bands}


def half_gain(
    threshold_db: float,
    normal_threshold_db: float = NORMAL_HEARING_THRESHOLD_DB,
    max_gain_db: float = DEFAULT_MAX_GAIN_DB,
) -> float:
    """Prescribe amplification for one band using a half-gain approximation.

    The classic Lybarger "half-gain rule" prescribes an insertion gain of about
    half the hearing-loss threshold. Here we first subtract a normal-hearing
    floor so that a healthy ear receives ~0 dB of gain, then apply the one-half
    factor and clamp the result:

        loss = max(0, threshold_db - normal_threshold_db)
        gain = clamp(0.5 * loss, 0, max_gain_db)

    This is a documented approximation, not a certified prescription formula.
    """
    loss_db = max(0.0, threshold_db - normal_threshold_db)
    gain_db = 0.5 * loss_db
    return round(min(gain_db, max_gain_db), 1)


def classify_severity(threshold_db: float) -> Severity:
    """Classify a single threshold (dB HL) into a severity category.

    Ranges (dB HL):
        <= 25        normal
        26 .. 40     mild
        41 .. 70     moderate   (folds in "moderately severe")
        71 .. 90     severe
        > 90         profound
    """
    if threshold_db <= 25:
        return Severity.NORMAL
    if threshold_db <= 40:
        return Severity.MILD
    if threshold_db <= 70:
        return Severity.MODERATE
    if threshold_db <= 90:
        return Severity.SEVERE
    return Severity.PROFOUND


def derive_hearing_profile(
    audiogram: Audiogram,
    ear: Ear,
    normal_threshold_db: float = NORMAL_HEARING_THRESHOLD_DB,
    max_gain_db: float = DEFAULT_MAX_GAIN_DB,
) -> HearingProfile:
    """Derive the per-band gain + severity profile for one ear of an audiogram."""
    thresholds = audiogram.thresholds(ear)
    bands: list[BandProfile] = []
    for frequency_hz in AUDIOMETRIC_FREQUENCIES:
        threshold_db = thresholds[frequency_hz]
        bands.append(
            BandProfile(
                frequency_hz=frequency_hz,
                threshold_db=threshold_db,
                gain_db=half_gain(threshold_db, normal_threshold_db, max_gain_db),
                severity=classify_severity(threshold_db),
            )
        )
    return HearingProfile(ear=ear, patient_id=audiogram.patient_id, bands=bands)


# --- Serialization ---------------------------------------------------------
#
# On disk an audiogram is stored as JSON with parallel arrays (JSON object keys
# must be strings, so parallel arrays keep the frequency ordering explicit):
#
#     {
#       "patient_id": "synthetic-normal",
#       "description": "Normal hearing across all bands.",
#       "frequencies_hz": [250, 500, 1000, 2000, 4000, 8000],
#       "right_ear_db":   [10, 10, 5, 10, 15, 15],
#       "left_ear_db":    [5, 10, 10, 10, 10, 20]
#     }


def audiogram_from_dict(data: dict) -> Audiogram:
    """Build an ``Audiogram`` from the parallel-array JSON representation."""
    frequencies = data["frequencies_hz"]
    if tuple(frequencies) != AUDIOMETRIC_FREQUENCIES:
        raise ValueError(
            f"Expected frequencies {AUDIOMETRIC_FREQUENCIES}, got {tuple(frequencies)}"
        )
    return Audiogram(
        right_ear=dict(zip(frequencies, data["right_ear_db"])),
        left_ear=dict(zip(frequencies, data["left_ear_db"])),
        patient_id=data.get("patient_id", "unknown"),
        description=data.get("description", ""),
    )


def load_audiogram(path: str | Path) -> Audiogram:
    """Load an audiogram from a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return audiogram_from_dict(json.load(handle))
