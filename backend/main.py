import sys
from pathlib import Path

# The audio pipeline package lives at the repo root, one level above this file.
# Make it importable so the backend can stay thin and reuse the audio/ logic
# instead of duplicating it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from audio.audiogram_compensation import (
    AUDIOMETRIC_FREQUENCIES,
    Audiogram,
    Ear,
    HearingProfile,
    derive_hearing_profile,
)

app = FastAPI(title="SOCIELSA Hear API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Plausible range for pure-tone audiometric thresholds, in dB HL. Values outside
# this range almost certainly indicate a malformed audiogram.
MIN_THRESHOLD_DB = -10.0
MAX_THRESHOLD_DB = 120.0


# --- Request / response schemas -------------------------------------------
#
# The request mirrors the on-disk synthetic audiogram format (parallel arrays),
# so the JSON files in data/ can be POSTed as-is.


class AudiogramRequest(BaseModel):
    patient_id: str = "unknown"
    description: str = ""
    frequencies_hz: list[int] = Field(
        ..., description="Test frequencies (Hz); must match the standard audiometric bands."
    )
    right_ear_db: list[float] = Field(..., description="Right-ear thresholds (dB HL) per frequency.")
    left_ear_db: list[float] = Field(..., description="Left-ear thresholds (dB HL) per frequency.")

    @model_validator(mode="after")
    def _validate_shape(self) -> "AudiogramRequest":
        if tuple(self.frequencies_hz) != AUDIOMETRIC_FREQUENCIES:
            raise ValueError(
                f"frequencies_hz must be exactly {list(AUDIOMETRIC_FREQUENCIES)}, "
                f"got {self.frequencies_hz}"
            )
        for ear_name, thresholds in (("right_ear_db", self.right_ear_db), ("left_ear_db", self.left_ear_db)):
            if len(thresholds) != len(self.frequencies_hz):
                raise ValueError(
                    f"{ear_name} must have {len(self.frequencies_hz)} values "
                    f"(one per frequency), got {len(thresholds)}"
                )
            for value in thresholds:
                if not MIN_THRESHOLD_DB <= value <= MAX_THRESHOLD_DB:
                    raise ValueError(
                        f"{ear_name} threshold {value} dB HL is outside the plausible "
                        f"range [{MIN_THRESHOLD_DB}, {MAX_THRESHOLD_DB}]"
                    )
        return self

    def to_audiogram(self) -> Audiogram:
        return Audiogram(
            right_ear=dict(zip(self.frequencies_hz, self.right_ear_db)),
            left_ear=dict(zip(self.frequencies_hz, self.left_ear_db)),
            patient_id=self.patient_id,
            description=self.description,
        )


class BandProfileResponse(BaseModel):
    frequency_hz: int
    threshold_db: float
    gain_db: float
    severity: str


class EarProfileResponse(BaseModel):
    ear: str
    bands: list[BandProfileResponse]

    @classmethod
    def from_profile(cls, profile: HearingProfile) -> "EarProfileResponse":
        return cls(
            ear=profile.ear.value,
            bands=[
                BandProfileResponse(
                    frequency_hz=band.frequency_hz,
                    threshold_db=band.threshold_db,
                    gain_db=band.gain_db,
                    severity=band.severity.value,
                )
                for band in profile.bands
            ],
        )


class HearingProfileResponse(BaseModel):
    patient_id: str
    right: EarProfileResponse
    left: EarProfileResponse


# --- Endpoints -------------------------------------------------------------


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/audiogram", response_model=HearingProfileResponse)
def audiogram(request: AudiogramRequest) -> HearingProfileResponse:
    """Derive a per-band hearing profile (gain + severity) for both ears.

    Layer 1 of the pipeline: deterministic, audiogram-based compensation. The
    endpoint only orchestrates and serializes; the prescription logic lives in
    audio/audiogram_compensation.py.
    """
    audiogram = request.to_audiogram()
    return HearingProfileResponse(
        patient_id=audiogram.patient_id,
        right=EarProfileResponse.from_profile(derive_hearing_profile(audiogram, Ear.RIGHT)),
        left=EarProfileResponse.from_profile(derive_hearing_profile(audiogram, Ear.LEFT)),
    )
