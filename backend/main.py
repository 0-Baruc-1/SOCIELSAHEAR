import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# The audio pipeline package lives at the repo root, one level above this file.
# Make it importable so the backend can stay thin and reuse the audio/ logic
# instead of duplicating it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from starlette.background import BackgroundTask

from audio.audiogram_compensation import (
    AUDIOMETRIC_FREQUENCIES,
    Audiogram,
    Ear,
    HearingProfile,
    audiogram_from_dict,
    derive_hearing_profile,
)
from audio.keyword_spotting import (
    Transcript,
    spot_keywords_in_transcript,
    transcribe,
)
from audio.voice_enhancement import enhance_audio

app = FastAPI(title="SOCIELSA Hear API")

app.add_middleware(
    CORSMiddleware,
    # Allow the Vite dev server on any localhost port (Vite picks 5173, 5174, ...
    # depending on what is free), so the frontend works regardless of its port.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

# Plausible range for pure-tone audiometric thresholds, in dB HL. Values outside
# this range almost certainly indicate a malformed audiogram.
MIN_THRESHOLD_DB = -10.0
MAX_THRESHOLD_DB = 120.0


# --- Temp-file and audiogram helpers --------------------------------------


def _save_upload(upload: UploadFile) -> Path:
    """Persist an uploaded file to a temp path, preserving its extension.

    The extension matters: load_waveform routes .m4a/AAC through ffmpeg and
    everything else through libsndfile.
    """
    suffix = Path(upload.filename or "").suffix or ".bin"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as handle:
        shutil.copyfileobj(upload.file, handle)
    return Path(tmp_path)


def _temp_path(suffix: str) -> Path:
    """Create (and immediately close) an empty temp file, returning its path."""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return Path(tmp_path)


def _resolve_band_gains(
    band_gains_json: str | None, audiogram_json: str | None, ear: str
) -> dict[int, float] | None:
    """Resolve the Layer-1 band-gain vector from the optional request fields.

    Accepts either a ready band-gain dict ({"250": 0, ...}) or a full audiogram
    (parallel-array JSON) from which the profile is derived. Returns None for
    generic enhancement.
    """
    if band_gains_json:
        try:
            raw = json.loads(band_gains_json)
            return {int(k): float(v) for k, v in raw.items()}
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(422, f"Invalid band_gains: {exc}")
    if audiogram_json:
        try:
            audiogram = audiogram_from_dict(json.loads(audiogram_json))
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, f"Invalid audiogram: {exc}")
        selected_ear = Ear.LEFT if ear.lower() == "left" else Ear.RIGHT
        return derive_hearing_profile(audiogram, selected_ear).gains()
    return None


def _parse_keywords(raw: str) -> list[str]:
    """Parse keywords from a JSON array string or a comma-separated string."""
    raw = raw.strip()
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            return [str(k).strip() for k in parsed if str(k).strip()]
        except ValueError as exc:
            raise HTTPException(422, f"Invalid keywords JSON: {exc}")
    return [part.strip() for part in raw.split(",") if part.strip()]


# --- Request / response schemas -------------------------------------------
#
# The audiogram request mirrors the on-disk synthetic audiogram format (parallel
# arrays), so the JSON files in data/ can be POSTed as-is.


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


class SegmentResponse(BaseModel):
    start: float
    end: float
    text: str


class TranscriptResponse(BaseModel):
    language: str
    text: str
    segments: list[SegmentResponse]

    @classmethod
    def from_transcript(cls, transcript: Transcript) -> "TranscriptResponse":
        return cls(
            language=transcript.language,
            text=transcript.text,
            segments=[
                SegmentResponse(start=s.start, end=s.end, text=s.text) for s in transcript.segments
            ],
        )


class DetectionResponse(BaseModel):
    keyword: str
    matched_text: str
    start: float
    end: float
    confidence: float | None = None


class KeywordsResponse(BaseModel):
    transcript: TranscriptResponse
    detections: list[DetectionResponse]


# --- Endpoints -------------------------------------------------------------


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/audiogram", response_model=HearingProfileResponse)
def audiogram(request: AudiogramRequest) -> HearingProfileResponse:
    """Layer 1: derive a per-band hearing profile (gain + severity) for both ears.

    Deterministic, audiogram-based compensation. The endpoint only orchestrates
    and serializes; the prescription logic lives in audio/audiogram_compensation.py.
    """
    audiogram = request.to_audiogram()
    return HearingProfileResponse(
        patient_id=audiogram.patient_id,
        right=EarProfileResponse.from_profile(derive_hearing_profile(audiogram, Ear.RIGHT)),
        left=EarProfileResponse.from_profile(derive_hearing_profile(audiogram, Ear.LEFT)),
    )


@app.post("/enhance")
def enhance(
    file: UploadFile = File(...),
    band_gains: str | None = Form(None),
    audiogram: str | None = Form(None),
    ear: str = Form("right"),
) -> FileResponse:
    """Layer 2: return the enhanced audio as a downloadable WAV.

    If band_gains (or an audiogram to derive them from) is provided, applies the
    Layer-1 audiogram compensation after denoising; otherwise generic enhancement.
    """
    input_path = _save_upload(file)
    output_path = _temp_path(".wav")
    try:
        gains = _resolve_band_gains(band_gains, audiogram, ear)
        enhance_audio(input_path, output_path, band_gains=gains)
    except HTTPException:
        output_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Enhancement failed: {exc}")
    finally:
        input_path.unlink(missing_ok=True)

    # The output is streamed after this function returns, so delete it in a
    # background task once the response has been sent.
    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename="enhanced.wav",
        background=BackgroundTask(lambda: output_path.unlink(missing_ok=True)),
    )


def _prepare_audio_path(input_path: Path, enhance_first: bool, temp_paths: list[Path]) -> Path:
    """Optionally run Layer 2 first; return the path to transcribe."""
    if not enhance_first:
        return input_path
    enhanced = _temp_path(".wav")
    temp_paths.append(enhanced)
    enhance_audio(input_path, enhanced)
    return enhanced


@app.post("/transcribe", response_model=TranscriptResponse)
def transcribe_endpoint(
    file: UploadFile = File(...),
    enhance_first: bool = Form(False),
) -> TranscriptResponse:
    """Layer 3: transcribe audio, returning per-segment timestamps.

    If enhance_first is true, the audio is passed through Layer 2 (denoising)
    before transcription (the enhance -> transcribe chaining).
    """
    input_path = _save_upload(file)
    temp_paths = [input_path]
    try:
        audio_path = _prepare_audio_path(input_path, enhance_first, temp_paths)
        transcript = transcribe(audio_path)
        return TranscriptResponse.from_transcript(transcript)
    except Exception as exc:
        raise HTTPException(500, f"Transcription failed: {exc}")
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)


@app.post("/keywords", response_model=KeywordsResponse)
def keywords_endpoint(
    file: UploadFile = File(...),
    keywords: str = Form(..., description="JSON array or comma-separated keywords."),
    enhance_first: bool = Form(False),
) -> KeywordsResponse:
    """Layer 3: spot text-defined keywords and return detections + transcript."""
    keyword_list = _parse_keywords(keywords)
    input_path = _save_upload(file)
    temp_paths = [input_path]
    try:
        audio_path = _prepare_audio_path(input_path, enhance_first, temp_paths)
        transcript = transcribe(audio_path)
        detections = spot_keywords_in_transcript(transcript, keyword_list)
        return KeywordsResponse(
            transcript=TranscriptResponse.from_transcript(transcript),
            detections=[
                DetectionResponse(
                    keyword=d.keyword,
                    matched_text=d.matched_text,
                    start=d.start,
                    end=d.end,
                    confidence=d.confidence,
                )
                for d in detections
            ],
        )
    except Exception as exc:
        raise HTTPException(500, f"Keyword spotting failed: {exc}")
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)
