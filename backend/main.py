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


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no extra dependency): sets KEY=VALUE pairs from the
    repo-root .env into the environment without overriding existing variables.
    Used so FIREWORKS_API_KEY can live in .env for the clinical report endpoint.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent.parent / ".env")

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
    # Production frontend on Vercel.
    allow_origins=["https://socielsa-hear.vercel.app"],
    # Regex covers:
    #  - the Vite dev server on any localhost port (Vite picks 5173, 5174, ...
    #    depending on what is free), so the frontend works regardless of its port;
    #  - any *.vercel.app origin (preview/branch deployments). CORSMiddleware does
    #    not accept wildcards in allow_origins, so the wildcard goes here.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+|https://[A-Za-z0-9-]+\.vercel\.app",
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
    language: str = Form("en", description="Whisper language code (e.g. 'en', 'es')."),
) -> KeywordsResponse:
    """Layer 3: spot text-defined keywords and return detections + transcript."""
    keyword_list = _parse_keywords(keywords)
    input_path = _save_upload(file)
    temp_paths = [input_path]
    try:
        audio_path = _prepare_audio_path(input_path, enhance_first, temp_paths)
        transcript = transcribe(audio_path, language=language)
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


# --- Clinical report (Gemma via Fireworks AI) ------------------------------
#
# A new, self-contained feature: it does NOT touch the audio pipeline. Given a
# hearing profile (and optionally enhancement metrics), it asks Gemma to draft a
# Spanish clinical report — always a draft the audiologist must validate and sign.

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
# Gemma 4 by default (as requested); override with FIREWORKS_MODEL if that model is
# not deployed on your Fireworks account (any OpenAI-compatible chat model works).
FIREWORKS_MODEL = os.environ.get(
    "FIREWORKS_MODEL", "accounts/fireworks/models/gemma-4-26b-a4b-it"
)
CLINICAL_DISCLAIMER = (
    "Este reporte es un borrador generado automáticamente. "
    "El audiólogo debe validar y firmar antes de su uso clínico."
)


class ReportBand(BaseModel):
    frequency_hz: int
    threshold_db: float
    gain_db: float
    severity: str


class ReportEar(BaseModel):
    ear: str
    bands: list[ReportBand]


class EnhancementMetrics(BaseModel):
    stoi: float | None = None
    pesq: float | None = None


class ReportRequest(BaseModel):
    patient_id: str = "unknown"
    right: ReportEar
    left: ReportEar
    metrics: EnhancementMetrics | None = None


class ReportResponse(BaseModel):
    report: str
    disclaimer: str


def _ear_summary(ear: ReportEar) -> str:
    return "; ".join(
        f"{band.frequency_hz} Hz: {band.threshold_db:.0f} dB HL ({band.severity})" for band in ear.bands
    )


def _build_report_messages(request: ReportRequest) -> list[dict]:
    system = (
        "Eres un asistente de audiología clínica. Generas reportes profesionales pero "
        "accesibles, en español, basados en datos audiométricos. NUNCA haces diagnósticos "
        "autónomos; el reporte es un borrador para que el audiólogo valide y firme. Siempre "
        f'incluyes la frase "{CLINICAL_DISCLAIMER}"'
    )
    parts = [
        f"Paciente: {request.patient_id}.",
        f"Umbrales del oído derecho: {_ear_summary(request.right)}.",
        f"Umbrales del oído izquierdo: {_ear_summary(request.left)}.",
    ]
    if request.metrics and (request.metrics.stoi is not None or request.metrics.pesq is not None):
        measured = []
        if request.metrics.stoi is not None:
            measured.append(f"STOI {request.metrics.stoi:.3f}")
        if request.metrics.pesq is not None:
            measured.append(f"PESQ {request.metrics.pesq:.2f}")
        parts.append(
            "Resultados del realce de voz (mejora de inteligibilidad/calidad): "
            + ", ".join(measured)
            + ". Menciona brevemente esta mejora."
        )
    parts.append(
        "Redacta un reporte de 200-300 palabras con: (1) resumen del perfil auditivo, "
        "(2) interpretación clínica básica, y (3) recomendaciones generales. Incluye la "
        "severidad por banda cuando sea relevante. Escribe en texto plano, sin formato "
        "Markdown (sin asteriscos, almohadillas ni viñetas con símbolos)."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]


def _strip_disclaimer(text: str) -> str:
    """Remove a trailing copy of the disclaimer so the frontend renders it once
    (in italics). The model is asked to include it; we return it separately."""
    marker = "Este reporte es un borrador generado automáticamente"
    index = text.find(marker)
    return text[:index].rstrip() if index != -1 else text.strip()


@app.post("/report", response_model=ReportResponse)
def report(request: ReportRequest) -> ReportResponse:
    """Generate a Spanish clinical report draft with Gemma (via Fireworks AI)."""
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise HTTPException(
            503,
            "FIREWORKS_API_KEY is not configured. Set it in the environment or in a .env "
            "file at the repo root to enable clinical report generation.",
        )

    from openai import OpenAI  # OpenAI-compatible client pointed at Fireworks

    client = OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)
    try:
        completion = client.chat.completions.create(
            model=FIREWORKS_MODEL,
            messages=_build_report_messages(request),
            temperature=0.4,
            max_tokens=1200,
        )
    except Exception as exc:
        raise HTTPException(502, f"Report generation failed (Fireworks AI): {exc}")

    body = (completion.choices[0].message.content or "").strip()
    if not body:
        raise HTTPException(502, "Fireworks AI returned an empty report.")
    return ReportResponse(report=_strip_disclaimer(body), disclaimer=CLINICAL_DISCLAIMER)
