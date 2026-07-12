"""Layer 3: text-defined keyword spotting + visual transcription.

The user defines keywords as PLAIN TEXT; the system transcribes an audio clip
with Whisper and reports where those keywords occur, with timestamps. The same
transcription doubles as the visual transcript for the frontend.

    audio  ->  [ Whisper ASR ]  ->  transcript (segments + word timings)
                                       |-> full transcript (visual)
                                       |-> keyword detections (timestamps)

Design: the ASR model sits behind a small ``TranscriptionEngine`` interface so
the engine can be swapped without touching the matching logic. Today it is
Whisper (chosen because it also gives the transcript for free and works in
Spanish); a dedicated open-vocabulary spotter is roadmap, NOT now.

Keyword matching is deliberately model-agnostic: it runs on the ``Transcript``
object, so it works with any engine that produces one.

Device handling is NOT reinvented here: it reuses ``get_device()`` from the
voice-enhancement module (validated on the RTX 5060 / cu128), and audio loading
reuses ``load_waveform`` (wav/m4a/mp3/...).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from audio.voice_enhancement import get_device, load_waveform, resample, to_mono

logger = logging.getLogger(__name__)

# Whisper always operates at 16 kHz mono.
ASR_SAMPLE_RATE = 16000
DEFAULT_MODEL_NAME = "small"  # multilingual "small" (works in Spanish)
DEFAULT_LANGUAGE = "en"


# --- Data model ------------------------------------------------------------


@dataclass
class WordTiming:
    """A single transcribed word with its time span and confidence."""

    word: str
    start: float
    end: float
    probability: float | None = None


@dataclass
class TranscriptSegment:
    """A transcript segment (a phrase-sized chunk) with its time span."""

    start: float
    end: float
    text: str


@dataclass
class Transcript:
    """Full transcription result, used both for the visual transcript and matching."""

    language: str
    text: str
    segments: list[TranscriptSegment]
    words: list[WordTiming] = field(default_factory=list)


@dataclass
class KeywordDetection:
    """One occurrence of a keyword in the audio."""

    keyword: str  # the query, as the user typed it
    matched_text: str  # the actual text that matched (original casing/accents)
    start: float
    end: float
    confidence: float | None = None


# --- Text normalization (accent/case-insensitive matching) -----------------


def _normalize(text: str) -> str:
    """Lowercase and strip diacritics for robust, accent-insensitive matching.

    Note: NFKD decomposition also folds 'ñ' -> 'n'. That is acceptable (and
    consistent) for accent-insensitive spotting in this prototype.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return without_accents.lower()


def _tokens(text: str) -> list[str]:
    """Split text into normalized word tokens (drops punctuation/whitespace)."""
    return re.findall(r"\w+", _normalize(text), flags=re.UNICODE)


# --- Transcription engine interface (swappable) ----------------------------


class TranscriptionEngine(Protocol):
    """Any ASR backend that turns a 16 kHz mono waveform into a ``Transcript``.

    Implement this to swap Whisper for another engine (e.g. a future dedicated
    open-vocabulary keyword spotter) without changing the matching logic.
    """

    def transcribe(self, audio: np.ndarray, language: str = DEFAULT_LANGUAGE) -> Transcript:
        ...


class WhisperEngine:
    """``TranscriptionEngine`` backed by openai-whisper (PyTorch)."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device=None):
        # Reuse the shared device logic (CUDA with automatic CPU fallback).
        self.device = device or get_device()
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            import whisper

            logger.info("Loading Whisper '%s' on %s ...", self.model_name, self.device)
            self._model = whisper.load_model(self.model_name, device=self.device)
        return self._model

    def transcribe(self, audio: np.ndarray, language: str = DEFAULT_LANGUAGE) -> Transcript:
        model = self._ensure_model()
        result = model.transcribe(
            audio,
            language=language,
            word_timestamps=True,
            fp16=(self.device.type == "cuda"),
        )
        return _transcript_from_whisper(result)


def _transcript_from_whisper(result: dict) -> Transcript:
    """Convert a raw whisper result dict into a ``Transcript``."""
    segments: list[TranscriptSegment] = []
    words: list[WordTiming] = []
    for segment in result.get("segments", []):
        segments.append(
            TranscriptSegment(
                start=float(segment["start"]),
                end=float(segment["end"]),
                text=segment["text"].strip(),
            )
        )
        for word in segment.get("words", []):
            words.append(
                WordTiming(
                    word=word["word"].strip(),
                    start=float(word["start"]),
                    end=float(word["end"]),
                    probability=word.get("probability"),
                )
            )
    return Transcript(
        language=result.get("language", DEFAULT_LANGUAGE),
        text=result.get("text", "").strip(),
        segments=segments,
        words=words,
    )


# Lazily-built default engine so importing this module stays cheap.
_DEFAULT_ENGINE: TranscriptionEngine | None = None


def get_default_engine() -> TranscriptionEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = WhisperEngine()
    return _DEFAULT_ENGINE


# --- Audio loading ---------------------------------------------------------


def load_audio_for_asr(path: str | Path) -> np.ndarray:
    """Load any supported file as a 16 kHz mono float32 array for the ASR model."""
    waveform, sample_rate = load_waveform(path)
    waveform = to_mono(waveform)
    waveform = resample(waveform, sample_rate, ASR_SAMPLE_RATE)
    return waveform.squeeze(0).contiguous().numpy().astype("float32")


def _as_array(audio) -> np.ndarray:
    """Accept either a file path or an already-prepared 16 kHz mono array."""
    if isinstance(audio, np.ndarray):
        return audio.astype("float32")
    return load_audio_for_asr(audio)


# --- Public interface ------------------------------------------------------


def transcribe(
    audio,
    language: str = DEFAULT_LANGUAGE,
    engine: TranscriptionEngine | None = None,
) -> Transcript:
    """Transcribe audio (path or 16 kHz mono array) into a ``Transcript``.

    Returns the full text plus per-segment timings for the visual transcript.
    """
    engine = engine or get_default_engine()
    return engine.transcribe(_as_array(audio), language=language)


def spot_keywords_in_transcript(
    transcript: Transcript, keywords: list[str]
) -> list[KeywordDetection]:
    """Find keywords in an existing transcript (pure text matching, no model).

    Matching is accent/case-insensitive and whole-word within phrases: querying
    "maria" detects "María" in "dile a María que venga". Multi-word keywords
    (e.g. "hola mundo") are matched as consecutive word sequences.

    Uses word-level timings when available (precise per-word timestamps); falls
    back to segment-level ranges otherwise.
    """
    detections: list[KeywordDetection] = []

    if transcript.words:
        normalized_words = [_normalize_word(w.word) for w in transcript.words]
        for keyword in keywords:
            query = _tokens(keyword)
            if not query:
                continue
            span = len(query)
            for i in range(len(transcript.words) - span + 1):
                if normalized_words[i : i + span] == query:
                    window = transcript.words[i : i + span]
                    probs = [w.probability for w in window if w.probability is not None]
                    detections.append(
                        KeywordDetection(
                            keyword=keyword,
                            matched_text=" ".join(w.word for w in window),
                            start=window[0].start,
                            end=window[-1].end,
                            confidence=(sum(probs) / len(probs)) if probs else None,
                        )
                    )
    else:
        # Fallback: no word timings, match within each segment and report its range.
        for keyword in keywords:
            query = _tokens(keyword)
            if not query:
                continue
            for segment in transcript.segments:
                if _contains_subsequence(_tokens(segment.text), query):
                    detections.append(
                        KeywordDetection(
                            keyword=keyword,
                            matched_text=segment.text,
                            start=segment.start,
                            end=segment.end,
                            confidence=None,
                        )
                    )

    detections.sort(key=lambda d: d.start)
    return detections


def spot_keywords(
    audio,
    keywords: list[str],
    language: str = DEFAULT_LANGUAGE,
    engine: TranscriptionEngine | None = None,
) -> tuple[Transcript, list[KeywordDetection]]:
    """Transcribe audio and detect keywords in one call.

    Returns (transcript, detections) so the caller also gets the visual
    transcript without transcribing twice.
    """
    transcript = transcribe(audio, language=language, engine=engine)
    return transcript, spot_keywords_in_transcript(transcript, keywords)


# --- Matching helpers ------------------------------------------------------


def _normalize_word(word: str) -> str:
    """Normalize a single transcript word to its bare token (no punctuation)."""
    tokens = _tokens(word)
    return tokens[0] if len(tokens) == 1 else "".join(tokens)


def _contains_subsequence(haystack: list[str], needle: list[str]) -> bool:
    """True if ``needle`` appears as a contiguous run inside ``haystack``."""
    span = len(needle)
    return any(haystack[i : i + span] == needle for i in range(len(haystack) - span + 1))
