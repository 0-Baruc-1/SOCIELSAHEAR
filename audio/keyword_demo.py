"""End-to-end demo for Layer 3 (keyword spotting + visual transcription).

Transcribes a voice recording and reports:
  1. the full transcript with per-segment timestamps (the "visual transcript"), and
  2. keyword detections with timestamps.

By default it reuses your real recording at data/noisy_sample.<ext>. Keywords may
be passed on the command line; if none are given, a couple of content words are
auto-picked from the transcript so the demo always shows a detection.

Run from the repo root:

    python -m audio.keyword_demo                         # auto-pick keywords
    python -m audio.keyword_demo maria doctor            # explicit keywords
    python -m audio.keyword_demo --audio path/to.wav hola mundo
"""

import argparse
import logging
from pathlib import Path

from audio.keyword_spotting import _tokens, spot_keywords, transcribe

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REAL_SAMPLE_CANDIDATES = [
    "noisy_sample.wav",
    "noisy_sample.m4a",
    "noisy_sample.mp3",
    "noisy_sample.flac",
    "noisy_sample.ogg",
]


def find_real_sample() -> Path | None:
    for name in REAL_SAMPLE_CANDIDATES:
        candidate = DATA_DIR / name
        if candidate.exists():
            return candidate
    return None


def auto_pick_keywords(transcript, count: int = 3) -> list[str]:
    """Pick a few salient content words from the transcript for a demo query."""
    seen: list[str] = []
    for token in _tokens(transcript.text):
        if len(token) >= 4 and token not in seen:
            seen.append(token)
        if len(seen) >= count:
            break
    return seen


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default=None, help="Path to an audio file to analyze.")
    parser.add_argument("keywords", nargs="*", help="Keywords to spot (optional).")
    args = parser.parse_args()

    audio_path = Path(args.audio) if args.audio else find_real_sample()
    if audio_path is None or not audio_path.exists():
        print("No audio found. Drop a recording at data/noisy_sample.wav (or .m4a/.mp3)")
        print("or pass one with --audio path/to/file.")
        return
    print(f"Audio: {audio_path}\n")

    # Auto-pick keywords only after we have a transcript, so transcribe first.
    keywords = args.keywords
    if not keywords:
        transcript = transcribe(audio_path)
        keywords = auto_pick_keywords(transcript)
        print(f"No keywords given; auto-picked from transcript: {keywords}\n")
        _, detections = spot_keywords(audio_path, keywords)  # re-uses cached model
    else:
        transcript, detections = spot_keywords(audio_path, keywords)

    print(f"Detected language: {transcript.language}")
    print("\n=== Full transcript (visual) ===")
    for segment in transcript.segments:
        print(f"  [{segment.start:6.2f} - {segment.end:6.2f}]  {segment.text}")

    print(f"\n=== Keyword detections ({len(detections)}) ===")
    if not detections:
        print("  (none of the keywords were found)")
    for det in detections:
        confidence = f"{det.confidence:.2f}" if det.confidence is not None else "n/a"
        print(
            f"  '{det.keyword}' -> \"{det.matched_text}\" "
            f"@ [{det.start:.2f}s - {det.end:.2f}s]  conf={confidence}"
        )


if __name__ == "__main__":
    main()
