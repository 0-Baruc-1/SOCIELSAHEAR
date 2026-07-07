"""Smoke test for the SOCIELSA Hear API.

Assumes the backend is running on http://localhost:8000. Start it with:

    python -m uvicorn backend.main:app --port 8000     # from the repo root

Then run this script (from the repo root):

    python backend/test_endpoints.py

It hits /enhance, /transcribe and /keywords using the real recording at
data/noisy_sample.m4a, and prints results so they can be inspected/compared.
"""

import sys
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUDIO_PATH = DATA_DIR / "noisy_sample.m4a"
ENHANCED_OUT = DATA_DIR / "api_enhanced.wav"
KEYWORDS = ["hola", "probando"]  # words expected in the real recording


def require_server() -> None:
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        response.raise_for_status()
    except requests.RequestException:
        print(f"ERROR: backend not reachable at {BASE_URL}.")
        print("Start it with:  python -m uvicorn backend.main:app --port 8000")
        sys.exit(1)


def print_transcript(label: str, transcript: dict) -> None:
    print(f"\n--- Transcript ({label}), language={transcript['language']} ---")
    for seg in transcript["segments"]:
        print(f"  [{seg['start']:6.2f} - {seg['end']:6.2f}]  {seg['text']}")


def test_enhance() -> None:
    print("\n=== POST /enhance (generic) ===")
    with open(AUDIO_PATH, "rb") as audio:
        response = requests.post(f"{BASE_URL}/enhance", files={"file": audio}, timeout=300)
    response.raise_for_status()
    ENHANCED_OUT.write_bytes(response.content)
    print(f"Enhanced audio saved to: {ENHANCED_OUT}  ({len(response.content)} bytes)")
    print(f"Content-Type: {response.headers.get('content-type')}")


def test_transcribe_compare() -> None:
    print("\n=== POST /transcribe (raw vs enhance_first) ===")
    with open(AUDIO_PATH, "rb") as audio:
        raw = requests.post(f"{BASE_URL}/transcribe", files={"file": audio}, timeout=300)
    raw.raise_for_status()
    print_transcript("RAW audio", raw.json())

    with open(AUDIO_PATH, "rb") as audio:
        enhanced = requests.post(
            f"{BASE_URL}/transcribe",
            files={"file": audio},
            data={"enhance_first": "true"},
            timeout=300,
        )
    enhanced.raise_for_status()
    print_transcript("ENHANCED first (chaining)", enhanced.json())

    print("\nCompare the two transcripts above to see whether enhancement helps ASR.")


def test_keywords() -> None:
    print(f"\n=== POST /keywords (keywords={KEYWORDS}) ===")
    with open(AUDIO_PATH, "rb") as audio:
        response = requests.post(
            f"{BASE_URL}/keywords",
            files={"file": audio},
            data={"keywords": ",".join(KEYWORDS)},
            timeout=300,
        )
    response.raise_for_status()
    payload = response.json()
    print_transcript("for keyword spotting", payload["transcript"])
    detections = payload["detections"]
    print(f"\nDetections ({len(detections)}):")
    if not detections:
        print("  (none found)")
    for det in detections:
        confidence = f"{det['confidence']:.2f}" if det["confidence"] is not None else "n/a"
        print(
            f"  '{det['keyword']}' -> \"{det['matched_text']}\" "
            f"@ [{det['start']:.2f}s - {det['end']:.2f}s]  conf={confidence}"
        )


def main() -> None:
    if not AUDIO_PATH.exists():
        print(f"ERROR: test audio not found at {AUDIO_PATH}")
        sys.exit(1)
    require_server()
    test_enhance()
    test_transcribe_compare()
    test_keywords()
    print("\nAll endpoint tests completed.")


if __name__ == "__main__":
    main()
