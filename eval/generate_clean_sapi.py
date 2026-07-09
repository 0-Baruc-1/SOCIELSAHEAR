"""Bootstrap clean Spanish reference speech via Windows SAPI.

This is ONE option to obtain clean speech for the eval harness (see eval/README.md
for the others: dropping real clean-voice files, or using the project TTS stack
Voicebox / Qwen3-TTS). SAPI is Windows-only but needs nothing installed and
produces intelligible Spanish good enough to validate the harness end-to-end.

Run:  python -m eval.generate_clean_sapi
Writes WAVs into eval/data/clean/.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CLEAN_DIR = Path(__file__).resolve().parent / "data" / "clean"

# Short Spanish phrases (include the kind of keywords Layer 3 spots).
PHRASES = {
    "clean_01": "Hola María, por favor llamá al doctor mañana por la mañana.",
    "clean_02": "El paciente necesita revisar su audífono la próxima semana.",
    "clean_03": "Uno, dos, tres, cuatro, cinco, seis, siete, ocho.",
}

VOICE = "Microsoft Helena Desktop"  # es-ES voice present on this machine


def synthesize(text: str, out_path: Path) -> None:
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"try {{ $s.SelectVoice('{VOICE}') }} catch {{}}; "
        f"$s.SetOutputToWaveFile('{out_path}'); "
        f"$s.Speak('{text}'); "
        "$s.Dispose()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True,
        capture_output=True,
    )


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("This SAPI bootstrap is Windows-only. See eval/README.md for alternatives.")
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in PHRASES.items():
        out_path = CLEAN_DIR / f"{name}.wav"
        synthesize(text, out_path)
        print(f"Wrote {out_path}")
    print(f"\nDone. {len(PHRASES)} clean phrases in {CLEAN_DIR}.")


if __name__ == "__main__":
    main()
