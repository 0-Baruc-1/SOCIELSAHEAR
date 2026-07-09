"""Build a small evaluation dataset: clean speech mixed with noise at several SNRs.

STOI/PESQ are intrusive metrics: they need the CLEAN reference signal. So we
start from clean speech, mix in noise at controlled SNRs, and keep a manifest
that maps every noisy mix back to its clean source (and SNR).

    clean/*.wav  +  noise/*.wav   ->   mixed/*.wav   +   manifest.json

Clean speech (see eval/README.md for details) — any of:
  - drop real clean-voice WAVs into eval/data/clean/, or
  - run  python -m eval.generate_clean_sapi   (Windows SAPI bootstrap), or
  - synthesize Spanish phrases with the project TTS stack (Voicebox / Qwen3-TTS).

Noise — either:
  - drop ambient-noise WAVs into eval/data/noise/ (e.g. DEMAND, freesound), or
  - let this script synthesize controlled pink noise if the folder is empty.

Run:  python -m eval.make_dataset            (uses SNRs 0, 5, 10 dB)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import METRIC_SAMPLE_RATE, load_mono_16k

EVAL_DIR = Path(__file__).resolve().parent
CLEAN_DIR = EVAL_DIR / "data" / "clean"
NOISE_DIR = EVAL_DIR / "data" / "noise"
MIXED_DIR = EVAL_DIR / "data" / "mixed"
MANIFEST = EVAL_DIR / "data" / "manifest.json"

DEFAULT_SNRS_DB = [0, 5, 10]


def generate_pink_noise(num_samples: int, seed: int = 0) -> np.ndarray:
    """Controlled pink (1/f) noise — a reasonable stand-in for ambient noise.

    Pink noise masks speech more realistically than flat white noise.
    """
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples)
    freqs[0] = freqs[1]  # avoid divide-by-zero at DC
    spectrum = spectrum / np.sqrt(freqs)
    pink = np.fft.irfft(spectrum, n=num_samples)
    pink = pink / (np.max(np.abs(pink)) + 1e-9)
    return pink.astype(np.float64)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise to the target SNR and add it to the clean signal."""
    # Tile / trim noise to the clean length.
    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / len(noise)))
        noise = np.tile(noise, reps)
    noise = noise[: len(clean)]

    power_clean = float(np.mean(clean**2)) + 1e-12
    power_noise = float(np.mean(noise**2)) + 1e-12
    target_noise_power = power_clean / (10 ** (snr_db / 10))
    noise = noise * np.sqrt(target_noise_power / power_noise)

    mixed = clean + noise
    peak = float(np.max(np.abs(mixed))) + 1e-12
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def load_clean_files() -> list[Path]:
    files = sorted(CLEAN_DIR.glob("*.wav")) + sorted(CLEAN_DIR.glob("*.m4a"))
    if not files:
        raise SystemExit(
            f"No clean speech found in {CLEAN_DIR}.\n"
            "Provide reference speech first (any one of):\n"
            "  - drop clean-voice WAVs into that folder, or\n"
            "  - run:  python -m eval.generate_clean_sapi   (Windows SAPI), or\n"
            "  - synthesize phrases with the TTS stack (Voicebox / Qwen3-TTS)."
        )
    return files


def load_or_make_noise() -> list[tuple[str, np.ndarray]]:
    files = sorted(NOISE_DIR.glob("*.wav"))
    if files:
        return [(f.stem, load_mono_16k(f)) for f in files]
    # No noise provided: synthesize controlled pink noise so the harness runs.
    print(f"No noise files in {NOISE_DIR}; synthesizing controlled pink noise.")
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    noise = generate_pink_noise(METRIC_SAMPLE_RATE * 6, seed=1)  # 6 s
    path = NOISE_DIR / "pink_noise.wav"
    sf.write(path, noise.astype(np.float32), METRIC_SAMPLE_RATE)
    return [("pink_noise", noise)]


def main(snrs_db: list[int] = DEFAULT_SNRS_DB) -> None:
    MIXED_DIR.mkdir(parents=True, exist_ok=True)
    clean_files = load_clean_files()
    noises = load_or_make_noise()

    manifest = []
    for clean_path in clean_files:
        clean = load_mono_16k(clean_path)
        # Save a 16 kHz copy of the clean reference so metrics compare like-for-like.
        clean_ref = MIXED_DIR / f"{clean_path.stem}_clean16k.wav"
        sf.write(clean_ref, clean.astype(np.float32), METRIC_SAMPLE_RATE)

        for snr_db in snrs_db:
            noise_name, noise = noises[len(manifest) % len(noises)]
            mixed = mix_at_snr(clean, noise, snr_db)
            mixed_path = MIXED_DIR / f"{clean_path.stem}_snr{snr_db}.wav"
            sf.write(mixed_path, mixed, METRIC_SAMPLE_RATE)
            manifest.append(
                {
                    "clean": str(clean_ref),
                    "noisy": str(mixed_path),
                    "noise": noise_name,
                    "snr_db": snr_db,
                }
            )

    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} noisy mixes from {len(clean_files)} clean file(s).")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
