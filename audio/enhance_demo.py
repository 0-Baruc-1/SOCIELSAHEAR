"""End-to-end smoke test / demo for Layer 2 (voice enhancement).

Runs the full pipeline on a noisy sample and writes the enhanced audio so it can
be listened to:

    1. generic enhancement (denoiser only)
    2. personalized enhancement (denoiser + Layer-1 audiogram compensation)

To test on YOUR OWN voice, drop a recording at data/noisy_sample.<ext> (any of
.wav/.m4a/.mp3/.flac/.ogg — the Windows Sound Recorder saves .m4a, which is
supported via ffmpeg). If no such file exists, a SYNTHETIC placeholder is
generated at data/synthetic_sample.wav instead, so the script always runs.

Note: the synthetic placeholder is a harmonic tone, NOT speech; the denoiser is
trained on real voice and will turn a pure tone into a buzz. Use a real
recording to actually hear the enhancement.

Run from the repo root:

    python -m audio.enhance_demo
"""

import logging
import math
from pathlib import Path

import torch

from audio.audiogram_compensation import Ear, derive_hearing_profile, load_audiogram
from audio.voice_enhancement import enhance_audio, get_device, save_waveform

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Real user recording (reserved for you); the demo never overwrites these.
REAL_SAMPLE_CANDIDATES = [
    "noisy_sample.wav",
    "noisy_sample.m4a",
    "noisy_sample.mp3",
    "noisy_sample.flac",
    "noisy_sample.ogg",
]
# Synthetic fallback lives under its own name so it can never clobber a real one.
SYNTHETIC_SAMPLE = DATA_DIR / "synthetic_sample.wav"
ENHANCED_GENERIC = DATA_DIR / "enhanced_generic.wav"
ENHANCED_PERSONALIZED = DATA_DIR / "enhanced_personalized.wav"


def find_real_sample() -> Path | None:
    """Return the user's recording if present, else None."""
    for name in REAL_SAMPLE_CANDIDATES:
        candidate = DATA_DIR / name
        if candidate.exists():
            return candidate
    return None


def make_synthetic_noisy_sample(
    path: Path, sample_rate: int = 16000, duration_s: float = 4.0, snr_db: float = 5.0
) -> None:
    """Write a synthetic, voiced-like tone plus white noise as a placeholder.

    This is NOT real speech; it only guarantees the pipeline has something to
    process end-to-end. Replace with a real recording for a meaningful demo.
    """
    t = torch.arange(int(sample_rate * duration_s)) / sample_rate

    # Voiced-like signal: a fundamental with a few harmonics.
    f0 = 120.0
    clean = torch.zeros_like(t)
    for harmonic, amplitude in enumerate([1.0, 0.6, 0.4, 0.25, 0.15], start=1):
        clean += amplitude * torch.sin(2 * math.pi * f0 * harmonic * t)

    # Slow "syllable" amplitude envelope (~4 Hz).
    envelope = 0.5 * (1.0 + torch.sin(2 * math.pi * 4.0 * t))
    clean = clean * envelope
    clean = clean / clean.abs().max() * 0.7

    # Additive white noise scaled to the target SNR.
    noise = torch.randn_like(clean)
    signal_power = clean.pow(2).mean()
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    noise = noise * torch.sqrt(target_noise_power / noise.pow(2).mean())

    noisy = clean + noise
    noisy = noisy / noisy.abs().max() * 0.9
    save_waveform(path, noisy.unsqueeze(0), sample_rate)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    device = get_device()
    print(f"Device: {device}")

    source = find_real_sample()
    if source is not None:
        print(f"Using REAL recording:    {source}")
    else:
        if not SYNTHETIC_SAMPLE.exists():
            make_synthetic_noisy_sample(SYNTHETIC_SAMPLE)
        source = SYNTHETIC_SAMPLE
        print(f"No real recording found. Using SYNTHETIC placeholder: {source}")
        print("  (This is a tone, not speech - the denoiser will buzz on it.")
        print(f"   Drop a real recording at {DATA_DIR / 'noisy_sample.wav'} to hear enhancement.)")

    # 1) Generic enhancement (no audiogram).
    enhance_audio(source, ENHANCED_GENERIC)
    print(f"Enhanced (generic):      {ENHANCED_GENERIC}")

    # 2) Personalized enhancement: derive Layer-1 band gains from an audiogram
    #    and feed them into Layer 2 as a simple post-denoiser EQ.
    audiogram = load_audiogram(DATA_DIR / "audiogram_high_frequency_loss.json")
    profile = derive_hearing_profile(audiogram, Ear.RIGHT)
    band_gains = profile.gains()
    print(f"Audiogram band gains: {band_gains}")

    enhance_audio(source, ENHANCED_PERSONALIZED, band_gains=band_gains)
    print(f"Enhanced (personalized): {ENHANCED_PERSONALIZED}")

    print("\nDone. Listen to the three files above to compare.")


if __name__ == "__main__":
    main()
