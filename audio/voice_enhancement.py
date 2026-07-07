"""Layer 2: AI voice/noise enhancement (the core of SOCIELSA Hear).

A thin, clean wrapper around a PRE-TRAINED speech-enhancement model
(facebookresearch/denoiser, model ``dns48``). Interface: noisy audio in,
enhanced audio out.

    noisy waveform  ->  [ denoiser (dns48) ]  ->  [ optional per-band EQ ]  ->  enhanced

The optional per-band EQ is where Layer 1 plugs in: pass the audiogram-derived
band-gain vector (``profile.gains()``, a {frequency_hz: gain_db} dict) and a
simple equalizer applies that compensation AFTER denoising, as a first
approximation. The eventual, better approach is a personalized model fine-tuned
on the audiogram (see the TODO in ``enhance_waveform``); that fine-tune runs
later on the AMD MI300X, not here.

------------------------------------------------------------------------------
Hardware / install note (IMPORTANT)
------------------------------------------------------------------------------
This machine has an NVIDIA RTX 5060 (Blackwell, compute capability sm_120).
The standard PyTorch build raises a "sm_120 not supported" CUDA error on this
card. Install PyTorch + torchaudio from the NIGHTLY cu128 index:

    pip install --pre torch torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

Then install the denoiser package WITHOUT its deps, so it does not pull a
non-nightly torch over the one above:

    pip install --no-deps denoiser julius soundfile

The code below auto-detects CUDA and falls back to CPU cleanly when it is
unavailable, so it runs in both cases.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401  (reserved for future conditioning hooks)
import torchaudio
from denoiser import pretrained

logger = logging.getLogger(__name__)

# Module-level model cache, keyed by device string, so the (slow) model load and
# weight download happen only once per process.
_MODEL_CACHE: dict[str, torch.nn.Module] = {}


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the compute device, falling back to CPU when CUDA is unavailable.

    Never raises: if CUDA is missing (or disabled) the pipeline runs on CPU.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.info("Using CPU (CUDA not available).")
    return device


def load_denoiser_model(device: torch.device | None = None) -> torch.nn.Module:
    """Load the pre-trained dns48 denoiser once and cache it on ``device``."""
    if device is None:
        device = get_device()
    key = str(device)
    if key not in _MODEL_CACHE:
        logger.info("Loading pre-trained denoiser (dns48) on %s ...", key)
        model = pretrained.dns48()
        model.to(device)
        model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


# --- Audio I/O and conditioning helpers -----------------------------------


def _find_ffmpeg() -> str | None:
    """Locate an ffmpeg executable (PATH first, then the imageio-ffmpeg binary)."""
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_via_ffmpeg(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode a compressed file (e.g. .m4a/AAC) to float32 PCM via ffmpeg.

    Fallback for formats libsndfile cannot read. Preserves the source sample
    rate and channel count; the pipeline downmixes/resamples afterwards.
    """
    import os
    import subprocess
    import tempfile

    import soundfile as sf

    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            f"Cannot read '{Path(path).suffix}' audio: libsndfile does not support "
            "this format and ffmpeg was not found. Install ffmpeg (and put it on "
            "PATH) or convert the file to WAV/FLAC/MP3."
        )

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(path), "-f", "wav", tmp.name],
            check=True,
            capture_output=True,
        )
        data, sample_rate = sf.read(tmp.name, dtype="float32", always_2d=True)
    finally:
        os.unlink(tmp.name)
    return data, sample_rate


def load_waveform(path: str | Path) -> tuple[torch.Tensor, int]:
    """Load an audio file as a float32 tensor shaped (channels, time).

    Uses soundfile for WAV/FLAC/OGG/MP3 (portable on Windows without
    torchcodec), and falls back to ffmpeg for formats libsndfile cannot read
    (notably .m4a/AAC, the default output of the Windows Sound Recorder).
    torchaudio is used for the DSP steps below.
    """
    import soundfile as sf

    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        data, sample_rate = _decode_via_ffmpeg(path)

    # soundfile returns (frames, channels); transpose to (channels, time).
    waveform = torch.from_numpy(data.T).contiguous()
    return waveform, sample_rate


def save_waveform(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    """Save a (channels, time) float32 tensor to a WAV file via soundfile."""
    import soundfile as sf

    data = waveform.detach().cpu().numpy().T  # -> (frames, channels)
    sf.write(str(path), data, sample_rate)


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Collapse any number of channels to a single mono channel, shape (1, time)."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def resample(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Resample to ``target_sr`` using torchaudio (no-op if already matching)."""
    if orig_sr == target_sr:
        return waveform
    return torchaudio.functional.resample(waveform, orig_sr, target_sr)


def apply_band_gains(
    waveform: torch.Tensor,
    sample_rate: int,
    band_gains: dict[int, float],
    n_fft: int = 1024,
    hop_length: int = 256,
) -> torch.Tensor:
    """Apply a simple per-band equalizer (Layer 1 compensation).

    Interprets ``band_gains`` ({frequency_hz: gain_db}) as an EQ curve: the gain
    at each FFT bin is linearly interpolated between the given band centers (flat
    extrapolation past the ends), then applied to the STFT magnitude. This is a
    first approximation of audiogram compensation, applied AFTER denoising.

    Input/output shape: (channels, time).
    """
    device = waveform.device
    centers = sorted(band_gains.keys())
    gains_db = [band_gains[c] for c in centers]

    window = torch.hann_window(n_fft, device=device)
    spec = torch.stft(
        waveform, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )  # (channels, freq_bins, frames)

    bin_freqs = np.linspace(0.0, sample_rate / 2.0, spec.shape[-2])
    bin_gains_db = np.interp(bin_freqs, centers, gains_db)  # flat outside [min, max] center
    bin_gain_linear = torch.tensor(
        10.0 ** (bin_gains_db / 20.0), dtype=spec.real.dtype, device=device
    ).view(1, -1, 1)

    spec = spec * bin_gain_linear
    return torch.istft(
        spec, n_fft=n_fft, hop_length=hop_length, window=window, length=waveform.shape[-1]
    )


def prevent_clipping(waveform: torch.Tensor, peak: float = 0.99) -> torch.Tensor:
    """Scale down the waveform if it exceeds ``peak``, to avoid clipping on save."""
    max_abs = waveform.abs().max()
    if max_abs > peak:
        waveform = waveform * (peak / max_abs)
    return waveform


# --- Main enhancement interface -------------------------------------------


def enhance_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    band_gains: dict[int, float] | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, int]:
    """Enhance a noisy waveform. Returns (enhanced_waveform, output_sample_rate).

    Steps:
        1. Downmix to mono and resample to the model's rate (dns48 = 16 kHz).
        2. Run the pre-trained denoiser (generic voice/noise separation).
        3. If ``band_gains`` is given, apply Layer-1 compensation as a simple EQ.

    ``band_gains`` is exactly what Layer 1 produces via ``profile.gains()``:
    a {frequency_hz: gain_db} dict. When omitted, only generic enhancement runs.
    """
    model = load_denoiser_model(device)
    model_device = next(model.parameters()).device

    waveform = to_mono(waveform)
    waveform = resample(waveform, sample_rate, model.sample_rate)
    waveform = waveform.to(model_device)

    with torch.no_grad():
        # denoiser expects (batch, channels, time); mono -> (1, 1, T).
        enhanced = model(waveform.unsqueeze(0)).squeeze(0)  # -> (1, T)

    # TODO(personalization / MI300X): This post-hoc EQ is only a first
    # approximation of audiogram compensation. The real personalization is a
    # denoiser fine-tuned on the patient's audiogram (continue_pretrained=dns48),
    # trained later on the AMD MI300X. When that model exists, condition the
    # enhancement on the hearing profile HERE (e.g. select/load a personalized
    # model, or feed the band-gain vector as a conditioning input) instead of
    # applying the EQ below. Keep this generic path as the fallback.
    if band_gains:
        enhanced = apply_band_gains(enhanced, model.sample_rate, band_gains)

    enhanced = prevent_clipping(enhanced)
    return enhanced.cpu(), model.sample_rate


def enhance_audio(
    input_path: str | Path,
    output_path: str | Path,
    band_gains: dict[int, float] | None = None,
    device: torch.device | None = None,
) -> Path:
    """File-to-file convenience wrapper around ``enhance_waveform``.

    Loads ``input_path`` (any sample rate / channel count), enhances it, and
    writes the result to ``output_path``. Returns the output path.
    """
    waveform, sample_rate = load_waveform(input_path)
    enhanced, out_sr = enhance_waveform(waveform, sample_rate, band_gains, device)
    save_waveform(output_path, enhanced, out_sr)
    return Path(output_path)
