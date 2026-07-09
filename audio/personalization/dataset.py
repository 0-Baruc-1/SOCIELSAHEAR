"""Dataset for personalized denoiser fine-tuning (local, RTX 5060).

A self-contained torch ``Dataset`` of (noisy, clean) audio pairs. It deliberately
does NOT use ``denoiser.data.NoisyCleanSet`` / ``denoiser.audio.Audioset``: those
rely on old torchaudio APIs (``torchaudio.info``, ``get_audio_backend``,
``torchaudio.load(frame_offset=...)``) that the cu128 nightly no longer supports.

Instead it uses ``soundfile`` for I/O, reusing ``load_waveform`` / ``to_mono`` /
``resample`` from ``audio/voice_enhancement.py`` (no duplicated logic). It mirrors
Audioset's fixed-length chunking so it is a drop-in for the training loop.

Segment layout (like Audioset):
  - Each file is cut into fixed-length windows of ``length`` samples with ``stride``.
  - A clip shorter than ``length`` yields ONE zero-padded window when ``pad=True``
    (default) or is DISCARDED when ``pad=False``. The tail window of a longer clip
    is likewise zero-padded to ``length`` when ``pad=True``.
  - clean and noisy of a pair share the exact same offsets, so they stay aligned.

I/O fast path: 16 kHz files are read partially via ``soundfile`` (start/frames),
so large corpora are not held in RAM. Files needing a resample (or that soundfile
cannot probe, e.g. .m4a) are loaded/resampled in full once and cached.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audio.voice_enhancement import load_waveform, resample, to_mono

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_SEGMENT_SECONDS = 4.0  # 4 s @ 16 kHz = 64000 samples


class NoisyCleanDataset(Dataset):
    """Serves aligned (noisy, clean) fixed-length segments as float32 tensors.

    Each item is a tuple ``(noisy, clean)`` of shape ``(1, length)`` (mono). A
    ``DataLoader`` stacks them into ``(batch, 1, length)``, which is exactly what
    the Demucs denoiser expects.
    """

    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        length: int | None = int(DEFAULT_SEGMENT_SECONDS * DEFAULT_SAMPLE_RATE),
        stride: int | None = None,
        pad: bool = True,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ):
        """:param pairs: list of ``(clean_path, noisy_path)``."""
        self.pairs = [(str(clean), str(noisy)) for clean, noisy in pairs]
        self.length = length
        self.stride = stride if stride is not None else length
        self.pad = pad
        self.sample_rate = sample_rate

        self._full_cache: dict[str, torch.Tensor] = {}
        self._use_full: dict[str, bool] = {}

        # Per-pair segment count from the (16 kHz) length. Use the min of clean and
        # noisy lengths so the shared offsets never run past either file.
        self.num_examples: list[int] = []
        for clean_path, noisy_path in self.pairs:
            usable = min(self._resampled_length(clean_path), self._resampled_length(noisy_path))
            self.num_examples.append(self._segment_count(usable))

    # --- length / I/O helpers ---------------------------------------------

    def _resampled_length(self, path: str) -> int:
        """Length in samples after conversion to the target rate (no full load for
        16 kHz files: just probes the header)."""
        try:
            info = sf.info(path)
            if info.samplerate == self.sample_rate:
                self._use_full[path] = False
                return info.frames
            self._use_full[path] = True
            return round(info.frames * self.sample_rate / info.samplerate)
        except Exception:
            # soundfile could not probe it (e.g. .m4a) -> load/resample in full.
            self._use_full[path] = True
            return self._full_waveform(path).shape[-1]

    def _full_waveform(self, path: str) -> torch.Tensor:
        """Full mono 16 kHz waveform (1, T), cached. Reuses the Layer-2 loaders."""
        cached = self._full_cache.get(path)
        if cached is not None:
            return cached
        waveform, sr = load_waveform(path)
        waveform = to_mono(waveform)
        waveform = resample(waveform, sr, self.sample_rate)
        waveform = waveform.contiguous().float()
        self._full_cache[path] = waveform
        return waveform

    def _segment_count(self, file_length: int) -> int:
        length, stride = self.length, self.stride
        if length is None:
            return 1
        if file_length < length:
            return 1 if self.pad else 0
        if self.pad:
            return math.ceil((file_length - length) / stride) + 1
        return (file_length - length) // stride + 1

    def _segment(self, path: str, offset: int) -> torch.Tensor:
        """Return the (1, length) mono window starting at ``offset`` (zero-padded)."""
        if self._use_full.get(path, True):
            window = self._full_waveform(path)[:, offset : offset + self.length]
        else:
            # 16 kHz: read only the needed frames from disk.
            data, _ = sf.read(path, start=offset, frames=self.length, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                window = torch.zeros(1, 0)
            else:
                window = torch.from_numpy(data.mean(axis=1)).unsqueeze(0)  # (1, frames)

        if window.shape[-1] < self.length:
            window = F.pad(window, (0, self.length - window.shape[-1]))
        return window.contiguous().float()

    # --- Dataset protocol --------------------------------------------------

    def __len__(self) -> int:
        return sum(self.num_examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        for (clean_path, noisy_path), examples in zip(self.pairs, self.num_examples):
            if index >= examples:
                index -= examples
                continue
            offset = self.stride * index
            noisy = self._segment(noisy_path, offset)
            clean = self._segment(clean_path, offset)
            return noisy, clean
        raise IndexError(f"index {index} out of range for {len(self)} segments")

    # --- Constructors ------------------------------------------------------

    @classmethod
    def from_manifest(cls, manifest_path: str | Path, **kwargs) -> "NoisyCleanDataset":
        """Build from an eval/make_dataset.py manifest.json (list of {clean, noisy})."""
        entries = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        pairs = [(e["clean"], e["noisy"]) for e in entries]
        return cls(pairs, **kwargs)

    @classmethod
    def from_folders(
        cls, clean_dir: str | Path, noisy_dir: str | Path, ext: str = "*.wav", **kwargs
    ) -> "NoisyCleanDataset":
        """Build from parallel clean/ and noisy/ folders, matched by sorted name."""
        clean = sorted(Path(clean_dir).glob(ext))
        noisy = sorted(Path(noisy_dir).glob(ext))
        if len(clean) != len(noisy):
            raise ValueError(f"clean ({len(clean)}) and noisy ({len(noisy)}) counts differ")
        return cls(list(zip(clean, noisy)), **kwargs)
