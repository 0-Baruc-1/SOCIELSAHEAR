# Evaluation harness

Objective, reference-based evaluation of the voice enhancement (Layer 2). It
mixes clean speech with noise at known SNRs, runs each enhancement condition,
and reports **STOI** and **PESQ** against the clean reference — hard numbers for
the pitch ("generic enhancement improves STOI from X to Y").

## Conditions

| # | Condition | Status |
|---|-----------|--------|
| 1 | Noisy baseline (raw) | runs today |
| 2 | Generic enhancement (denoiser `dns48`) | runs today |
| 3 | Personalized (audiogram-conditioned, fine-tuned on **AMD MI300X**) | **pending** — wired but skipped with a notice until the checkpoint exists |

Condition 3 activates automatically once a checkpoint is available: set
`SOCIELSA_PERSONALIZED_MODEL=/path/to/model.th` or drop it at
`models/personalized_dns48.th` (see `run_eval.personalized_model_path`).

## Metrics

- **STOI** (intelligibility, 0..1) — pure Python (`pystoi`), always on.
- **PESQ** (perceptual quality, ~-0.5..4.5) — C extension (`pesq`). It is wired
  but only computed when importable. On Windows without a compiler/wheel it is
  skipped with a clear notice; it builds on Linux (e.g. the MI300X box) or with
  MSVC Build Tools. Everything is computed at 16 kHz (PESQ wideband); inputs are
  resampled as needed.

Install into the backend venv (where the audio stack lives):

```
backend/.venv/Scripts/python -m pip install pystoi pesq scipy matplotlib
```

## Test data

Metrics are intrusive, so we need **clean reference speech** + **noise**.

### Clean speech — choose one
- **Drop real files**: put clean-voice WAVs in `eval/data/clean/`.
- **TTS stack**: synthesize Spanish phrases with the project TTS (Voicebox /
  Qwen3-TTS) into `eval/data/clean/`.
- **Windows SAPI bootstrap** (quick validation): `python -m eval.generate_clean_sapi`.

### Noise — choose one
- **Drop real ambient noise** WAVs in `eval/data/noise/` (e.g. DEMAND, freesound,
  a room recording).
- **Synthesized**: if the folder is empty, `make_dataset` generates controlled
  pink noise automatically.

The harness works with just a few files now and scales to more for the hackathon
by adding files to `clean/` and `noise/`.

## Run

```bash
# from the repo root, using the backend venv python
python -m eval.generate_clean_sapi     # optional: bootstrap clean speech (Windows)
python -m eval.make_dataset            # mix clean + noise at SNR 0/5/10 dB
python -m eval.run_eval --plot         # evaluate; prints a table, writes results/
```

Outputs: a table + pitch summary on stdout, plus `eval/results/metrics.{json,csv}`
and (with `--plot`) `eval/results/metrics.png`.
