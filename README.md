# SOCIELSA Hear

**Personalized hearing assistance** — a clinical tool for the **SOCIELSA** audiology
ecosystem (Jorge's practice), built for the **AMD Developer Hackathon — ACT II**.

It uses the patient's **audiogram** to personalize speech, in three layers:

1. **Audiogram compensation** — deterministic, prescription-style gain per frequency.
2. **Voice/noise enhancement** — a pre-trained denoiser (`dns48`), optionally
   personalized by the audiogram (fine-tuned on an AMD MI300X — see below).
3. **Keyword spotting + transcription** — define words as text; the app transcribes
   the audio (Whisper) and highlights them with timestamps. Works in Spanish.

Plus **automatic clinical report drafts** (Gemma via Fireworks AI) and an
**audiogram photo digitizer** that runs entirely in the browser (ONNX).

> **Clinical note:** SOCIELSA Hear is an **assistant, not a diagnostic tool**. Every
> output — profile, enhancement, report — is a draft the **audiologist validates
> and signs**. Never autonomous diagnosis.

The whole app runs **on CPU** in Docker, so it works on any machine with no GPU and
no special setup — that is what these instructions deliver.

---

## Prerequisites

- **Docker** (20.10+)
- **Docker Compose** (v2; bundled with modern Docker Desktop / `docker compose`)
- Internet access on first run (to download model weights — see the note below)

That's it. No Python, Node, or GPU required on the host.

---

## Setup (3 steps)

```bash
# 1) Clone the repo into a fresh folder
git clone <your-repo-url> SocielSAHear
cd SocielSAHear

# 2) (Optional) configure the clinical-report feature. Skip this and everything
#    else still works; only POST /report is disabled (returns a clear 503).
#    Create a .env file at the repo root:
#      FIREWORKS_API_KEY=your_fireworks_key
#      FIREWORKS_MODEL=accounts/fireworks/models/gpt-oss-120b   # or your Gemma deployment

# 3) Build and run
docker compose up --build
```

Then open **http://localhost:8080**.

The backend API is at **http://localhost:8000** (`/docs` for the OpenAPI UI).

> **First-run downloads:** the first time you use enhancement/transcription, the
> backend downloads model weights — Whisper `small` (~240 MB) and the denoiser
> `dns48` (~70 MB) — and caches them in the `model_cache` volume. Later runs are
> instant. Enhancement/transcription is slower on CPU than GPU, but it runs.

To stop: `Ctrl+C`, then `docker compose down`.

---

## Using the app

Open **http://localhost:8080**. Three sections, each independent:

1. **Audiogram** — pick a preset, upload an audiogram JSON, or **digitize a photo**
   (upload OD + OI images; review/correct the detected thresholds). Click **Analyze
   audiogram** to see the hearing profile (threshold + derived gain per band). From
   here you can also **Generate Clinical Report** (needs a Fireworks key).
2. **Voice enhancement** — upload audio (`wav`/`m4a`/`mp3`), click **Enhance**, and
   compare **Before/After** (waveforms + players). Toggle *Personalize by audiogram*
   to condition on the profile from Section 1.
3. **Keywords & transcription** — upload audio, add keywords, and get a highlighted
   transcript with timestamped detections. Toggle *Enhance first* to transcribe the
   denoised audio.

---

## Environment variables

| Name | Description | Default | Required |
|---|---|---|---|
| `FIREWORKS_API_KEY` | Fireworks AI key for the clinical report (`POST /report`). Without it, `/report` returns 503; the rest works. | *(empty)* | Optional |
| `FIREWORKS_MODEL` | Chat model for the report (OpenAI-compatible id on Fireworks). | `accounts/fireworks/models/gemma-4-26b-a4b-it` | Optional |
| `VITE_API_URL` | Backend URL the browser calls (baked into the frontend at build time). | `http://localhost:8000` | Optional |

Set optional variables in a `.env` file at the repo root (git-ignored) or in your
shell before `docker compose up`.

> **Note on the report model:** if the default Gemma model is not deployed on your
> Fireworks account, `/report` returns a clear error. Set `FIREWORKS_MODEL` to a
> model your account can access (e.g. `accounts/fireworks/models/gpt-oss-120b`).

---

## Personalized (AMD-fine-tuned) model — optional

The audiogram-personalized checkpoint `models/personalized_dns48.th` (~72 MB) is
**not** baked into the image (it is large and git-ignored). The app works without
it: enhancement uses the generic `dns48`.

To use a fine-tuned checkpoint, place it at `./models/personalized_dns48.th` and
mount it by uncommenting the `./models:/app/models:ro` line under `backend.volumes`
in `docker-compose.yml`, then `docker compose up` again.

---

## AMD Hardware Usage

The project's differentiator — an **audiogram-conditioned** denoiser — is fine-tuned
on an **AMD MI300X** GPU (AMD AI Notebooks, **ROCm 7.2 + PyTorch 2.9**). Approach A:
the training loss weights the multi-resolution STFT magnitude term per frequency
band from the patient's audiogram, so the model prioritizes fidelity where the
patient still hears usefully.

- **Notebook:** [`notebooks/mi300x_finetune.ipynb`](notebooks/mi300x_finetune.ipynb)
  (with [`notebooks/README.md`](notebooks/README.md)) — dataset with an honest
  speaker-disjoint train/test split, the fine-tune, and evaluation.
- **Result (held-out test):** the personalized model reached **STOI 0.953** and
  **PESQ 2.883**, improving on the generic denoiser. See the metrics in
  [`eval/results/`](eval/results/) (`metrics.json` / `metrics.csv` / `metrics.png`).
- The evaluation harness ([`eval/run_eval.py`](eval/run_eval.py)) compares three
  conditions — raw, generic (`dns48`), and personalized.

The Docker image itself is **CPU-only** on purpose; the AMD GPU is used for the
offline fine-tune, and the resulting checkpoint plugs into the same inference path.

---

## Architecture

- **Backend** — FastAPI ([`backend/`](backend/)) exposing `/audiogram`, `/enhance`,
  `/transcribe`, `/keywords`, `/report`; the audio pipeline lives in
  [`audio/`](audio/). Runs on CPU (automatic fallback in every layer).
- **Frontend** — React + Vite ([`frontend/`](frontend/)), served by nginx. The
  audiogram photo digitizer runs client-side with onnxruntime-web.
- **Eval** — [`eval/`](eval/): objective STOI/PESQ harness.
- **Personalization** — [`audio/personalization/`](audio/personalization/): the
  audiogram-weighted loss, dataset, and fine-tune loop.
