# SOCIELSA Hear — backend (FastAPI + audio pipeline), CPU-only.
#
# Built to run on ANY machine without a GPU (the hackathon's eliminatory
# requirement). Every audio layer already falls back to CPU. GPU (AMD MI300X)
# is used only for the offline fine-tune, documented separately in the README.
#
# Build context is the REPO ROOT (the audio/ package lives there), so this image
# can COPY backend/, audio/, eval/ and data/.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

# System libraries: ffmpeg decodes .m4a/AAC uploads (Layers 2-3); libsndfile
# backs soundfile I/O.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) CPU-only PyTorch. NOT the cu128 nightly used locally on the RTX 5060 — the
#    dedicated CPU index gives small, portable wheels that run anywhere.
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2) Backend + audio-stack dependencies from PyPI (torch/denoiser/whisper are
#    installed separately, on purpose).
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

# 3) denoiser + whisper WITHOUT their deps (so they don't pull a different torch
#    over the CPU one above), plus the OpenAI SDK (used for Fireworks AI).
RUN pip install --no-deps denoiser==0.1.5 openai-whisper==20250625 \
    && pip install "openai==2.45.0"

# Application code. audio/ sits at the repo root; PYTHONPATH=/app makes
# `from audio.xxx import yyy` resolve inside the container.
COPY backend/ ./backend/
COPY audio/ ./audio/
COPY eval/ ./eval/
COPY data/ ./data/

EXPOSE 8000

# Weights (Whisper 'small', denoiser dns48) are downloaded on first use and
# cached under /root/.cache (mount a volume in compose to persist them).
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
