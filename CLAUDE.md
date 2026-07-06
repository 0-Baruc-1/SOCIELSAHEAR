# CLAUDE.md — SOCIELSA Hear

> Read this file at the start of every task. It is the source of truth for project
> context, scope, and conventions. Keep it updated as decisions are made.

## Project

**SOCIELSA Hear** — a web app for **personalized hearing assistance**.

It is a **tool for the clinical ecosystem of SOCIELSA** (Jorge's audiology practice),
**not** a mass-market consumer product. There is a real client. It must be useful
**even if it does not win** the hackathon.

**Event:** AMD Developer Hackathon — ACT II.

## Core Idea

Use the patient's **audiogram** (which SOCIELSA already digitizes) to personalize
**voice enhancement** according to their specific hearing loss. Three layers:

1. **Audiogram compensation** — *deterministic*, prescription-style (NAL-NL2 /
   half-gain). Amplifies the lost frequencies. **This is NOT AI.**
2. **Voice/noise enhancement** — *AI, THE CORE*. Separates voice from noise using a
   pre-trained model. Use **facebookresearch/denoiser** (model **dns48**),
   fine-tuneable with `continue_pretrained=dns48`. Conditioned on the audiogram.
3. **Keyword spotting** — the user defines words by **text**, and the system
   detects/highlights them. Implemented via **Whisper small** (or **faster-whisper**):
   transcribe and search for the words. Works in Spanish and gives visual
   transcription as a bonus.

## Positioning

- It is an **assistant**, not a real-time replacement for a hearing aid.
- Latency does **not** compete with direct sound. Value is in: reviewing clean audio,
  word alerts, and visual support.
- **Never autonomous diagnosis.** Always framed as "assistance"; the audiologist validates.

## Differentiator (the moat)

Not personalization itself (that already exists: HeardThat, etc.). The moat is
**integration with SOCIELSA's clinical ecosystem + a LatAm / Spanish focus.**

## Stack

- **Frontend:** React / Vite / TypeScript
- **Backend:** FastAPI
- **Audio pipeline:** Python
- Must run **locally**, and finally be **containerized with Docker** and runnable from
  the README.

## Language Rules (IMPORTANT)

- **Code in English ALWAYS**: variable, function, and class names (`enhance_audio`,
  `hearing_profile`, etc.). **Never in Spanish.**
- **Docstrings, key comments, README, and anything the jury evaluates: in English.**
- Communication with the user may be in Spanish, but **the artifact is in English.**

## Constraints

- **Patient data:** ONLY anonymized or synthetic audiograms. Never real identifiable data.
- **Do not over-engineer.** Functional skeleton first, polish later.
- The **personalized fine-tune** runs later on an **AMD MI300X GPU** (not now). Leave the
  interface prepared but **mocked**.
- **Local GPU:** RTX 5060 (Blackwell). Requires **PyTorch nightly cu128**. A model error
  mentioning `sm_120` is due to this, not the model.
