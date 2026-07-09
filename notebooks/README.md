# Running `mi300x_finetune.ipynb` on AMD AI Notebooks

Practical guide for the **4-hour** MI300X session. Run cells **1 → 6 in order**;
each section below says what confirms a cell is OK before moving on.

---

## 0. Pre-flight (do this BEFORE starting the clock)

- [ ] **Repo ready** — either a **public git URL**, or the repo folder (or a zip)
      ready to upload.
- [ ] **Know how you'll load it**: the clone URL *or* the uploaded folder path.
- [ ] **GPU instance selected** — confirm the notebook runtime is the MI300X/GPU one.
- [ ] **Audiogram confirmed** — default is `data/audiogram_high_frequency_loss.json`
      (presbycusis). To use another, edit the path in **Cell 4**.
- [ ] *(optional)* decide run size: `N_TRAIN_PAIRS` / `N_TEST_PAIRS` (Cell 3) and
      `EPOCHS` (Cell 4).

---

## 1. Get the code onto the notebook

Pick ONE. Set the value **before running Cell 2** (in a scratch cell or the terminal),
or just edit `REPO_URL` / `REPO_DIR` inside Cell 2.

**Option A — git clone (public repo):**
```python
import os; os.environ["SOCIELSA_REPO_URL"] = "https://github.com/<you>/SocielSAHear.git"
```

**Option B — manual upload:** upload the folder (or a zip) via the Jupyter file
browser, then:
```python
import os; os.environ["SOCIELSA_REPO_DIR"] = "SocielSAHear"   # the uploaded folder
# if you uploaded a zip:  !unzip -q SocielSAHear.zip
```

---

## 2. Execution order + what "OK" looks like

| Cell | Confirms OK when you see… |
|---|---|
| **1 — Setup** | `torch: …`, `GPU available: True`, and a GPU name printed (no `SystemExit`). |
| **2 — Code** | `All modules imported OK from <path>`. |
| **3 — Dataset** | `train: N pairs / X speakers | test: M pairs / Y speakers` and no `AssertionError` (the speaker-disjoint check passed). Manifests written under `data_mi300x/`. |
| **4 — Fine-tune** | Per-epoch lines `epoch k/EPOCHS | train … | valid …`, a few `<- best`, ending `Done. best valid … -> …/models/personalized_dns48.th`. |
| **5 — Eval** | `metrics available: ['STOI', 'PESQ']` and a 3-row table (raw / generic / personalized) with STOI **and** PESQ. |
| **6 — Package** | `Wrote …/mi300x_results_*.zip` + a download link. |

Do not advance until the current cell shows its OK signal.

---

## 3. Final output

**Cell 6** writes `mi300x_results_<timestamp>.zip` in the repo root and shows a
`FileLink`. It contains:
- `personalized_dns48.th` — the fine-tuned checkpoint
- `metrics.json` / `metrics.csv` / `metrics.png` — the 3-condition comparison
- `training_log.json` — per-epoch losses
- `train_manifest.json` / `test_manifest.json` — the exact split used

**Download:** click the `FileLink`, or right-click the zip in the Jupyter file
browser → *Download*. Grab this **before the session ends** — the instance is wiped.

---

## 4. Troubleshooting (fast)

- **`pesq` fails to build** → not fatal. The harness auto-falls back to **STOI only**
  (PESQ shows `n/a`). Keep going; you still get the comparison.
- **Cell 1 stops: "No GPU visible"** → the runtime isn't the GPU instance. Fix the
  instance/runtime, **restart the kernel**, re-run Cell 1.
- **LibriSpeech download slow** → it's ~337 MB. Let it finish; the archive is
  **cached**, so re-running Cell 3 won't re-download. If you're tight on time, lower
  `N_TRAIN_PAIRS` / `N_TEST_PAIRS` and re-run Cell 3 (set `FORCE = True`).
- **CUDA out of memory (Cell 4)** → lower `BATCH_SIZE` (e.g. 4), re-run Cell 4.
- **Import errors (Cell 2)** → wrong `REPO_DIR` or partial upload. Fix the path /
  re-upload, re-run Cell 2.

---

## 5. Rescue plan (if you must cut the session short)

The **best checkpoint is saved continuously** to `models/personalized_dns48.th`
(rewritten every time validation improves), and a full copy is dumped every **5
epochs** to `data_mi300x/checkpoints/epoch_<k>.th`. So a usable model always exists.

If time is running out during **Cell 4**:
1. **Interrupt the kernel** (stop Cell 4). The best-so-far is already on disk.
2. Run **Cell 5** (evaluates whatever `models/personalized_dns48.th` currently holds).
3. Run **Cell 6** and **download the zip**.

Other levers:
- Short on time up front? Lower `EPOCHS` in Cell 4 (e.g. 10–15) before running it.
- Note: there's no mid-training *resume* — re-running Cell 4 restarts from the
  pre-trained `dns48`. The intermediate `epoch_<k>.th` files are backups you can
  evaluate/ship, not resume points.
