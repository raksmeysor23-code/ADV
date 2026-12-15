# Implementation Plan & Task Breakdown — Group 5 (FIE)

**Project:** Khmer Text-to-Speech Using a Pretrained Model and Fine-Tuning  
**Team Members:**
- **Taing Korngmeng** — Model Lead (Baseline MMS-TTS, Google Colab Fine-Tuning, Checkpoint Export)
- **Sroeun Bunnarith** — Data & Evaluation Lead (DDD Dataset Filtering, Preprocessing, CER & MOS Evaluation)
- **Sor Raksmey** — Application & DevOps Lead (Streamlit Web App, Dockerization, Integration & Testing)

> **Key Technical Findings Verified During Scaffolding:**
> 1. `facebook/mms-tts-khm` operates at **16,000 Hz** and uses **`is_uroman: false`** (`VitsTokenizer` processes Khmer script directly across a 74-character vocabulary, without `uroman` romanization).
> 2. `facebook/mms-tts-khm` is an inference-only checkpoint and omits VITS discriminator weights. Fine-tuning with `ylacombe/finetune-hf-vits` requires first running `convert_original_discriminator_checkpoint.py --language_code khm` (already configured in [finetune_mms_tts_khm.ipynb](colab/finetune_mms_tts_khm.ipynb)).
> 3. Streaming `KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate` (an ungated 60,000-row CC BY-SA 4.0 subset of the DDD Cambodia corpus) lets us select and clean one speaker's utterances without downloading the full dataset or waiting on gated approval.

---

## Milestone Roadmap

### Phase 1 — Environment Setup & Baseline Verification (Week 1)
**Goal:** Verify local Python/Docker environment and run baseline inference with `facebook/mms-tts-khm`.

| Task | Owner | Deliverable / Verification |
| --- | --- | --- |
| Install dependencies (`pip install -r requirements-dev.txt`) and run `python -m pytest -v` | All | All unit tests pass locally |
| Test baseline Model A on `"សួស្តីអ្នកទាំងអស់គ្នា។"` via Streamlit (`streamlit run app.py`) | Sor Raksmey | Audio plays and downloads cleanly |
| Generate baseline outputs on initial test sentences (`python -m src.evaluate --skip-asr`) | Taing Korngmeng | `eval_outputs/model_a_baseline/` WAVs + baseline inference timings saved |

**Done Criteria:** Baseline audio generated locally and `eval_outputs/comparison_report.md` produced for Model A.

---

### Phase 2 — Dataset Selection & Preprocessing (Week 2)
**Goal:** Build a clean single-speaker 16 kHz mono Khmer dataset split into train/validation/test.

| Task | Owner | Deliverable / Verification |
| --- | --- | --- |
| Inspect speakers in DDD Cambodia dataset (`python -m src.preprocess_dataset --inspect-speakers --scan-limit 10000`) | Sroeun Bunnarith | Identify top single speaker ID with sufficient duration (~150–300 clean utterances) |
| Run preprocessing (`python -m src.preprocess_dataset --speaker-id <ID> --max-samples 200 --output-dir data/processed`) | Sroeun Bunnarith | Clean 16 kHz mono WAVs, normalized transcripts, `train.csv` / `validation.csv` / `test.csv`, and `data/processed/hf_parquet/` |
| Spot-check 10–15 generated WAV/transcript pairs in `data/processed/metadata.csv` | Taing Korngmeng & Sroeun Bunnarith | Confirm audio-text alignment and absence of silence/noise |

**Done Criteria:** `data/processed/summary.json` confirms clean 80/10/10 split with zero corrupted or silent clips.

---

### Phase 3 — Fine-Tuning on Google Colab GPU (Week 3–4)
**Goal:** Fine-tune the VITS/MMS-TTS Khmer model on the single-speaker training split and export Model B.

| Task | Owner | Deliverable / Verification |
| --- | --- | --- |
| Open [colab/finetune_mms_tts_khm.ipynb](colab/finetune_mms_tts_khm.ipynb) on Colab GPU (T4/L4) | Taing Korngmeng | GPU verified via `nvidia-smi` |
| Convert MMS-TTS Khmer checkpoint with discriminator weights (`--language_code khm`) | Taing Korngmeng | `./mms-tts-khm-train` created |
| Upload `data/processed/hf_parquet/` (or stream directly in Colab) and run `run_vits_finetuning.py` | Taing Korngmeng | Training completes; TensorBoard losses & validation audio reviewed |
| Download `mms-tts-khm-finetuned.zip` and extract into `models/mms-tts-khm-finetuned/` | Taing Korngmeng & Sor Raksmey | `models/mms-tts-khm-finetuned/config.json` + model weights present |

**Done Criteria:** Model B loads locally in `KhmerTTSEngine` and generates intelligible speech for `"សួស្តីអ្នកទាំងអស់គ្នា។"`.

---

### Phase 4 — Evaluation & Comparison: Model A vs Model B (Week 5)
**Goal:** Quantitatively and qualitatively compare original vs fine-tuned models on held-out `test.csv` sentences.

| Task | Owner | Deliverable / Verification |
| --- | --- | --- |
| Run full evaluation (`python -m src.evaluate --model-b models/mms-tts-khm-finetuned --test-csv data/processed/test.csv`) | Sroeun Bunnarith | `comparison_report.md` with Avg Inference Time, RTF, and Khmer ASR CER |
| Share blinded `eval_outputs/mos_listening_sheet.csv` + audio clips with 3–5 native Khmer listeners | All (coordinated by Sroeun Bunnarith) | Completed MOS ratings (1–5) for naturalness, pronunciation, and clarity |
| Aggregate blind MOS scores (`python -m src.evaluate --score-mos <filled.csv> --answer-key eval_outputs/mos_answer_key.json`) | Sroeun Bunnarith | Mean ± SD MOS scores for Model A vs Model B |

**Done Criteria:** Completed comparison table covering CER, MOS, human listening notes, and inference latency.

---

### Phase 5 — Streamlit App & Docker Deployment (Week 6)
**Goal:** Package the complete app with both models into a reproducible Docker container.

| Task | Owner | Deliverable / Verification |
| --- | --- | --- |
| Verify Model A, Model B, and Side-by-Side Comparison modes in `app.py` | Sor Raksmey | All modes synthesize, play, and download `.wav` files cleanly |
| Build and run Docker container (`docker compose up --build`) | Sor Raksmey | App accessible at `http://localhost:8501` with mounted `./models` |
| End-to-end QA check across sample and unseen Khmer sentences | All | No runtime errors; clean demo ready |

**Done Criteria:** Container builds cleanly, passes healthcheck, and serves Model A + Model B at `localhost:8501`.

---

### Phase 6 — Final Report & Presentation (Week 7)
| Task | Owner | Deliverable |
| --- | --- | --- |
| Document preprocessing stats, training curve, CER, MOS, and latency results | Sroeun Bunnarith & Taing Korngmeng | Final report results & analysis sections |
| Prepare live Streamlit/Docker demo and architecture slides | Sor Raksmey | Demo recording / live presentation slides |
