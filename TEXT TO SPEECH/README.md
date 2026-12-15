# Khmer Text-to-Speech Using Pretrained MMS-TTS & Fine-Tuning

**Group 5, FIE** — Taing Korngmeng, Sroeun Bunnarith, Sor Raksmey

A complete end-to-end Khmer Text-to-Speech (TTS) project built around Meta's **`facebook/mms-tts-khm`** (VITS architecture), single-speaker fine-tuning on the **DDD Cambodia Khmer Speech Dataset**, objective/subjective evaluation (**CER**, **Inference Time / RTF**, **Blind MOS**), and a **Dockerized Streamlit web application**.

---

## Project Structure

```text
.
├── app.py                              # Streamlit web UI (Model A, Model B, Side-by-Side)
├── Dockerfile                          # Production container image for the Streamlit app
├── docker-compose.yml                  # Mounts ./models and caches Hugging Face weights
├── requirements.txt                    # Lean inference + Streamlit dependencies
├── requirements-dev.txt                # Preprocessing, evaluation, and testing dependencies
├── IMPLEMENTATION_PLAN.md              # Phase-by-phase plan and team task breakdown
├── colab/
│   ├── finetune_mms_tts_khm.ipynb      # Google Colab GPU fine-tuning notebook
│   └── finetune_khm_config.json        # VITS/MMS fine-tuning hyperparameters
├── src/
│   ├── config.py                       # Model IDs, sample rate (16 kHz), sample sentences
│   ├── text_utils.py                   # Khmer NFC normalization, zero-width space & vocab checks
│   ├── tts_engine.py                   # VitsModel inference wrapper & WAV serialization
│   ├── preprocess_dataset.py           # DDD dataset streaming, speaker filtering & cleaning
│   └── evaluate.py                     # Model A vs Model B CER, latency, and blind MOS tools
└── tests/
    ├── test_text_utils.py
    └── test_tts_and_eval.py
```

---

## Quickstart: Run on Your Laptop (No Training Required)

You do **not** need to preprocess datasets or retrain the model on Google Colab to use this app on your laptop.

### 1. Prerequisites
Choose **one** of the two ways to run the app:
- **Option A — Python (Recommended for laptops):** Git and Python **3.10 or 3.11+**
- **Option B — Docker:** Git and [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Docker Compose)

> **Note:** An internet connection is only needed the **first time** you use Model A (`facebook/mms-tts-khm`) if you don't already have a local copy in `models/mms-tts-khm-baseline/`. Once cached or placed locally, the app runs completely offline.

### 2. Clone the Repository
```bash
git clone https://github.com/Korngmeng-Taing/text-to-speech.git
cd text-to-speech
```

### 3. Model Files (No Colab Training Needed)
Because model weights are large, the `models/` folder is excluded from Git:

- **Model A (Original Pretrained — `facebook/mms-tts-khm`):** Works out of the box. If `models/mms-tts-khm-baseline/` is not present, the app automatically downloads and caches `facebook/mms-tts-khm` from Hugging Face on first use. (If a teammate shared `mms-tts-khm-baseline/`, place it at `models/mms-tts-khm-baseline/` for instant offline startup.)
- **Model B (Fine-Tuned Model — Optional):** If you received the already fine-tuned checkpoint (e.g., from Google Drive or a teammate), extract it directly into `models/mms-tts-khm-finetuned/`:

```text
text-to-speech/
└── models/
    └── mms-tts-khm-finetuned/
        ├── config.json
        ├── model.safetensors        # (or pytorch_model.bin)
        ├── tokenizer_config.json
        ├── special_tokens_map.json
        └── vocab.json
```

> **Tip:** Ensure `config.json` and `model.safetensors` sit directly inside `models/mms-tts-khm-finetuned/` (not nested in an extra subfolder). If Model B is hosted on Hugging Face, you can also paste its repo ID into the **Fine-tuned Model Path or HF Repo ID** box in the sidebar.

### 4. Start the Web App

#### Option A: Using Python (Local Virtual Environment)
Only `requirements.txt` is needed to run the app (you do not need `requirements-dev.txt`).

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
*(If PowerShell blocks script activation, run `.venv\Scripts\python.exe -m streamlit run app.py` directly.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open your browser to **http://localhost:8501**.

#### Option B: Using Docker (No Python Setup Needed)
```bash
docker compose up --build
```
Then open **http://localhost:8501**. The `./models` folder is volume-mounted into `/app/models`, so adding or updating `models/mms-tts-khm-finetuned` does not require rebuilding the image, and Hugging Face downloads persist in the `hf_cache` volume.

### 5. Using the App & Python API
1. In the **🔊 Synthesize & Compare** tab, pick **Model A: Original Pretrained**, **Model B: Fine-Tuned**, or **Compare Model A vs Model B** in the left sidebar.
2. *(Optional)* Adjust **Speaking Rate**, **Voice Expressiveness (`noise_scale`)**, **Duration Variance**, punctuation stripping, sentence splitting (`។`), and **Random Seed**.
3. Click a **Sample 1–4** button or enter Khmer text, then click **🔊 Generate Speech** to listen or download the 16 kHz `.wav` file.

**Using directly in Python (without the web UI):**
```python
from src.config import BASE_MODEL_ID, DEFAULT_FINETUNED_MODEL_DIR
from src.tts_engine import KhmerTTSEngine, is_valid_model_dir, save_wav

model_source = (
    DEFAULT_FINETUNED_MODEL_DIR
    if is_valid_model_dir(DEFAULT_FINETUNED_MODEL_DIR)
    else BASE_MODEL_ID
)
engine = KhmerTTSEngine(model_source)
result = engine.synthesize("សួស្តីអ្នកទាំងអស់គ្នា។")
save_wav(result.waveform, result.sampling_rate, "output.wav")
```

### 6. Troubleshooting
- **"Model B is not available" / missing `config.json` or weights:** Confirm `models/mms-tts-khm-finetuned/config.json` and `model.safetensors` (or `pytorch_model.bin`) are directly inside that folder, or switch the sidebar to **Model A: Original Pretrained**.
- **First generation takes ~10–30s:** The first run downloads/loads weights into memory; subsequent generations are cached and much faster.
- **Out-of-vocabulary character warning:** Expand **Text Normalization Preview** in the UI to check for unsupported numbers, Latin letters, or symbols.

---

## Developer & Training Workflow (Optional)

Only needed if you want to prepare data, fine-tune Model B from scratch on Google Colab, or run automated evaluation and tests.

### 1. Local Dev Environment & Tests
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -v
```

### 2. Inspect & Prepare Single-Speaker Dataset (DDD Cambodia)
By default, this project uses the **ungated** CC BY-SA 4.0 DDD Cambodia subset [`KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate`](https://huggingface.co/datasets/KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate) (60,000 rows; no approval or Hugging Face login required — remember to attribute Digital Divide Data Cambodia in reports).

*(If you switch `--dataset-id` to the gated `Digital-Divide-Data/khmer-speech-dataset`, accept its terms on Hugging Face and run `hf auth login` first.)*

Stream speaker IDs without downloading the full 727-hour corpus:
```bash
python -m src.preprocess_dataset --inspect-speakers --scan-limit 10000
```

*(You can also preprocess local audio clips via `--local-metadata path/to/metadata.csv`.)*

Extract, convert to 16 kHz mono WAV, clean transcripts, and split (80/10/10) for your chosen speaker:
```bash
python -m src.preprocess_dataset --speaker-id <SPEAKER_ID> --max-samples 200 --output-dir data/processed
```
This produces `data/processed/train.csv`, `validation.csv`, `test.csv`, `hf_dataset/`, and `hf_parquet/` (ready to upload to Google Colab).

### 3. Fine-Tune on Google Colab GPU
Open [colab/finetune_mms_tts_khm.ipynb](colab/finetune_mms_tts_khm.ipynb) in Google Colab with a GPU runtime (T4/L4).  
The notebook:
1. Installs `ylacombe/finetune-hf-vits` and compiles `monotonic_align`.
2. Converts `facebook/mms-tts-khm` with discriminator weights via `convert_original_discriminator_checkpoint.py --language_code khm`.
3. Fine-tunes on your single-speaker dataset and exports `mms-tts-khm-finetuned.zip`.

Extract the downloaded fine-tuned checkpoint into:
```text
models/mms-tts-khm-finetuned/
```

### 4. Evaluate & Compare (Model A vs Model B)
Run inference latency + Khmer ASR Character Error Rate (CER) + blind MOS sheet generation on the held-out test split:
```bash
python -m src.evaluate \
  --model-a facebook/mms-tts-khm \
  --model-b models/mms-tts-khm-finetuned \
  --test-csv data/processed/test.csv \
  --output-dir eval_outputs
```
After Khmer speakers fill in ratings (1–5) in `eval_outputs/mos_listening_sheet.csv`, compute final MOS scores:
```bash
python -m src.evaluate \
  --score-mos eval_outputs/mos_listening_sheet.csv \
  --answer-key eval_outputs/mos_answer_key.json
```
