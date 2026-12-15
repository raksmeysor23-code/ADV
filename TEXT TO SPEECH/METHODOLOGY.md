# Project Methodology (Simple Guide: What / Why / How)

This guide explains how our **Khmer Text-to-Speech (TTS)** project works from start to finish in plain, simple language.

At the center of the project, we compare two voices:
- **Model A (Original Pretrained):** Meta’s ready-made Khmer voice model (**`facebook/mms-tts-khm`**).
- **Model B (Fine-Tuned):** The same pretrained model trained further on one real Cambodian speaker’s voice so it sounds more natural and consistent.

```
[Khmer Speech Dataset] ──► [1. Pick 1 Clean Speaker] ──► [Train / Val / Test]
                                                               │
[Your Khmer Text] ──► [2. Clean Text & Numbers]               ▼
                           │                     [3. Fine-Tune facebook/mms-tts-khm]
                           ▼                                   │
                  [4. Speak Sentence by Sentence] ◄────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
  [5. Web App (Docker UI)]    [6. Check Speed, CER & Human MOS]
```

---

## 1. Pretrained Model (`facebook/mms-tts-khm`)

### What
- We start from **`facebook/mms-tts-khm`**, an open-source Khmer Text-to-Speech model made by Meta (~46.7 million parameters, **16,000 Hz** audio).
- It uses an architecture called **VITS**, which turns Khmer letters directly into audio in one step.

### Why
- Training a speech model from scratch takes thousands of hours of studio recordings and expensive GPUs.
- **`facebook/mms-tts-khm`** already understands Khmer letters and basic pronunciation, so fine-tuning it saves time and needs far less data.
- **Why full fine-tuning instead of LoRA?** LoRA is mainly built for large language models (LLMs). VITS is small (~46.7M weights) and relies on sound-shaping layers and a discriminator judge working together, so updating the whole model gives cleaner voice adaptation.

### How
1. Download the pretrained model **`facebook/mms-tts-khm`**.
2. Add its matching training helper weights (**`D_100000.pth`**, 561 MB) using `convert_original_discriminator_checkpoint.py` (because the public model removes the discriminator judge by default).
3. Train both the voice generator and the discriminator judge together on Colab’s **Tesla T4 GPU** (in FP16 fast mode).

---

## 2. Preparing the Khmer Speech Dataset (`src/preprocess_dataset.py`)

### What
- We take real Khmer speech recordings and transcripts from the public Hugging Face dataset **`KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate`** (60,000 audio rows).
- We filter those rows down to clean recordings from **one single speaker** (`f-adt1-0002` in our first 200-clip test run; `f-adt2-0002` in our larger 1,000-clip run).

### Why
- `facebook/mms-tts-khm` only supports **one voice at a time** (`num_speakers = 1`). If we mix many different voices, the model gets confused and sounds blurry.
- Real datasets sometimes contain broken audio, dead silence, very long recordings, or messy text. Cleaning bad clips prevents the model from learning bad habits.

### How
Every audio clip must pass these quality checks before training:
1. **Pick the top speaker:** Count who speaks the most in the dataset and keep only that speaker.
2. **Standardize sound format:** Convert stereo to **mono** and resample audio to **16,000 Hz** (`TARGET_SAMPLE_RATE = 16000`).
3. **Length check:** Keep only clips between **1.0 and 15.0 seconds** (too short lacks context; too long crashes Colab GPU memory).
4. **Loudness check:** Reject near-silent recordings quieter than **`-45.0 dBFS`** (`compute_rms_db`).
5. **Text check:** Clean the Khmer transcript and reject samples with invalid/missing text (`< 2` characters or more than `2` unknown characters).
6. **Split into 3 groups (`seed = 42`):**
   - **80% Train** (e.g., 800 clips) — used to teach the model.
   - **10% Validation** (e.g., 100 clips) — checked during training to track progress.
   - **10% Test** (e.g., 100 clips saved to `test.csv`) — held back for fair final testing.

---

## 3. Cleaning Khmer Text & Converting Numbers (`src/text_utils.py`)

### What
- Before either training or speaking, [`clean_khmer_text`](file:///D:/text%20to%20speech/src/text_utils.py) cleans Khmer text and turns written numbers into spoken Khmer words.
- For long paragraphs, [`split_khmer_sentences`](file:///D:/text%20to%20speech/src/text_utils.py) breaks text into smaller sentence chunks.

### Why
- **`facebook/mms-tts-khm` only knows 74 characters** (`MMS_KHM_VOCAB_CHARS`): Khmer letters, vowels, subscript/diacritic marks, space `" "`, `"-"`, `"1"`, `"_"`, and `"q"`.
- It **does NOT know** Khmer numbers (`០–៩`), normal numbers (`0, 2–9`), or punctuation (`។`, `៕`, `,`, `?`). If you feed `៤៥` or `។` straight to the model, it sees `<unk>` (unknown) and skips words or makes noise.
- Khmer digital writing also uses invisible **zero-width spaces (`\u200b`)** between words. Converting those into normal spaces helps the model pause naturally between words.
- Very long paragraphs fed all at once cause VITS to rush or lose track of timing.

### How
1. **Fix Unicode order (`NFC`):** Makes sure Khmer vowels and consonants are stored in a consistent order.
2. **Make word breaks visible:** Turns invisible `\u200b` spaces into normal spaces `" "`, and removes other invisible control marks (`\ufeff`, `\u200c`, `\u200d`, `\u00ad`).
3. **Turn numbers into Khmer words (`normalize_khmer_numbers`):**
   - **Numbers (`៤៥`, `2026`):** `៤៥` → `សែសិបប្រាំ`, `២០២៦` → `ពីរពាន់ម្ភៃប្រាំមួយ`
   - **Ranges (`១០០-២០០`):** `មួយរយ ដល់ ពីររយ`
   - **Percentages (`៧៥.៥%`):** `ចិតសិបប្រាំ ចុច ប្រាំ ភាគរយ`
   - **Decimals (`3.14`):** `បី ចុច មួយ បួន`
   - **Zero-prefix codes (`007`):** `សូន្យ សូន្យ ប្រាំពីរ`
4. **Remove punctuation (`strip_punctuation=True`):** Removes `។ ៕ ៖ ៗ , . ! ?` and warns the user (`find_oov_characters`) if any unknown foreign character remains.
5. **Split long text (`split_khmer_sentences`):** Splits paragraphs at `។`, `៕`, `!`, `?`, or newlines (and wraps super-long lines at `max_chars = 220`), then joins each spoken piece with a short **`0.25s` silence pause**.

---

## 4. Fine-Tuning on Google Colab (`colab/finetune_mms_tts_khm.ipynb`)

### What
We run VITS fine-tuning on Google Colab’s free **Tesla T4 GPU** using `ylacombe/finetune-hf-vits` and `colab/finetune_khm_config.json`.

### Why
Our first small test run (160 training clips, without number words in training text) gave a higher error rate (`0.3672` CER) than the baseline (`0.2616` CER). Expanding to **800 training clips** with **normalized Khmer number text** and a gentler learning rate teaches Model B clearer pronunciation without overfitting.

### How
During each training step (batch size `8`, `FP16` mixed precision):
- **Generator** tries to create a 16 kHz waveform matching the text.
- **Discriminator judge** tries to spot whether the audio is real human speech or fake AI audio.
- **Training settings (Run 2):** `num_train_epochs = 60` (`6,000` steps), `learning_rate = 1.5e-5`, validation checked every `200` steps, and latest `2` checkpoints saved every `500` steps.
- **What the model is graded on (Loss Weights):**
  - **Sound shape match (`weight_mel = 35`):** Makes sure the frequencies match the real human audio.
  - **Timing & Rhythm (`weight_duration = 1`):** Teaches how long each letter/syllable should last.
  - **Text-to-sound alignment (`weight_kl = 1.5`):** Connects written text tightly to spoken sound.
  - **Realness (`weight_disc = 3`, `weight_gen = 1`, `weight_fmaps = 1`):** Pushes the audio to sound smooth and human instead of robotic.

---

## 5. Audio Engine, Web App & Docker (`src/tts_engine.py`, `app.py`, `Dockerfile`)

### What
- **`KhmerTTSEngine` (`src/tts_engine.py`):** Loads Model A or Model B, runs text chunk-by-chunk, measures speed, and outputs standard **16-bit WAV** audio.
- **Web App (`app.py`):** A two-tab **Streamlit** website running at `http://localhost:8501`:
  1. **Synthesize & Compare:** Type Khmer text, preview cleaned text, tweak speed/expressiveness, and listen to Model A vs. Model B side-by-side.
  2. **Blind MOS Evaluation:** Play shuffled test clips without knowing which model made them, rate them 1–5, and see the final score table.
- **Docker (`Dockerfile`, `docker-compose.yml`):** Packages the whole app so it runs identically on any computer.

### Why
- Keeping all synthesis logic inside `KhmerTTSEngine` means the web app, tests, and evaluation scripts all behave the exact same way.
- Installing **CPU-only PyTorch** in Docker avoids downloading multi-gigabyte GPU libraries when serving the app locally.
- Mounting `./models` and `./eval_outputs` shares checkpoints and listening ratings directly between Windows and the Docker container.

### How
1. User enters Khmer text in the web app.
2. Text is cleaned, numbers become Khmer words, and long sentences are split at `។`.
3. `KhmerTTSEngine` generates audio per chunk, adds `0.25s` pauses between sentences, normalizes volume safely (`waveform_to_int16`), and returns playable/downloadable WAV bytes plus timing metrics.

---

## 6. Measuring How Good the Voice Is (`src/evaluate.py`)

### What
We measure **both computer scores and human ears** on unseen held-out sentences from `test.csv`:
1. **Speed (Inference Time & RTF)**
2. **Pronunciation Accuracy (CER using ASR)**
3. **Human Quality Score (Blind MOS)**

### Why
- A fast model isn’t useful if people can’t understand the words.
- An automatic word checker (ASR) tells us if words are clear, **but** only human listeners can tell if a voice sounds natural, pleasant, or robotic. Using both gives the full picture.

### How
1. **Speed / Real-Time Factor (`RTF`):**
   - $\text{RTF} = \text{Time to generate} \div \text{Audio length}$.
   - Any `RTF < 1.0` means the model speaks faster than real time.
2. **Character Error Rate (`CER` via `facebook/mms-1b-all`):**
   - We feed each generated `.wav` clip into Meta’s Khmer speech-to-text model (**`facebook/mms-1b-all`** with `khm` adapter) to write down what it "hears".
   - Then we compare what ASR heard against the real Khmer text (ignoring spaces/punctuation) using `jiwer.cer` (or edit distance). Lower CER = clearer pronunciation.
   - *(On our 20-sentence check before the 800-clip retrain: Model A scored `0.2616` CER and Run-1 Model B scored `0.3672` CER.)*
3. **Blind MOS Listening Test (`create_blind_mos_sheet` & `aggregate_mos_scores`):**
   - Model A and Model B clips are shuffled randomly into anonymous names (`CLIP_001`–`CLIP_040`) in `mos_listening_sheet.csv`, while `mos_answer_key.json` hides which clip came from which model.
   - Listeners rate **Naturalness**, **Pronunciation**, and **Clarity** from **1 (Poor) to 5 (Excellent)** inside the Streamlit **Blind MOS Evaluation** tab.
   - Afterward, `aggregate_mos_scores()` reveals the average scores for Model A vs. Model B.

---

## 7. Automated Tests (`tests/`)

### What
11 fast unit tests (`pytest`) checking text cleaning, number conversion, chunking, audio conversion, dataset checks, CER math, and MOS scoring.

### Why
Makes sure code changes don’t accidentally break Khmer text rules, WAV exports, or evaluation math—without needing a GPU or internet download to test.

### How
```powershell
# Run all 11 unit tests
python -m pytest -v

# Run full speed + CER evaluation and build Blind MOS sheet
python -m src.evaluate --model-a facebook/mms-tts-khm --model-b models/mms-tts-khm-finetuned --test-csv data/processed/test.csv --output-dir eval_outputs

# Aggregate Blind MOS scores from CSV
python -m src.evaluate --score-mos eval_outputs/mos_listening_sheet.csv --answer-key eval_outputs/mos_answer_key.json

# Start or rebuild the web app in Docker
docker compose up -d --build
```
