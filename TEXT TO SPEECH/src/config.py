"""Central configuration constants for the Khmer TTS project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Pretrained baseline model (Model A) and optional local offline copy
BASE_MODEL_ID = "facebook/mms-tts-khm"
DEFAULT_BASELINE_MODEL_DIR = PROJECT_ROOT / "models" / "mms-tts-khm-baseline"

# Default local directory and Hugging Face fallback for the fine-tuned model (Model B)
DEFAULT_FINETUNED_MODEL_DIR = PROJECT_ROOT / "models" / "mms-tts-khm-finetuned"
DEFAULT_FINETUNED_MODEL_ID = "KrorngAI/mms-tts-khm-finetuned"

# Alternative Hugging Face Khmer TTS models (different architectures & fine-tunes)
ALTERNATIVE_HF_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "facebook/mms-tts-khm",
        "label": "Meta MMS-TTS Khmer (VITS, 16 kHz)",
        "backend": "vits",
        "notes": "Baseline Meta VITS checkpoint (built-in transformers).",
    },
    {
        "id": "facebook/seamless-m4t-v2-large",
        "label": "Meta SeamlessM4T v2 Large (UnitY2 + HiFi-GAN, 16 kHz)",
        "backend": "seamless_m4t",
        "notes": "Different architecture from MMS-TTS; native Khmer support in transformers with speaker_id.",
    },
    {
        "id": "khmerttsopensource/khmer-tts",
        "label": "Khmer-TTS OpenSource (VITS Fine-Tune, 16 kHz)",
        "backend": "vits",
        "notes": "Community single-speaker VITS fine-tuned from MMS-TTS Khmer.",
    },
    {
        "id": "KrorngAI/mms-tts-khm-finetuned",
        "label": "KrorngAI MMS-TTS Khmer Fine-Tuned (VITS, 16 kHz)",
        "backend": "vits",
        "notes": "Community VITS fine-tune on Khmer speech.",
    },
    {
        "id": "muyleanging/VoxPocket-TTS-Khmer",
        "label": "VoxPocket-TTS-Khmer (VoxCPM 1.5, 44.1 kHz)",
        "backend": "voxcpm",
        "notes": "0.89B speech LM with voice cloning & style tags (requires `pip install voxcpm`).",
    },
    {
        "id": "REaksaa/F5-TTS-Khmer",
        "label": "F5-TTS-Khmer (Flow-Matching DiT, 24 kHz)",
        "backend": "f5_tts",
        "notes": "Diffusion flow-matching TTS with zero-shot voice cloning (requires `pip install f5-tts`).",
    },
)

# Dataset on Hugging Face (Ungated CC BY-SA 4.0 DDD Cambodia Khmer Speech subset, shards 000-159)
DATASET_ID = "KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate"

# Required audio sample rate for MMS-TTS (VITS)
TARGET_SAMPLE_RATE = 16000

# Default Khmer ASR model for Character Error Rate (CER) evaluation
DEFAULT_ASR_MODEL_ID = "facebook/mms-1b-all"
DEFAULT_ASR_LANG = "khm"

# Sample Khmer sentences for testing and Streamlit quick-fill presets
SAMPLE_KHMER_SENTENCES = [
    "សួស្តីអ្នកទាំងអស់គ្នា។",
    "សូមស្វាគមន៍មកកាន់ប្រព័ន្ធបម្លែងអត្ថបទជាសំឡេងភាសាខ្មែរ។",
    "ថ្ងៃនេះអាកាសធាតុល្អណាស់ ហើយខ្ញុំចង់ទៅសិក្សានៅសាកលវិទ្យាល័យ។",
    "ប្រទេសកម្ពុជាមានវប្បធម៌ និងប្រពៃណីដ៏សម្បូរបែប។",
]
