"""Evaluation and comparison pipeline for Model A (Baseline) vs Model B (Fine-tuned).

Measures:
- Inference Time (seconds) and Real-Time Factor (RTF)
- Character Error Rate (CER) via a Khmer ASR model
- Blind Mean Opinion Score (MOS) listening sheet generation and aggregation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import scipy.signal
import torch

from src.config import (
    BASE_MODEL_ID,
    DEFAULT_ASR_LANG,
    DEFAULT_ASR_MODEL_ID,
    DEFAULT_FINETUNED_MODEL_DIR,
    SAMPLE_KHMER_SENTENCES,
    TARGET_SAMPLE_RATE,
)
from src.text_utils import clean_khmer_text
from src.tts_engine import KhmerTTSEngine, is_valid_model_dir, save_wav


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate between normalized Khmer strings."""
    ref = clean_khmer_text(reference, strip_punctuation=True).replace(" ", "")
    hyp = clean_khmer_text(hypothesis, strip_punctuation=True).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0

    try:
        from jiwer import cer

        return float(cer(ref, hyp))
    except ImportError:
        # Pure-Python Levenshtein character distance fallback
        n, m = len(ref), len(hyp)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, m + 1):
                temp = dp[j]
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = temp
        return float(dp[m]) / float(n)


class KhmerASRTranscriber:
    """Transcribes 16 kHz waveforms back to Khmer text for CER evaluation."""

    def __init__(
        self,
        model_id: str = DEFAULT_ASR_MODEL_ID,
        mms_lang: str = DEFAULT_ASR_LANG,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if "mms" in model_id.lower():
            from transformers import AutoProcessor, Wav2Vec2ForCTC

            self.mode = "mms_ctc"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
            self.processor.tokenizer.set_target_lang(mms_lang)
            self.model.load_adapter(mms_lang)
            self.model.eval()
        elif "whisper" in model_id.lower():
            from transformers import pipeline

            self.mode = "whisper"
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=0 if self.device.startswith("cuda") else -1,
            )
        else:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

            self.mode = "ctc"
            self.processor = Wav2Vec2Processor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
            self.model.eval()

    def transcribe(self, waveform: np.ndarray, sampling_rate: int = TARGET_SAMPLE_RATE) -> str:
        """Transcribe a mono waveform into Khmer text (resampling to 16 kHz if needed)."""
        arr = np.asarray(waveform, dtype=np.float32).squeeze()
        if sampling_rate != TARGET_SAMPLE_RATE and sampling_rate > 0:
            gcd = math.gcd(int(sampling_rate), TARGET_SAMPLE_RATE)
            up = TARGET_SAMPLE_RATE // gcd
            down = int(sampling_rate) // gcd
            arr = scipy.signal.resample_poly(arr, up, down).astype(np.float32)
            sampling_rate = TARGET_SAMPLE_RATE

        if self.mode == "whisper":
            result = self.pipe(
                {"array": arr, "sampling_rate": sampling_rate},
                generate_kwargs={"language": "km", "task": "transcribe"},
            )
            return str(result.get("text", "")).strip()

        inputs = self.processor(arr, sampling_rate=sampling_rate, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(predicted_ids)[0].strip()


def load_test_sentences(test_csv: str | Path | None = None, limit: int = 20) -> list[str]:
    """Load Khmer test sentences from CSV (`text` or `transcript` column) or defaults."""
    if test_csv is None:
        return list(SAMPLE_KHMER_SENTENCES)

    path = Path(test_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Test CSV not found: {path}")

    sentences: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txt = row.get("text") or row.get("transcript") or ""
            txt = txt.strip()
            if txt:
                sentences.append(txt)
            if len(sentences) >= limit:
                break

    if not sentences:
        raise ValueError(f"No valid sentences found in {path}")
    return sentences


def create_blind_mos_sheet(
    sample_records: list[dict],
    output_dir: Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create a shuffled blind MOS listening CSV and answer key JSON."""
    rng = random.Random(seed)
    shuffled = list(sample_records)
    rng.shuffle(shuffled)

    sheet_path = output_dir / "mos_listening_sheet.csv"
    key_path = output_dir / "mos_answer_key.json"

    answer_key: dict[str, dict] = {}
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "blind_id",
                "audio_path",
                "reference_text",
                "naturalness_1_to_5",
                "pronunciation_1_to_5",
                "clarity_1_to_5",
                "notes",
            ]
        )
        for idx, rec in enumerate(shuffled, start=1):
            blind_id = f"CLIP_{idx:03d}"
            writer.writerow([blind_id, rec["audio_path"], rec["text"], "", "", "", ""])
            answer_key[blind_id] = {
                "model_label": rec["model_label"],
                "sentence_index": rec["sentence_index"],
                "audio_path": rec["audio_path"],
            }

    key_path.write_text(json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8")
    return sheet_path, key_path


def aggregate_mos_scores(sheet_csv: str | Path, answer_key_json: str | Path) -> dict[str, dict]:
    """Aggregate human MOS ratings per model from a completed blind listening sheet."""
    answer_key = json.loads(Path(answer_key_json).read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, list[float]]] = {}

    with Path(sheet_csv).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            blind_id = row.get("blind_id", "").strip()
            if blind_id not in answer_key:
                continue
            model_label = answer_key[blind_id]["model_label"]
            bucket = grouped.setdefault(
                model_label, {"naturalness": [], "pronunciation": [], "clarity": [], "overall": []}
            )

            vals = []
            for key, col in [
                ("naturalness", "naturalness_1_to_5"),
                ("pronunciation", "pronunciation_1_to_5"),
                ("clarity", "clarity_1_to_5"),
            ]:
                raw = (row.get(col) or "").strip()
                if raw:
                    score = float(raw)
                    bucket[key].append(score)
                    vals.append(score)
            if vals:
                bucket["overall"].append(sum(vals) / len(vals))

    summary: dict[str, dict] = {}
    for model_label, metrics in grouped.items():
        summary[model_label] = {
            metric: {
                "mean": round(float(np.mean(scores)), 3) if scores else None,
                "std": round(float(np.std(scores)), 3) if scores else None,
                "count": len(scores),
            }
            for metric, scores in metrics.items()
        }
    return summary


def evaluate_models(
    model_a_path: str = BASE_MODEL_ID,
    model_b_path: str | None = None,
    test_csv: str | Path | None = None,
    output_dir: str | Path = "eval_outputs",
    asr_model_id: str | None = DEFAULT_ASR_MODEL_ID,
    limit: int = 20,
    seed: int = 42,
    speaker_id: int = 0,
    ref_audio_path: str | None = None,
    ref_text: str | None = None,
) -> dict:
    """Run Model A (and optionally Model B) on test sentences and compute metrics."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sentences = load_test_sentences(test_csv=test_csv, limit=limit)
    models_to_eval: list[tuple[str, str]] = [("model_a_baseline", model_a_path)]
    if model_b_path:
        models_to_eval.append(("model_b_finetuned", model_b_path))

    asr = KhmerASRTranscriber(model_id=asr_model_id) if asr_model_id else None

    all_results: dict[str, dict] = {}
    mos_records: list[dict] = []

    for label, model_source in models_to_eval:
        print(f"Loading {label}: {model_source}")
        engine = KhmerTTSEngine(model_source)
        model_audio_dir = out_path / label
        per_sample: list[dict] = []

        for idx, sentence in enumerate(sentences):
            res = engine.synthesize(
                sentence,
                seed=seed,
                strip_punctuation=None,
                speaker_id=speaker_id,
                ref_audio_path=ref_audio_path,
                ref_text=ref_text,
            )
            wav_file = save_wav(res.waveform, res.sampling_rate, model_audio_dir / f"utt_{idx:03d}.wav")

            hyp_text = asr.transcribe(res.waveform, res.sampling_rate) if asr else None
            sample_cer = compute_cer(sentence, hyp_text) if hyp_text is not None else None

            item = {
                "sentence_index": idx,
                "reference_text": sentence,
                "cleaned_text": res.cleaned_text,
                "audio_path": str(wav_file),
                "duration_sec": round(res.duration_sec, 3),
                "inference_time_sec": round(res.inference_time_sec, 4),
                "rtf": round(res.rtf, 4),
                "asr_hypothesis": hyp_text,
                "cer": round(sample_cer, 4) if sample_cer is not None else None,
            }
            per_sample.append(item)
            mos_records.append(
                {
                    "model_label": label,
                    "sentence_index": idx,
                    "text": sentence,
                    "audio_path": str(wav_file),
                }
            )

        avg_inf = float(np.mean([s["inference_time_sec"] for s in per_sample]))
        avg_rtf = float(np.mean([s["rtf"] for s in per_sample]))
        cer_vals = [s["cer"] for s in per_sample if s["cer"] is not None]
        avg_cer = float(np.mean(cer_vals)) if cer_vals else None

        all_results[label] = {
            "model_source": model_source,
            "num_samples": len(per_sample),
            "avg_inference_time_sec": round(avg_inf, 4),
            "avg_rtf": round(avg_rtf, 4),
            "avg_cer": round(avg_cer, 4) if avg_cer is not None else None,
            "samples": per_sample,
        }

    sheet_path, key_path = create_blind_mos_sheet(mos_records, out_path, seed=seed)

    report = {
        "asr_model_id": asr_model_id,
        "models": all_results,
        "mos_listening_sheet": str(sheet_path),
        "mos_answer_key": str(key_path),
    }
    (out_path / "evaluation_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# Khmer TTS Model Evaluation Report",
        "",
        f"- Test sentences: {len(sentences)}",
        f"- ASR model for CER: `{asr_model_id or 'skipped'}`",
        "",
        "| Model | Source | Avg Inference Time (s) | Avg RTF | Avg CER |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for label, stats in all_results.items():
        cer_str = f"{stats['avg_cer']:.4f}" if stats["avg_cer"] is not None else "N/A"
        md_lines.append(
            f"| {label} | `{stats['model_source']}` | {stats['avg_inference_time_sec']:.4f} | "
            f"{stats['avg_rtf']:.4f} | {cer_str} |"
        )
    md_lines.extend(
        [
            "",
            f"- Blind MOS listening sheet: `{sheet_path}`",
            f"- MOS answer key: `{key_path}`",
        ]
    )
    (out_path / "comparison_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs fine-tuned Khmer TTS models.")
    parser.add_argument("--model-a", default=BASE_MODEL_ID, help="Model A (baseline) HF ID or path.")
    parser.add_argument(
        "--model-b",
        default=str(DEFAULT_FINETUNED_MODEL_DIR) if is_valid_model_dir(DEFAULT_FINETUNED_MODEL_DIR) else None,
        help="Model B (fine-tuned) HF ID or local path.",
    )
    parser.add_argument("--test-csv", default=None, help="Path to test CSV (e.g. data/processed/test.csv).")
    parser.add_argument("--output-dir", default="eval_outputs", help="Directory to write audio and reports.")
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL_ID, help="Khmer ASR model for CER.")
    parser.add_argument("--skip-asr", action="store_true", help="Skip ASR transcription / CER calculation.")
    parser.add_argument("--limit", type=int, default=20, help="Max number of test sentences.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--speaker-id", type=int, default=0, help="Speaker ID for multi-speaker models (e.g. SeamlessM4T).")
    parser.add_argument("--ref-audio", default=None, help="Reference audio WAV for zero-shot cloning models (F5-TTS/VoxCPM).")
    parser.add_argument("--ref-text", default=None, help="Transcript of --ref-audio for zero-shot cloning models.")
    parser.add_argument("--score-mos", default=None, help="Path to filled mos_listening_sheet.csv to score.")
    parser.add_argument("--answer-key", default=None, help="Path to mos_answer_key.json for --score-mos.")
    args = parser.parse_args()

    if args.score_mos:
        if not args.answer_key:
            raise ValueError("--answer-key is required when using --score-mos.")
        mos_summary = aggregate_mos_scores(args.score_mos, args.answer_key)
        print(json.dumps(mos_summary, indent=2, ensure_ascii=False))
        return

    report = evaluate_models(
        model_a_path=args.model_a,
        model_b_path=args.model_b,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        asr_model_id=None if args.skip_asr else args.asr_model,
        limit=args.limit,
        seed=args.seed,
        speaker_id=args.speaker_id,
        ref_audio_path=args.ref_audio,
        ref_text=args.ref_text,
    )
    print(Path(args.output_dir, "comparison_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
