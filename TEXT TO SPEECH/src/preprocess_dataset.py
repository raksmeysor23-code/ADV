"""Dataset inspection, single-speaker filtering, audio/text cleaning, and splitting.

Prepares a clean single-speaker subset from the DDD Cambodia Khmer Speech Dataset
(`KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate`) for VITS/MMS-TTS fine-tuning.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.io.wavfile
import scipy.signal
from datasets import Audio, Dataset, DatasetDict, load_dataset
from datasets.exceptions import DatasetNotFoundError

from src.config import DATASET_ID, TARGET_SAMPLE_RATE
from src.text_utils import clean_khmer_text, find_oov_characters
from src.tts_engine import save_wav


def _decode_audio_bytes(audio_entry: dict) -> tuple[np.ndarray, int]:
    """Decode an audio dict (array or raw bytes) into (mono float32 waveform, sample_rate)."""
    if "array" in audio_entry and audio_entry["array"] is not None:
        arr = np.asarray(audio_entry["array"], dtype=np.float32)
        sr = int(audio_entry["sampling_rate"])
    elif audio_entry.get("bytes"):
        raw_bytes = audio_entry["bytes"]
        try:
            import soundfile as sf

            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            sr, data = scipy.io.wavfile.read(io.BytesIO(raw_bytes))
            if np.issubdtype(data.dtype, np.integer):
                max_val = float(np.iinfo(data.dtype).max)
                arr = data.astype(np.float32) / max_val
            else:
                arr = data.astype(np.float32)
    elif audio_entry.get("path"):
        try:
            import soundfile as sf

            arr, sr = sf.read(audio_entry["path"], dtype="float32")
        except Exception:
            sr, data = scipy.io.wavfile.read(audio_entry["path"])
            arr = data.astype(np.float32) / (
                float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
            )
    else:
        raise ValueError("Audio entry contains neither array, bytes, nor path.")

    # Convert multi-channel audio to mono
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    return arr.astype(np.float32), int(sr)


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample mono audio to `target_sr`."""
    if orig_sr == target_sr:
        return waveform
    try:
        import librosa

        return librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        gcd = math.gcd(orig_sr, target_sr)
        up = target_sr // gcd
        down = orig_sr // gcd
        return scipy.signal.resample_poly(waveform, up, down).astype(np.float32)


def compute_rms_db(waveform: np.ndarray) -> float:
    """Compute root-mean-square signal energy in decibels (dBFS)."""
    if waveform.size == 0:
        return -float("inf")
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    if rms <= 1e-12:
        return -120.0
    return 20.0 * math.log10(rms)


def is_valid_sample(
    waveform: np.ndarray,
    sample_rate: int,
    transcript: str,
    min_duration: float = 1.0,
    max_duration: float = 15.0,
    min_rms_db: float = -45.0,
    max_oov_chars: int = 2,
) -> tuple[bool, str]:
    """Validate audio quality and Khmer transcript cleanliness."""
    if waveform.size == 0 or not np.isfinite(waveform).all():
        return False, "corrupted_or_empty_audio"

    duration = len(waveform) / float(sample_rate)
    if duration < min_duration:
        return False, "too_short"
    if duration > max_duration:
        return False, "too_long"

    if compute_rms_db(waveform) < min_rms_db:
        return False, "too_quiet_or_silent"

    cleaned = clean_khmer_text(transcript, strip_punctuation=True)
    if len(cleaned) < 2:
        return False, "empty_transcript"

    oov = find_oov_characters(cleaned)
    if len(oov) > max_oov_chars:
        return False, "too_many_oov_chars"

    return True, "ok"


def _open_hf_stream(dataset_id: str, split: str, hf_token: str | None = None):
    """Open a streaming Hugging Face dataset with clear guidance for gated repos."""
    token = hf_token or os.environ.get("HF_TOKEN")
    try:
        ds = load_dataset(dataset_id, split=split, streaming=True, token=token)
        return ds.cast_column("audio", Audio(decode=False))
    except DatasetNotFoundError as exc:
        raise RuntimeError(
            f"Cannot access '{dataset_id}'. This dataset is gated on Hugging Face.\n"
            "1. Request/accept access at: https://huggingface.co/datasets/"
            f"{dataset_id}\n"
            "2. Log in locally with `hf auth login` (or `huggingface-cli login`), "
            "or pass `--hf-token <YOUR_TOKEN>` / set `HF_TOKEN`."
        ) from exc


def _iter_local_metadata(metadata_csv: str | Path) -> Iterable[dict]:
    """Yield dataset-like rows from a local CSV (`audio_path`/`audio` and `transcript`/`text`)."""
    csv_path = Path(metadata_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Local metadata CSV not found: {csv_path}")

    base_dir = csv_path.parent
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_audio_path = (row.get("audio_path") or row.get("audio") or "").strip()
            if not raw_audio_path:
                continue
            audio_path = Path(raw_audio_path)
            if not audio_path.is_absolute():
                audio_path = base_dir / audio_path
            yield {
                "audio": {"path": str(audio_path)},
                "transcript": row.get("transcript") or row.get("text") or "",
                "speaker_id": row.get("speaker_id") or "local_speaker",
                "sentence_id": row.get("sentence_id") or f"utt_{idx:05d}",
                "duration": row.get("duration") or 0.0,
            }


def inspect_speakers(dataset_id: str, split: str, scan_limit: int, hf_token: str | None = None) -> None:
    """Stream `scan_limit` rows and display the most frequent speaker IDs."""
    ds = _open_hf_stream(dataset_id, split, hf_token=hf_token)
    counts: Counter[str] = Counter()
    durations: defaultdict[str, float] = defaultdict(float)

    scanned = 0
    for idx, row in enumerate(ds):
        if idx >= scan_limit:
            break
        scanned = idx + 1
        spk = str(row.get("speaker_id", "unknown"))
        counts[spk] += 1
        durations[spk] += float(row.get("duration") or 0.0)

    print(f"Scanned {scanned} samples from {dataset_id} ({split}):")
    for spk, cnt in counts.most_common(20):
        mins = durations[spk] / 60.0
        print(f"  speaker_id={spk:<16} samples={cnt:<6} approx_minutes={mins:.2f}")


def _pick_top_speaker(
    dataset_id: str,
    split: str,
    probe_limit: int,
    hf_token: str | None = None,
    local_metadata: str | Path | None = None,
) -> str | None:
    """Pick the most frequent speaker_id across up to `probe_limit` rows."""
    rows = (
        _iter_local_metadata(local_metadata)
        if local_metadata is not None
        else _open_hf_stream(dataset_id, split, hf_token=hf_token)
    )
    counts: Counter[str] = Counter()
    for idx, row in enumerate(rows):
        if idx >= probe_limit:
            break
        spk = str(row.get("speaker_id", "")).strip()
        if spk:
            counts[spk] += 1
    return counts.most_common(1)[0][0] if counts else None


def prepare_single_speaker_dataset(
    dataset_id: str = DATASET_ID,
    split: str = "train",
    speaker_id: str | None = None,
    max_samples: int = 200,
    scan_limit: int = 10000,
    output_dir: str | Path = "data/processed",
    min_duration: float = 1.0,
    max_duration: float = 15.0,
    min_rms_db: float = -45.0,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    push_to_hub: str | None = None,
    hf_token: str | None = None,
    local_metadata: str | Path | None = None,
) -> dict:
    """Stream or read locally, filter, clean, split, and export a single-speaker Khmer TTS dataset."""
    out_path = Path(output_dir)
    wavs_dir = out_path / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    rejection_stats: Counter[str] = Counter()
    records: list[dict] = []
    chosen_speaker = speaker_id
    if chosen_speaker is None:
        chosen_speaker = _pick_top_speaker(
            dataset_id=dataset_id,
            split=split,
            probe_limit=min(scan_limit, 5000),
            hf_token=hf_token,
            local_metadata=local_metadata,
        )
        if chosen_speaker is not None:
            print(f"Auto-selected top speaker_id='{chosen_speaker}'")

    source_rows = (
        _iter_local_metadata(local_metadata)
        if local_metadata is not None
        else _open_hf_stream(dataset_id, split, hf_token=hf_token)
    )

    for idx, row in enumerate(source_rows):
        if idx >= scan_limit or len(records) >= max_samples:
            break

        row_speaker = str(row.get("speaker_id", ""))
        if chosen_speaker is None:
            chosen_speaker = row_speaker

        if row_speaker != chosen_speaker:
            continue

        raw_text = str(row.get("transcript", ""))
        cleaned_text = clean_khmer_text(raw_text, strip_punctuation=True)

        try:
            waveform, orig_sr = _decode_audio_bytes(row["audio"])
            waveform = resample_audio(waveform, orig_sr=orig_sr, target_sr=TARGET_SAMPLE_RATE)
        except Exception:
            rejection_stats["decode_error"] += 1
            continue

        ok, reason = is_valid_sample(
            waveform=waveform,
            sample_rate=TARGET_SAMPLE_RATE,
            transcript=raw_text,
            min_duration=min_duration,
            max_duration=max_duration,
            min_rms_db=min_rms_db,
        )
        if not ok:
            rejection_stats[reason] += 1
            continue

        sample_id = row.get("sentence_id") or f"utt_{len(records):05d}"
        wav_filename = f"{chosen_speaker}_{sample_id}_{len(records):04d}.wav"
        wav_path = save_wav(waveform, TARGET_SAMPLE_RATE, wavs_dir / wav_filename)
        duration_sec = round(len(waveform) / float(TARGET_SAMPLE_RATE), 3)

        records.append(
            {
                "audio": str(wav_path.resolve()),
                "text": cleaned_text,
                "raw_text": raw_text,
                "speaker_id": chosen_speaker,
                "sentence_id": str(sample_id),
                "duration": duration_sec,
            }
        )

    if not records:
        raise RuntimeError(
            f"No valid samples collected for speaker_id='{chosen_speaker}' within scan_limit={scan_limit}. "
            f"Rejections: {dict(rejection_stats)}"
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(records))
    n_train = max(1, int(len(records) * train_ratio))
    n_val = max(1, int(len(records) * val_ratio)) if len(records) >= 10 else 0
    if n_train + n_val >= len(records):
        n_train = max(1, len(records) - n_val - 1)

    split_map = {
        "train": [records[i] for i in indices[:n_train]],
        "validation": [records[i] for i in indices[n_train : n_train + n_val]],
        "test": [records[i] for i in indices[n_train + n_val :]],
    }

    # Save CSV manifests for easy inspection
    df_all = []
    hf_splits = {}
    for split_name, rows in split_map.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["split"] = split_name
        df.to_csv(out_path / f"{split_name}.csv", index=False, encoding="utf-8-sig")
        df_all.append(df)

        split_ds = Dataset.from_dict(
            {
                "audio": [r["audio"] for r in rows],
                "text": [r["text"] for r in rows],
                "speaker_id": [r["speaker_id"] for r in rows],
                "duration": [r["duration"] for r in rows],
            }
        ).cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))
        hf_splits[split_name] = split_ds

    pd.concat(df_all, ignore_index=True).to_csv(out_path / "metadata.csv", index=False, encoding="utf-8-sig")

    dataset_dict = DatasetDict(hf_splits)
    hf_dir = out_path / "hf_dataset"
    dataset_dict.save_to_disk(str(hf_dir))

    # Also export Parquet splits so `datasets.load_dataset(<dir>)` works directly
    # with `ylacombe/finetune-hf-vits` (`run_vits_finetuning.py`) without Hub upload.
    parquet_dir = out_path / "hf_parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_ds in hf_splits.items():
        split_ds.to_parquet(str(parquet_dir / f"{split_name}.parquet"))

    if push_to_hub:
        dataset_dict.push_to_hub(push_to_hub, token=hf_token or os.environ.get("HF_TOKEN"))

    summary = {
        "dataset_id": str(local_metadata) if local_metadata else dataset_id,
        "speaker_id": chosen_speaker,
        "total_kept": len(records),
        "total_duration_minutes": round(sum(r["duration"] for r in records) / 60.0, 2),
        "splits": {k: len(v) for k, v in split_map.items() if v},
        "rejections": dict(rejection_stats),
        "output_dir": str(out_path.resolve()),
        "hf_dataset_dir": str(hf_dir.resolve()),
        "hf_parquet_dir": str(parquet_dir.resolve()),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare single-speaker Khmer TTS dataset from DDD Cambodia.")
    parser.add_argument("--dataset-id", default=DATASET_ID, help="Hugging Face dataset repository ID.")
    parser.add_argument("--split", default="train", help="Source dataset split to stream.")
    parser.add_argument("--local-metadata", default=None, help="Optional local CSV (audio_path,transcript,speaker_id).")
    parser.add_argument("--hf-token", default=None, help="Hugging Face access token (or set HF_TOKEN env var).")
    parser.add_argument("--inspect-speakers", action="store_true", help="List top speakers and exit.")
    parser.add_argument("--speaker-id", default=None, help="Target single speaker_id (auto-picks first if omitted).")
    parser.add_argument("--max-samples", type=int, default=200, help="Maximum clean utterances to collect.")
    parser.add_argument("--scan-limit", type=int, default=10000, help="Max streamed rows to scan.")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory for WAVs and HF dataset.")
    parser.add_argument("--min-duration", type=float, default=1.0, help="Minimum audio duration in seconds.")
    parser.add_argument("--max-duration", type=float, default=15.0, help="Maximum audio duration in seconds.")
    parser.add_argument("--min-rms-db", type=float, default=-45.0, help="Silence rejection threshold in dBFS.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val/test split.")
    parser.add_argument("--push-to-hub", default=None, help="Optional HF Hub dataset repo ID to upload.")
    args = parser.parse_args()

    if args.inspect_speakers:
        inspect_speakers(args.dataset_id, args.split, args.scan_limit, hf_token=args.hf_token)
        return

    summary = prepare_single_speaker_dataset(
        dataset_id=args.dataset_id,
        split=args.split,
        speaker_id=args.speaker_id,
        max_samples=args.max_samples,
        scan_limit=args.scan_limit,
        output_dir=args.output_dir,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        min_rms_db=args.min_rms_db,
        seed=args.seed,
        push_to_hub=args.push_to_hub,
        hf_token=args.hf_token,
        local_metadata=args.local_metadata,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
