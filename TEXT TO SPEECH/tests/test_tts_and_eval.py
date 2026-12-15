"""Unit tests for TTS utilities, preprocessing validation, and evaluation metrics."""

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io.wavfile
import torch

from src.evaluate import KhmerASRTranscriber, aggregate_mos_scores, compute_cer, create_blind_mos_sheet
from src.preprocess_dataset import compute_rms_db, is_valid_sample, prepare_single_speaker_dataset, resample_audio
from src.tts_engine import KhmerTTSEngine, detect_backend, is_valid_model_dir, save_wav, waveform_to_wav_bytes


def test_waveform_to_wav_bytes_and_save_wav(tmp_path: Path) -> None:
    t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    wav_bytes = waveform_to_wav_bytes(wave, sampling_rate=16000)
    sr, parsed = scipy.io.wavfile.read(io.BytesIO(wav_bytes))
    assert sr == 16000
    assert parsed.dtype == np.int16
    assert len(parsed) == 4000

    out_file = save_wav(wave, 16000, tmp_path / "sample.wav")
    assert out_file.is_file()


def test_is_valid_model_dir(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert not is_valid_model_dir(model_dir)

    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    assert not is_valid_model_dir(model_dir)

    (model_dir / "model.safetensors").write_bytes(b"weights")
    assert is_valid_model_dir(model_dir)


def test_preprocess_validation_and_resample() -> None:
    # 1.5s tone at 16 kHz
    wave_16k = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 1.5, 24000, dtype=np.float32))
    assert compute_rms_db(wave_16k) > -20.0
    ok, reason = is_valid_sample(wave_16k, 16000, "សួស្តីអ្នកទាំងអស់គ្នា")
    assert ok and reason == "ok"

    # Silent audio should be rejected
    silence = np.zeros(24000, dtype=np.float32)
    ok_sil, reason_sil = is_valid_sample(silence, 16000, "សួស្តីអ្នកទាំងអស់គ្នា")
    assert not ok_sil and reason_sil == "too_quiet_or_silent"

    # Too short audio should be rejected
    short_wave = wave_16k[:4000]
    ok_short, reason_short = is_valid_sample(short_wave, 16000, "សួស្តីអ្នកទាំងអស់គ្នា")
    assert not ok_short and reason_short == "too_short"

    # Resampling 48 kHz -> 16 kHz reduces sample count by 3x
    wave_48k = np.zeros(48000, dtype=np.float32)
    resampled = resample_audio(wave_48k, orig_sr=48000, target_sr=16000)
    assert len(resampled) == 16000


def test_compute_cer_and_mos_aggregation(tmp_path: Path) -> None:
    assert compute_cer("សួស្តី។", "សួស្តី") == 0.0
    assert compute_cer("កខគ", "កខឃ") > 0.0

    records = [
        {"model_label": "model_a_baseline", "sentence_index": 0, "text": "សួស្តី", "audio_path": "a.wav"},
        {"model_label": "model_b_finetuned", "sentence_index": 0, "text": "សួស្តី", "audio_path": "b.wav"},
    ]
    sheet_path, key_path = create_blind_mos_sheet(records, tmp_path, seed=7)
    key = json.loads(key_path.read_text(encoding="utf-8"))

    # Fill in simulated human ratings
    rows = list(csv.DictReader(sheet_path.open("r", encoding="utf-8-sig")))
    for r in rows:
        score = "5" if key[r["blind_id"]]["model_label"] == "model_b_finetuned" else "3"
        r["naturalness_1_to_5"] = score
        r["pronunciation_1_to_5"] = score
        r["clarity_1_to_5"] = score

    filled_csv = tmp_path / "filled.csv"
    with filled_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = aggregate_mos_scores(filled_csv, key_path)
    assert summary["model_a_baseline"]["overall"]["mean"] == 3.0
    assert summary["model_b_finetuned"]["overall"]["mean"] == 5.0


def test_prepare_single_speaker_from_local_metadata(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    t = np.linspace(0, 1.5, 24000, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)

    meta_rows = []
    for i in range(4):
        wav_path = raw_dir / f"utt_{i}.wav"
        save_wav(tone, 16000, wav_path)
        meta_rows.append(
            {
                "audio_path": f"utt_{i}.wav",
                "transcript": "សួស្តីអ្នកទាំងអស់គ្នា។",
                "speaker_id": "spk_01",
                "sentence_id": f"s_{i}",
            }
        )

    meta_csv = raw_dir / "metadata.csv"
    with meta_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "transcript", "speaker_id", "sentence_id"])
        writer.writeheader()
        writer.writerows(meta_rows)

    out_dir = tmp_path / "processed"
    summary = prepare_single_speaker_dataset(
        local_metadata=meta_csv,
        speaker_id="spk_01",
        output_dir=out_dir,
        max_samples=10,
    )
    assert summary["total_kept"] == 4
    assert (out_dir / "metadata.csv").is_file()
    assert (out_dir / "hf_parquet" / "train.parquet").is_file()


def test_khmer_tts_engine_sentence_chunking_inserts_pause() -> None:
    calls: list[str] = []

    class FakeTokenizer:
        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            calls.append(text)
            return {"input_ids": torch.ones((1, max(1, len(text))), dtype=torch.long)}

    class FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                sampling_rate=16000,
                speaking_rate=1.0,
                noise_scale=0.667,
                noise_scale_duration=0.8,
            )

        def __call__(self, **inputs: torch.Tensor) -> SimpleNamespace:
            n_samples = 1600
            return SimpleNamespace(waveform=torch.full((1, n_samples), 0.25, dtype=torch.float32))

    engine = KhmerTTSEngine.__new__(KhmerTTSEngine)
    engine.model_source = "fake-model"
    engine.device = "cpu"
    engine.tokenizer = FakeTokenizer()
    engine.model = FakeModel()

    result = engine.synthesize(
        "សួស្តី។ សុខសប្បាយទេ",
        speaking_rate=1.15,
        chunk_sentences=True,
        pause_sec=0.25,
    )
    assert calls == ["សួស្តី", "សុខសប្បាយទេ"]
    assert result.cleaned_text == "សួស្តី សុខសប្បាយទេ"
    # 2 chunks * 1600 + 0.25s * 16000 pause = 7200 samples
    assert len(result.waveform) == 7200
    assert np.allclose(result.waveform[1600:5600], 0.0)
    assert np.isclose(engine.model.config.speaking_rate, 1.0)

    calls.clear()
    single = engine.synthesize("សួស្តី។ សុខសប្បាយទេ", chunk_sentences=False)
    assert calls == ["សួស្តី សុខសប្បាយទេ"]
    assert len(single.waveform) == 1600


def test_detect_backend_and_non_vits_synthesis(tmp_path: Path) -> None:
    assert detect_backend("facebook/mms-tts-khm") == "vits"
    assert detect_backend("facebook/seamless-m4t-v2-large") == "seamless_m4t"
    assert detect_backend("muyleanging/VoxPocket-TTS-Khmer") == "voxcpm"
    assert detect_backend("REaksaa/F5-TTS-Khmer") == "f5_tts"

    local_sm4t = tmp_path / "sm4t"
    local_sm4t.mkdir()
    (local_sm4t / "config.json").write_text('{"model_type": "seamless_m4t_v2"}', encoding="utf-8")
    assert detect_backend(local_sm4t) == "seamless_m4t"

    seen_texts: list[str] = []

    class FakeProcessor:
        def __call__(self, text: str, src_lang: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            seen_texts.append(f"{src_lang}:{text}")
            return {"input_ids": torch.ones((1, 3), dtype=torch.long)}

    class FakeSM4TModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(sampling_rate=16000)

        def generate(self, **kwargs) -> tuple[torch.Tensor]:
            assert kwargs["tgt_lang"] == "khm"
            assert kwargs["speaker_id"] == 2
            return (torch.full((1, 800), 0.1, dtype=torch.float32),)

    engine = KhmerTTSEngine.__new__(KhmerTTSEngine)
    engine.model_source = "facebook/seamless-m4t-v2-large"
    engine.backend = "seamless_m4t"
    engine.device = "cpu"
    engine.processor = FakeProcessor()
    engine.model = FakeSM4TModel()

    res = engine.synthesize("សួស្តី! តើសុខសប្បាយទេ?", chunk_sentences=False, speaker_id=2)
    assert seen_texts == ["khm:សួស្តី! តើសុខសប្បាយទេ?"]
    assert res.oov_chars == []
    assert len(res.waveform) == 800


def test_asr_transcriber_resamples_high_rate_audio_to_16khz() -> None:
    observed_rates: list[int] = []
    observed_lengths: list[int] = []

    class FakeASRProcessor:
        def __call__(self, arr: np.ndarray, sampling_rate: int, return_tensors: str = "pt", padding: bool = True):
            observed_rates.append(sampling_rate)
            observed_lengths.append(len(arr))
            return {"input_values": torch.zeros((1, len(arr)), dtype=torch.float32)}

        def batch_decode(self, ids: torch.Tensor) -> list[str]:
            return ["សួស្តី"]

    class FakeASRModel:
        def __call__(self, **inputs) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.zeros((1, 4, 10), dtype=torch.float32))

    asr = KhmerASRTranscriber.__new__(KhmerASRTranscriber)
    asr.model_id = "fake-asr"
    asr.device = "cpu"
    asr.mode = "mms_ctc"
    asr.processor = FakeASRProcessor()
    asr.model = FakeASRModel()

    # 1.0s audio at 48 kHz should be resampled to 16 kHz (16,000 samples)
    wav_48k = np.zeros(48000, dtype=np.float32)
    text = asr.transcribe(wav_48k, sampling_rate=48000)
    assert text == "សួស្តី"
    assert observed_rates == [16000]
    assert observed_lengths == [16000]

