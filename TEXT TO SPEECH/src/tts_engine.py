"""Inference wrapper for Khmer TTS Hugging Face models (VITS, SeamlessM4T v2, VoxCPM, F5-TTS)."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import torch
from transformers import AutoTokenizer, VitsModel, set_seed

from src.config import TARGET_SAMPLE_RATE
from src.text_utils import clean_khmer_text, find_oov_characters, split_khmer_sentences

SUPPORTED_BACKENDS = ("vits", "seamless_m4t", "voxcpm", "f5_tts")


@dataclass
class SynthesisResult:
    """Container for synthesized audio and performance metadata."""

    waveform: np.ndarray
    sampling_rate: int
    duration_sec: float
    inference_time_sec: float
    rtf: float
    cleaned_text: str
    oov_chars: list[str]
    model_source: str


def is_valid_model_dir(model_path: str | Path) -> bool:
    """Return True if `model_path` looks like a saved Hugging Face TTS model directory."""
    path = Path(model_path)
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = (
        (path / "model.safetensors").is_file()
        or (path / "pytorch_model.bin").is_file()
        or any(path.glob("*.safetensors"))
        or any(path.glob("*.pt"))
    )
    return has_config and has_weights


def detect_backend(model_name_or_path: str | Path) -> str:
    """Infer the TTS backend ('vits', 'seamless_m4t', 'voxcpm', 'f5_tts') from path or repo ID."""
    source = str(model_name_or_path)
    path = Path(source)

    if path.is_dir():
        cfg_file = path / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                model_type = str(cfg.get("model_type", "")).lower()
                archs = " ".join(str(a).lower() for a in cfg.get("architectures", []))
                if "seamless_m4t" in model_type or "seamlessm4t" in archs:
                    return "seamless_m4t"
                if "vits" in model_type or "vits" in archs:
                    return "vits"
            except (OSError, ValueError):
                pass
        if (path / "vocab.txt").is_file() and (any(path.glob("*.safetensors")) or any(path.glob("*.pt"))):
            return "f5_tts"

    lower = source.lower()
    if "seamless-m4t" in lower or "seamless_m4t" in lower:
        return "seamless_m4t"
    if "voxpocket" in lower or "voxcpm" in lower:
        return "voxcpm"
    if "f5-tts" in lower or "f5_tts" in lower:
        return "f5_tts"

    # For unrecognized Hugging Face model IDs, inspect config if available
    if "/" in source and not path.exists():
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(source)
            model_type = str(getattr(cfg, "model_type", "")).lower()
            if "seamless_m4t" in model_type:
                return "seamless_m4t"
        except Exception:
            pass

    return "vits"


def waveform_to_int16(waveform: np.ndarray) -> np.ndarray:
    """Convert a float32 waveform in [-1, 1] to clipped int16 PCM."""
    arr = np.asarray(waveform, dtype=np.float32).squeeze()
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    arr = np.clip(arr, -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16)


def waveform_to_wav_bytes(waveform: np.ndarray, sampling_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Serialize a waveform array into in-memory 16-bit mono WAV bytes."""
    pcm16 = waveform_to_int16(waveform)
    buffer = io.BytesIO()
    scipy.io.wavfile.write(buffer, rate=int(sampling_rate), data=pcm16)
    return buffer.getvalue()


def save_wav(waveform: np.ndarray, sampling_rate: int, output_path: str | Path) -> Path:
    """Write a waveform array to a 16-bit mono WAV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = waveform_to_int16(waveform)
    scipy.io.wavfile.write(str(path), rate=int(sampling_rate), data=pcm16)
    return path


class KhmerTTSEngine:
    """Loads and runs inference on Khmer TTS checkpoints across supported HF architectures."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        device: str | None = None,
        backend: str = "auto",
    ) -> None:
        self.model_source = str(model_name_or_path)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.backend = detect_backend(self.model_source) if backend == "auto" else backend
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{self.backend}'. Choose from {SUPPORTED_BACKENDS}.")

        local_only = is_valid_model_dir(self.model_source)
        self._override_sr: int | None = None

        if self.backend == "vits":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source, local_files_only=local_only)
            self.model = VitsModel.from_pretrained(self.model_source, local_files_only=local_only).to(self.device)
            self.model.eval()
        elif self.backend == "seamless_m4t":
            from transformers import AutoProcessor, SeamlessM4Tv2ForTextToSpeech

            self.processor = AutoProcessor.from_pretrained(self.model_source, local_files_only=local_only)
            self.model = SeamlessM4Tv2ForTextToSpeech.from_pretrained(
                self.model_source, local_files_only=local_only
            ).to(self.device)
            self.model.eval()
        elif self.backend == "voxcpm":
            try:
                from voxcpm import VoxCPM
            except ImportError as exc:
                raise ImportError(
                    "VoxPocket/VoxCPM models require the `voxcpm` package. "
                    "Install it with: `pip install voxcpm`"
                ) from exc

            self.model = VoxCPM.from_pretrained(
                self.model_source,
                load_denoiser=False,
                device=self.device,
            )
            tts_inner = getattr(self.model, "tts_model", None)
            self._override_sr = int(getattr(tts_inner, "sample_rate", 44100))
        elif self.backend == "f5_tts":
            try:
                from f5_tts.api import F5TTS
            except ImportError as exc:
                raise ImportError(
                    "F5-TTS models require the `f5-tts` package. "
                    "Install it with: `pip install f5-tts`"
                ) from exc

            repo_dir = Path(self.model_source)
            if not repo_dir.is_dir():
                from huggingface_hub import snapshot_download

                repo_dir = Path(snapshot_download(repo_id=self.model_source))

            ckpts = sorted(repo_dir.glob("*.safetensors")) + sorted(repo_dir.glob("*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"No .safetensors or .pt checkpoint found in {repo_dir}")
            vocab_path = repo_dir / "vocab.txt"
            self.model = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=str(ckpts[0]),
                vocab_file=str(vocab_path) if vocab_path.is_file() else "",
                device=self.device,
            )
            self._override_sr = 24000

    @property
    def sampling_rate(self) -> int:
        if getattr(self, "_override_sr", None):
            return int(self._override_sr)
        model = getattr(self, "model", None)
        config = getattr(model, "config", None)
        return int(getattr(config, "sampling_rate", TARGET_SAMPLE_RATE))

    def _synthesize_chunk(
        self,
        cleaned_chunk: str,
        speaker_id: int = 0,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> tuple[np.ndarray, float]:
        """Run one normalized text chunk through the active backend and return (waveform, inference_sec)."""
        backend = getattr(self, "backend", "vits")

        if backend == "vits":
            inputs = self.tokenizer(cleaned_chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            start_t = time.perf_counter()

            with torch.no_grad():
                waveform_tensor = self.model(**inputs).waveform

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_t

            waveform = np.atleast_1d(waveform_tensor.squeeze().detach().cpu().numpy()).astype(np.float32)
            return waveform, elapsed

        if backend == "seamless_m4t":
            inputs = self.processor(text=cleaned_chunk, src_lang="khm", return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            start_t = time.perf_counter()

            with torch.no_grad():
                outputs = self.model.generate(**inputs, tgt_lang="khm", speaker_id=int(speaker_id))

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_t

            waveform_tensor = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.waveform
            waveform = np.atleast_1d(waveform_tensor.squeeze().detach().cpu().numpy()).astype(np.float32)
            return waveform, elapsed

        if backend == "voxcpm":
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            start_t = time.perf_counter()

            gen_kwargs: dict = {
                "text": cleaned_chunk,
                "cfg_value": 2.0,
                "inference_timesteps": 10,
            }
            if ref_audio_path:
                gen_kwargs["prompt_audio"] = ref_audio_path
                gen_kwargs["prompt_text"] = ref_text or ""
            wav = self.model.generate(**gen_kwargs)

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_t

            waveform = np.atleast_1d(np.asarray(wav, dtype=np.float32).squeeze())
            return waveform, elapsed

        if backend == "f5_tts":
            if not ref_audio_path or not ref_text:
                raise ValueError(
                    "F5-TTS models require both a reference audio file (`ref_audio_path`) "
                    "and its Khmer transcript (`ref_text`) for zero-shot voice cloning."
                )

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            start_t = time.perf_counter()

            wav, sr, _ = self.model.infer(
                ref_file=ref_audio_path,
                ref_text=ref_text,
                gen_text=cleaned_chunk,
            )

            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_t

            if sr:
                self._override_sr = int(sr)
            waveform = np.atleast_1d(np.asarray(wav, dtype=np.float32).squeeze())
            return waveform, elapsed

        raise ValueError(f"Unsupported backend: {backend}")

    def synthesize(
        self,
        text: str,
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        seed: int | None = 42,
        strip_punctuation: bool | None = None,
        chunk_sentences: bool = True,
        pause_sec: float = 0.25,
        speaker_id: int = 0,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> SynthesisResult:
        """Convert Khmer text into a speech waveform and record latency metrics."""
        backend = getattr(self, "backend", "vits")
        should_strip = (backend == "vits") if strip_punctuation is None else bool(strip_punctuation)

        if chunk_sentences:
            chunks = split_khmer_sentences(text, strip_punctuation=should_strip)
            cleaned = " ".join(chunks)
        else:
            cleaned = clean_khmer_text(text, strip_punctuation=should_strip)
            chunks = [cleaned] if cleaned else []

        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        oov_chars = find_oov_characters(cleaned) if backend == "vits" else []

        if seed is not None:
            set_seed(seed)

        if backend == "vits":
            # Preserve original VITS generation parameters and restore after inference
            prev_speaking_rate = getattr(self.model.config, "speaking_rate", 1.0)
            prev_noise_scale = getattr(self.model.config, "noise_scale", 0.667)
            prev_noise_dur = getattr(self.model.config, "noise_scale_duration", 0.8)

            self.model.config.speaking_rate = float(speaking_rate)
            self.model.config.noise_scale = float(noise_scale)
            self.model.config.noise_scale_duration = float(noise_scale_duration)

        sr = self.sampling_rate
        pause_samples = int(round(pause_sec * sr)) if (pause_sec > 0 and sr > 0) else 0
        silence = np.zeros(pause_samples, dtype=np.float32) if pause_samples > 0 else None

        try:
            parts: list[np.ndarray] = []
            elapsed = 0.0
            for idx, chunk in enumerate(chunks):
                chunk_wav, chunk_sec = self._synthesize_chunk(
                    chunk,
                    speaker_id=speaker_id,
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text,
                )
                elapsed += chunk_sec
                if idx > 0 and silence is not None:
                    parts.append(silence)
                parts.append(chunk_wav)
        finally:
            if backend == "vits":
                self.model.config.speaking_rate = prev_speaking_rate
                self.model.config.noise_scale = prev_noise_scale
                self.model.config.noise_scale_duration = prev_noise_dur

        waveform = parts[0] if len(parts) == 1 else np.concatenate(parts)
        # Re-read sr in case F5-TTS updated _override_sr during synthesis
        sr = self.sampling_rate
        duration_sec = float(len(waveform)) / float(sr) if sr > 0 else 0.0
        rtf = (elapsed / duration_sec) if duration_sec > 0 else 0.0

        return SynthesisResult(
            waveform=waveform,
            sampling_rate=sr,
            duration_sec=duration_sec,
            inference_time_sec=elapsed,
            rtf=rtf,
            cleaned_text=cleaned,
            oov_chars=oov_chars,
            model_source=self.model_source,
        )
