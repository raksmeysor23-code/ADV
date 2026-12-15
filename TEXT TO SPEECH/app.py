"""Streamlit web application for Khmer Text-to-Speech (Model A vs Model B)."""

from __future__ import annotations

import csv
import html
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    ALTERNATIVE_HF_MODELS,
    BASE_MODEL_ID,
    DEFAULT_BASELINE_MODEL_DIR,
    DEFAULT_FINETUNED_MODEL_DIR,
    DEFAULT_FINETUNED_MODEL_ID,
    SAMPLE_KHMER_SENTENCES,
)
from src.evaluate import aggregate_mos_scores
from src.text_utils import clean_khmer_text, find_oov_characters
from src.tts_engine import KhmerTTSEngine, detect_backend, is_valid_model_dir, waveform_to_wav_bytes

st.set_page_config(
    page_title="Khmer Text-to-Speech",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MODE_A = "Original (Model A)"
MODE_B = "Fine-tuned (Model B)"
MODE_BOTH = "Compare A and B"

DEFAULT_SETTINGS = {
    "speaking_rate": 1.0,
    "noise_scale": 0.667,
    "noise_scale_duration": 0.8,
    "strip_punctuation": True,
    "chunk_sentences": True,
    "seed": 42,
}

MAX_INPUT_CHARS = 2000

# "owner/name" with no leading slash or dot, as used by Hugging Face repo IDs.
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")

# Colours: Model A is blue, Model B is amber, so each model is recognisable
# in the header, the result cards and the evaluation table.
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Noto+Sans+Khmer:wght@400;500;600&display=swap');

:root {
  --ink: #14213D;
  --muted: #5B6677;
  --line: #D9E0EA;
  --panel: #FFFFFF;
  --model-a: #2F5DA8;
  --model-a-soft: #E3EBF7;
  --model-b: #B2601A;
  --model-b-soft: #F8EBDD;
  --ok: #2E7D57;
  --warn: #B26A00;
}

html, body, [class*="css"], .stApp {
  font-family: 'IBM Plex Sans', 'Noto Sans Khmer', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 1120px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}

/* Header */
.app-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  flex-wrap: wrap;
  padding-bottom: 1.25rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid var(--line);
}
.app-header h1 {
  margin: 0 0 .35rem 0;
  padding: 0;
  font-size: 2rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--ink);
}
.app-header p {
  margin: 0;
  max-width: 46rem;
  color: var(--muted);
  font-size: 1rem;
  line-height: 1.55;
}
.chips { display: flex; gap: .5rem; flex-wrap: wrap; }
.chip {
  display: inline-flex;
  align-items: center;
  gap: .45rem;
  padding: .35rem .75rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--panel);
  font-size: .85rem;
  color: var(--ink);
  white-space: nowrap;
}
.chip .dot { width: .55rem; height: .55rem; border-radius: 50%; background: var(--muted); }
.chip.ready .dot { background: var(--ok); }
.chip.missing .dot { background: var(--warn); }
.chip .state { color: var(--muted); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: .6rem 0; font-weight: 500; }

/* Khmer text input */
.stTextArea textarea {
  font-family: 'Noto Sans Khmer', 'Khmer OS', 'Leelawadee UI', sans-serif;
  font-size: 1.2rem;
  line-height: 1.9;
  background: var(--panel);
}
.khmer-preview {
  font-family: 'Noto Sans Khmer', 'Khmer OS', 'Leelawadee UI', sans-serif;
  font-size: 1.1rem;
  line-height: 1.9;
  padding: .6rem .9rem;
  background: #F4F6F9;
  border: 1px solid var(--line);
  border-radius: 6px;
}
.input-status { font-size: .875rem; color: var(--muted); margin: -.25rem 0 .9rem 0; }
.input-status .ok { color: var(--ok); }
.input-status .warn { color: var(--warn); }

/* Result cards */
.card-head { display: flex; align-items: center; gap: .6rem; margin-bottom: .1rem; }
.card-title { font-size: 1.1rem; font-weight: 600; color: var(--ink); }
.tag {
  padding: .1rem .55rem;
  border-radius: 4px;
  font-size: .8rem;
  font-weight: 600;
}
.tag-a { background: var(--model-a-soft); color: var(--model-a); }
.tag-b { background: var(--model-b-soft); color: var(--model-b); }

[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }

.settings-note { color: var(--muted); font-size: .85rem; margin-top: .5rem; }

.stButton > button[kind="primary"], .stDownloadButton > button {
  font-weight: 500;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
  outline: 2px solid var(--model-a);
  outline-offset: 2px;
}

.section-label { font-weight: 600; color: var(--ink); margin: 1.1rem 0 .35rem 0; }
</style>
"""


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelSpec:
    """Describes one selectable model in the UI."""

    key: str  # "a" or "b"
    title: str
    source: str
    available: bool
    unavailable_reason: str = ""


@st.cache_resource(show_spinner=False)
def load_engine(model_source: str) -> KhmerTTSEngine:
    """Cache loaded TTS models across Streamlit reruns."""
    return KhmerTTSEngine(model_source)


def _display_source(source: str) -> str:
    """Show a Hugging Face ID as-is and local checkpoints by folder name."""
    path = Path(source)
    return f"local checkpoint `{path.name}`" if path.exists() else f"`{source}`"


def _default_model_source(env_var: str, local_dir: Path, fallback_id: str) -> str:
    """Use env/local checkpoint if valid (or an HF repo ID), otherwise fall back to Hugging Face."""
    candidate = os.environ.get(env_var, str(local_dir))
    if is_valid_model_dir(candidate) or _HF_REPO_ID.match(candidate):
        return candidate
    return fallback_id


def _resolve_model_a(source: str | None = None) -> ModelSpec:
    if source is None:
        env_baseline = os.environ.get("BASELINE_MODEL_PATH", str(DEFAULT_BASELINE_MODEL_DIR))
        source = env_baseline if is_valid_model_dir(env_baseline) else BASE_MODEL_ID
    title = "Original pretrained model" if source == BASE_MODEL_ID or Path(source) == DEFAULT_BASELINE_MODEL_DIR else "Model A"
    if is_valid_model_dir(source) or _HF_REPO_ID.match(source):
        return ModelSpec("a", title, source, available=True)
    return ModelSpec(
        "a", title, source, False,
        f"Model source `{source}` is neither a valid local checkpoint nor a Hugging Face `owner/repo` ID.",
    )


def _resolve_model_b(source: str) -> ModelSpec:
    title = "Fine-tuned / Comparison model"
    if is_valid_model_dir(source):
        return ModelSpec("b", title, source, available=True)

    path = Path(source)
    if path.exists():
        return ModelSpec(
            "b", title, source, False,
            f"The folder `{source}` exists but is missing `config.json` or the model weights "
            "(`model.safetensors` or `pytorch_model.bin`).",
        )
    if _HF_REPO_ID.match(source):  # treated as a Hugging Face repo ID
        return ModelSpec("b", title, source, available=True)
    return ModelSpec(
        "b", title, source, False,
        "No fine-tuned checkpoint was found. Fine-tune the model in Colab and place it in "
        f"`{DEFAULT_FINETUNED_MODEL_DIR}`, or choose a Hugging Face preset under Model sources.",
    )


# --------------------------------------------------------------------------- #
# Layout pieces
# --------------------------------------------------------------------------- #


def _render_header(model_a: ModelSpec, model_b: ModelSpec) -> None:
    a_state = "Local copy" if is_valid_model_dir(model_a.source) else ("Downloads on first use" if model_a.available else "Not found")
    a_class = "ready" if model_a.available else "missing"
    b_state = "Ready" if model_b.available else "Not installed"
    b_class = "ready" if model_b.available else "missing"
    st.markdown(
        f"""
        <div class="app-header">
          <div>
            <h1>Khmer text-to-speech</h1>
            <p>Type Khmer text, listen to it, and compare Hugging Face Khmer TTS models
            (MMS-TTS VITS, SeamlessM4T v2, VoxPocket, F5-TTS, or your fine-tuned voice).</p>
          </div>
          <div class="chips">
            <span class="chip {a_class}"><span class="dot"></span><strong>Model A</strong>
              <span class="state">{html.escape(a_state)}</span></span>
            <span class="chip {b_class}"><span class="dot"></span><strong>Model B</strong>
              <span class="state">{html.escape(b_state)}</span></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _reset_settings() -> None:
    for name, value in DEFAULT_SETTINGS.items():
        st.session_state[f"setting_{name}"] = value


def _set_example(sentence: str) -> None:
    st.session_state["khmer_input"] = sentence


def _render_settings() -> dict:
    """Voice settings and model sources. Returns the synthesis parameters."""
    for name, value in DEFAULT_SETTINGS.items():
        st.session_state.setdefault(f"setting_{name}", value)

    with st.expander("Voice settings"):
        c1, c2, c3 = st.columns(3)
        c1.slider(
            "Speaking rate", 0.7, 1.4, step=0.05, key="setting_speaking_rate",
            help="Values above 1 speak faster, below 1 slower.",
        )
        c2.slider(
            "Expressiveness", 0.1, 1.0, step=0.05, key="setting_noise_scale",
            help="VITS noise_scale. Higher values add more variation to the voice.",
        )
        c3.slider(
            "Rhythm variation", 0.1, 1.0, step=0.05, key="setting_noise_scale_duration",
            help="VITS noise_scale_duration. Higher values vary the timing of sounds more.",
        )
        c4, c5, c6 = st.columns(3)
        c4.checkbox(
            "Remove unsupported punctuation", key="setting_strip_punctuation",
            help="The MMS Khmer vocabulary has no entries for most punctuation marks.",
        )
        c5.checkbox(
            "Synthesize sentence by sentence", key="setting_chunk_sentences",
            help="Splits long text at the Khmer full stop (។) and joins the audio with short pauses.",
        )
        c6.number_input(
            "Random seed", 0, 99999, step=1, key="setting_seed",
            help="Use the same seed to reproduce the same audio.",
        )
        st.button("Reset to defaults", on_click=_reset_settings)

    with st.expander("Model sources"):
        preset_ids = [m["id"] for m in ALTERNATIVE_HF_MODELS]
        preset_labels = {m["id"]: f"{m['label']} — {m['id']}" for m in ALTERNATIVE_HF_MODELS}

        a_options = ["Default (local baseline or facebook/mms-tts-khm)"] + preset_ids + ["Custom path / HF repo ID"]
        a_choice = st.selectbox(
            "Model A source",
            options=a_options,
            key="model_a_preset",
            format_func=lambda x: preset_labels.get(x, x),
        )
        if a_choice == "Default (local baseline or facebook/mms-tts-khm)":
            st.session_state["model_a_source"] = _default_model_source(
                "BASELINE_MODEL_PATH", DEFAULT_BASELINE_MODEL_DIR, BASE_MODEL_ID
            )
        elif a_choice == "Custom path / HF repo ID":
            st.text_input("Model A custom path or Hugging Face repo ID", key="model_a_source")
        else:
            st.session_state["model_a_source"] = a_choice

        b_default_label = f"Default (local fine-tuned or {DEFAULT_FINETUNED_MODEL_ID})"
        b_options = [b_default_label] + [m["id"] for m in ALTERNATIVE_HF_MODELS if m["id"] != BASE_MODEL_ID] + ["Custom path / HF repo ID"]
        b_choice = st.selectbox(
            "Model B source (compare with another HF model or fine-tuned checkpoint)",
            options=b_options,
            key="model_b_preset",
            format_func=lambda x: preset_labels.get(x, x),
        )
        if b_choice == b_default_label:
            st.session_state["model_b_source"] = _default_model_source(
                "FINETUNED_MODEL_PATH", DEFAULT_FINETUNED_MODEL_DIR, DEFAULT_FINETUNED_MODEL_ID
            )
        elif b_choice == "Custom path / HF repo ID":
            st.text_input(
                "Model B custom path or Hugging Face repo ID",
                key="model_b_source",
                help="For example `models/mms-tts-khm-finetuned` or `facebook/seamless-m4t-v2-large`.",
            )
        else:
            st.session_state["model_b_source"] = b_choice

        active_backends = {
            detect_backend(st.session_state.get("model_a_source", BASE_MODEL_ID)),
            detect_backend(st.session_state.get("model_b_source", str(DEFAULT_FINETUNED_MODEL_DIR))),
        }
        speaker_id = 0
        ref_audio_path = None
        ref_text = None
        if "seamless_m4t" in active_backends:
            speaker_id = int(
                st.number_input("SeamlessM4T Speaker ID", min_value=0, max_value=200, value=0, step=1, key="setting_speaker_id")
            )
        if "voxcpm" in active_backends or "f5_tts" in active_backends:
            st.caption("Zero-shot voice cloning options (required for F5-TTS, optional for VoxPocket):")
            uploaded_ref = st.file_uploader("Reference voice WAV (5–15s)", type=["wav"], key="ref_audio_upload")
            if uploaded_ref is not None:
                tmp_ref = Path(tempfile.gettempdir()) / "khmer_tts_ref_voice.wav"
                tmp_ref.write_bytes(uploaded_ref.getvalue())
                ref_audio_path = str(tmp_ref)
            ref_text = st.text_input("Reference audio Khmer transcript", key="ref_audio_text") or None

    return {
        "speaking_rate": st.session_state["setting_speaking_rate"],
        "noise_scale": st.session_state["setting_noise_scale"],
        "noise_scale_duration": st.session_state["setting_noise_scale_duration"],
        "strip_punctuation": st.session_state["setting_strip_punctuation"],
        "chunk_sentences": st.session_state["setting_chunk_sentences"],
        "seed": int(st.session_state["setting_seed"]),
        "speaker_id": speaker_id,
        "ref_audio_path": ref_audio_path,
        "ref_text": ref_text,
    }


# --------------------------------------------------------------------------- #
# Synthesis and result cards
# --------------------------------------------------------------------------- #


def _synthesize(spec: ModelSpec, text: str, params: dict) -> dict:
    """Run one model and return a plain dict that can be stored in session state."""
    card = {"key": spec.key, "title": spec.title, "source": spec.source, "error": None}
    if not spec.available:
        card["error"] = spec.unavailable_reason
        return card
    try:
        engine = load_engine(spec.source)
        synth_params = dict(params)
        if getattr(engine, "backend", "vits") != "vits":
            # Non-VITS models preserve Khmer punctuation for better prosody
            synth_params["strip_punctuation"] = False
        result = engine.synthesize(text=text, **synth_params)
    except Exception as exc:  # surface a readable message instead of a stack trace
        card["error"] = (
            f"Speech could not be generated with this model: {exc}. "
            "Check your internet connection if the model is still downloading, "
            "or check the model folder."
        )
        return card

    card.update(
        wav=waveform_to_wav_bytes(result.waveform, result.sampling_rate),
        inference_sec=result.inference_time_sec,
        duration_sec=result.duration_sec,
        rtf=result.rtf,
    )
    return card


def _render_card(card: dict) -> None:
    with st.container(border=True):
        st.markdown(
            f'<div class="card-head"><span class="tag tag-{card["key"]}">'
            f'Model {card["key"].upper()}</span>'
            f'<span class="card-title">{html.escape(card["title"])}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Source: {_display_source(card['source'])}")

        if card["error"]:
            st.warning(card["error"])
            return

        st.audio(card["wav"], format="audio/wav")
        m1, m2, m3 = st.columns(3)
        m1.metric("Audio length", f"{card['duration_sec']:.2f} s")
        m2.metric("Generation time", f"{card['inference_sec']:.2f} s")
        m3.metric(
            "Real-time factor", f"{card['rtf']:.2f}x",
            help="Generation time divided by audio length. Below 1.0 means faster than real time.",
        )
        st.download_button(
            "Download WAV",
            data=card["wav"],
            file_name=f"khmer_tts_model_{card['key']}.wav",
            mime="audio/wav",
            key=f"download_{card['key']}",
            use_container_width=True,
        )


def _render_results(results: dict) -> None:
    st.markdown('<div class="section-label">Results</div>', unsafe_allow_html=True)
    cards = results["cards"]
    if len(cards) == 1:
        _render_card(cards[0])
    else:
        left, right = st.columns(2)
        with left:
            _render_card(cards[0])
        with right:
            _render_card(cards[1])

    p = results["params"]
    st.markdown(
        f'<div class="settings-note">Generated with speaking rate {p["speaking_rate"]:.2f}, '
        f'expressiveness {p["noise_scale"]:.2f}, rhythm variation {p["noise_scale_duration"]:.2f}, '
        f'seed {p["seed"]}.</div>',
        unsafe_allow_html=True,
    )


def _render_synthesis_tab(model_a: ModelSpec, model_b: ModelSpec) -> None:
    mode = st.radio(
        "Model", [MODE_A, MODE_B, MODE_BOTH], horizontal=True, key="mode",
        help="Model A is Meta's pretrained facebook/mms-tts-khm. Model B is fine-tuned on a single DDD Cambodia speaker.",
    )

    st.session_state.setdefault("khmer_input", SAMPLE_KHMER_SENTENCES[0])

    st.markdown('<div class="section-label">Text</div>', unsafe_allow_html=True)
    example_cols = st.columns(len(SAMPLE_KHMER_SENTENCES) + 2)
    example_cols[0].markdown("<div style='padding-top:.45rem;color:#5B6677'>Examples</div>", unsafe_allow_html=True)
    for i, sentence in enumerate(SAMPLE_KHMER_SENTENCES):
        example_cols[i + 1].button(
            f"Example {i + 1}", key=f"example_{i}", on_click=_set_example, args=(sentence,),
            help=sentence, use_container_width=True,
        )

    input_text = st.text_area(
        "Khmer text", key="khmer_input", height=130, max_chars=MAX_INPUT_CHARS,
        placeholder="សូមបញ្ចូលអត្ថបទភាសាខ្មែរនៅទីនេះ...", label_visibility="collapsed",
    )

    params = _render_settings()
    model_a = _resolve_model_a(st.session_state["model_a_source"])
    model_b = _resolve_model_b(st.session_state["model_b_source"])

    selected_specs = [model_a] if mode == MODE_A else ([model_b] if mode == MODE_B else [model_a, model_b])
    uses_vits = any(detect_backend(s.source) == "vits" for s in selected_specs)
    effective_strip = params["strip_punctuation"] if uses_vits else False
    cleaned = clean_khmer_text(input_text, strip_punctuation=effective_strip)
    oov = find_oov_characters(cleaned) if uses_vits else []
    char_count = len(input_text.strip())
    if not cleaned:
        status = '<span class="warn">Enter some Khmer text to continue.</span>'
    elif oov:
        status = (
            f'<span class="warn">{len(oov)} unsupported character(s) will be replaced with an '
            "unknown token. Open the preview below to review them.</span>"
        )
    else:
        status = '<span class="ok">All characters are supported by the selected model(s).</span>'
    st.markdown(f'<div class="input-status">{char_count} characters. {status}</div>', unsafe_allow_html=True)

    with st.expander("Preview normalized text"):
        st.markdown(
            f'<div class="khmer-preview">{html.escape(cleaned) or "(empty)"}</div>',
            unsafe_allow_html=True,
        )
        if oov:
            st.caption("Unsupported characters: " + " ".join(f"`{c}`" for c in oov))

    if st.button("Generate speech", type="primary", disabled=not cleaned):
        if mode == MODE_A:
            specs = [model_a]
        elif mode == MODE_B:
            specs = [model_b]
        else:
            specs = [model_a, model_b]

        with st.spinner("Generating speech. The first run loads the model and can take up to 30 seconds."):
            cards = [_synthesize(spec, input_text, params) for spec in specs]
        st.session_state["results"] = {"cards": cards, "params": params}

    if "results" in st.session_state:
        _render_results(st.session_state["results"])


# --------------------------------------------------------------------------- #
# Blind MOS listening test
# --------------------------------------------------------------------------- #

_MOS_FIELDNAMES = [
    "blind_id",
    "audio_path",
    "reference_text",
    "naturalness_1_to_5",
    "pronunciation_1_to_5",
    "clarity_1_to_5",
    "notes",
]


def _load_mos_rows(sheet_path: Path) -> list[dict[str, str]]:
    """Load blind MOS listening rows from CSV."""
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _save_mos_rows(sheet_path: Path, rows: list[dict[str, str]]) -> None:
    """Persist blind MOS ratings back to CSV."""
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_MOS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in _MOS_FIELDNAMES})


def _resolve_mos_audio_path(raw_audio_path: str, eval_dir: Path) -> Path:
    """Resolve cross-platform (Windows/POSIX) audio paths relative to eval_dir."""
    normalized = raw_audio_path.replace("\\", "/").strip()
    candidate = Path(normalized)
    if candidate.is_file():
        return candidate
    rel_to_parent = eval_dir.parent / normalized
    if rel_to_parent.is_file():
        return rel_to_parent
    return eval_dir / normalized


def _is_row_rated(row: dict[str, str]) -> bool:
    return all(
        (row.get(col) or "").strip() != ""
        for col in ("naturalness_1_to_5", "pronunciation_1_to_5", "clarity_1_to_5")
    )


def _parse_score(val: str) -> int:
    try:
        return max(1, min(5, int(float(val))))
    except (TypeError, ValueError):
        return 3


def _render_mos_tab() -> None:
    """Interactive blind MOS listening and scoring workflow for eval_outputs."""
    eval_dir = Path(os.environ.get("EVAL_OUTPUTS_DIR", "eval_outputs"))
    sheet_path = eval_dir / "mos_listening_sheet.csv"
    key_path = eval_dir / "mos_answer_key.json"

    st.markdown(
        "Listen to each anonymized clip and rate it from 1 (poor) to 5 (excellent). "
        "You will not see which model produced a clip until you reveal the results."
    )

    if not sheet_path.is_file():
        st.info(
            f"The listening sheet `{sheet_path}` was not found. Generate it by running "
            "`python -m src.evaluate --test-csv data/processed/test.csv`."
        )
        return

    rows = _load_mos_rows(sheet_path)
    if not rows:
        st.warning("The listening sheet is empty.")
        return

    rated_count = sum(1 for r in rows if _is_row_rated(r))
    st.progress(rated_count / len(rows), text=f"{rated_count} of {len(rows)} clips rated")

    if "mos_idx" not in st.session_state:
        st.session_state["mos_idx"] = next((i for i, r in enumerate(rows) if not _is_row_rated(r)), 0)

    labels = [f"{r['blind_id']} ({'rated' if _is_row_rated(r) else 'not rated'})" for r in rows]
    current_idx = min(int(st.session_state["mos_idx"]), len(rows) - 1)
    selected_idx = st.selectbox(
        "Clip", options=list(range(len(rows))), index=current_idx, format_func=lambda i: labels[i],
    )
    st.session_state["mos_idx"] = selected_idx
    row = rows[selected_idx]

    with st.container(border=True):
        st.caption(f"Clip {row['blind_id']}")
        st.markdown(
            f'<div class="khmer-preview">{html.escape(row.get("reference_text", ""))}</div>',
            unsafe_allow_html=True,
        )
        audio_file = _resolve_mos_audio_path(row.get("audio_path", ""), eval_dir)
        if audio_file.is_file():
            st.audio(audio_file.read_bytes(), format="audio/wav")
        else:
            st.warning(f"Audio file not found: `{audio_file}`")

        c1, c2, c3 = st.columns(3)
        nat = c1.slider("Naturalness", 1, 5, _parse_score(row.get("naturalness_1_to_5", "")), key=f"nat_{row['blind_id']}")
        pron = c2.slider("Pronunciation", 1, 5, _parse_score(row.get("pronunciation_1_to_5", "")), key=f"pron_{row['blind_id']}")
        clar = c3.slider("Clarity", 1, 5, _parse_score(row.get("clarity_1_to_5", "")), key=f"clar_{row['blind_id']}")
        notes = st.text_input("Notes (optional)", value=row.get("notes", ""), key=f"notes_{row['blind_id']}")

    b1, b2, b3 = st.columns([1, 2, 1])
    if b1.button("Previous", use_container_width=True, disabled=selected_idx == 0):
        st.session_state["mos_idx"] = selected_idx - 1
        st.rerun()

    if b2.button("Save rating and continue", type="primary", use_container_width=True):
        rows[selected_idx]["naturalness_1_to_5"] = str(nat)
        rows[selected_idx]["pronunciation_1_to_5"] = str(pron)
        rows[selected_idx]["clarity_1_to_5"] = str(clar)
        rows[selected_idx]["notes"] = notes
        _save_mos_rows(sheet_path, rows)
        next_unrated = next(
            (i for i in range(selected_idx + 1, len(rows)) if not _is_row_rated(rows[i])),
            min(selected_idx + 1, len(rows) - 1),
        )
        st.session_state["mos_idx"] = next_unrated
        st.rerun()

    if b3.button("Next", use_container_width=True, disabled=selected_idx >= len(rows) - 1):
        st.session_state["mos_idx"] = selected_idx + 1
        st.rerun()

    st.divider()
    with st.expander("Reveal results by model", expanded=rated_count == len(rows)):
        if not key_path.is_file():
            st.warning(f"The answer key `{key_path}` was not found.")
        elif rated_count == 0:
            st.info("Rate at least one clip to see average scores.")
        else:
            summary = aggregate_mos_scores(sheet_path, key_path)
            table_rows = []
            for model_label, metrics in summary.items():
                overall = metrics.get("overall", {})
                table_rows.append(
                    {
                        "Model": model_label,
                        "Clips rated": overall.get("count", 0),
                        "Naturalness": metrics["naturalness"]["mean"],
                        "Pronunciation": metrics["pronunciation"]["mean"],
                        "Clarity": metrics["clarity"]["mean"],
                        "Overall MOS": overall.get("mean"),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #


def _render_about_tab() -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("#### Models")
        st.markdown(
            "- **Model A** is Meta's `facebook/mms-tts-khm`, a VITS model trained for Khmer as part "
            "of the Massively Multilingual Speech project.\n"
            "- **Model B** is the same model fine-tuned on recordings of one speaker from the "
            "DDD Cambodia Khmer speech dataset.\n"
            "- Both models produce 16 kHz mono audio."
        )
        st.markdown("#### Reading the metrics")
        st.markdown(
            "- **Audio length** is the duration of the generated speech.\n"
            "- **Generation time** is how long the model took to produce it.\n"
            "- **Real-time factor** is generation time divided by audio length. A value below 1.0 "
            "means the model generates speech faster than it plays."
        )
    with right:
        st.markdown("#### Data and attribution")
        st.markdown(
            "Fine-tuning data comes from the Digital Divide Data (DDD) Cambodia Khmer speech "
            "dataset, released under CC BY-SA 4.0."
        )
        st.markdown("#### Project team")
        st.markdown(
            "Group 5, FIE\n\n"
            "- Taing Korngmeng: model fine-tuning\n"
            "- Sroeun Bunnarith: data preparation and evaluation\n"
            "- Sor Raksmey: web application and deployment"
        )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)

    st.session_state.setdefault(
        "model_a_source",
        _default_model_source("BASELINE_MODEL_PATH", DEFAULT_BASELINE_MODEL_DIR, BASE_MODEL_ID),
    )
    st.session_state.setdefault(
        "model_b_source",
        _default_model_source("FINETUNED_MODEL_PATH", DEFAULT_FINETUNED_MODEL_DIR, DEFAULT_FINETUNED_MODEL_ID),
    )
    model_a = _resolve_model_a(st.session_state["model_a_source"])
    model_b = _resolve_model_b(st.session_state["model_b_source"])

    _render_header(model_a, model_b)

    tab_synth, tab_mos, tab_about = st.tabs(["Synthesize", "Listening test", "About"])
    with tab_synth:
        _render_synthesis_tab(model_a, model_b)
    with tab_mos:
        _render_mos_tab()
    with tab_about:
        _render_about_tab()


if __name__ == "__main__":
    main()
