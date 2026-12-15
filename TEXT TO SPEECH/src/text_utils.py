"""Khmer text cleaning, normalization, and vocabulary validation utilities."""

from __future__ import annotations

import re
import unicodedata

# Exact character set from facebook/mms-tts-khm vocab.json (74 tokens)
MMS_KHM_VOCAB_CHARS: frozenset[str] = frozenset(
    [
        " ", "-", "1", "_", "q",
        "ក", "ខ", "គ", "ឃ", "ង",
        "ច", "ឆ", "ជ", "ឈ", "ញ",
        "ដ", "ឋ", "ឌ", "ណ", "ត",
        "ថ", "ទ", "ធ", "ន", "ប",
        "ផ", "ព", "ភ", "ម", "យ",
        "រ", "ល", "វ", "ស", "ហ",
        "ឡ", "អ", "ឥ", "ឧ", "ឪ",
        "ឫ", "ឬ", "ឭ", "ឮ", "ឯ", "ឱ",
        "ា", "ិ", "ី", "ឹ", "ឺ", "ុ", "ូ", "ួ",
        "ើ", "ឿ", "ៀ", "េ", "ែ", "ៃ", "ោ", "ៅ",
        "ំ", "ះ", "ៈ", "៉", "៊", "់", "៌", "៍", "៎", "៏", "័", "្",
    ]
)

# Common Khmer & Latin punctuation marks to optionally normalize/strip before synthesis
_KHMER_PUNCTUATION_RE = re.compile(r"[។៕៖ៗ៘៙៚,.!?;:\"'“”‘’()\[\]{}«»]+")
_SENTENCE_SPLIT_RE = re.compile(r"[។៕!?\n]+")
_INVISIBLE_SPACE_RE = re.compile(r"[\u200b]")
_INVISIBLE_DROP_RE = re.compile(r"[\ufeff\u200c\u200d\u00ad]")
_MULTI_SPACE_RE = re.compile(r"\s+")

_KHMER_TO_ASCII_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_KHMER_ONES = ["", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_KHMER_TENS = ["", "ដប់", "ម្ភៃ", "សាមសិប", "សែសិប", "ហាសិប", "ហុកសិប", "ចិតសិប", "ប៉ែតសិប", "កៅសិប"]
_KHMER_DIGIT_WORDS = ["សូន្យ"] + _KHMER_ONES[1:]

_NUMBER_RANGE_RE = re.compile(r"(?<![\d០-៩.])([\d០-៩]+(?:,[\d០-៩]{3})*)\s*[-–—]\s*([\d០-៩]+(?:,[\d០-៩]{3})*)(?![\d០-៩.])")
_NUMBER_PERCENT_RE = re.compile(r"([\d០-៩]+(?:,[\d០-៩]{3})*(?:\.[\d០-៩]+)?)\s*%")
_NUMBER_TOKEN_RE = re.compile(r"[\d០-៩]+(?:,[\d០-៩]{3})*(?:\.[\d០-៩]+)?")


def _int_to_khmer_words(n: int) -> str:
    """Convert a non-negative integer into standard Khmer number words."""
    if n == 0:
        return "សូន្យ"
    if n < 10:
        return _KHMER_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _KHMER_TENS[tens] + _KHMER_ONES[rem]
    if n < 1_000:
        hundreds, rem = divmod(n, 100)
        return f"{_KHMER_ONES[hundreds]}រយ{_int_to_khmer_words(rem) if rem else ''}"
    if n < 10_000:
        thousands, rem = divmod(n, 1_000)
        return f"{_KHMER_ONES[thousands]}ពាន់{_int_to_khmer_words(rem) if rem else ''}"
    if n < 100_000:
        ten_thousands, rem = divmod(n, 10_000)
        return f"{_KHMER_ONES[ten_thousands]}ម៉ឺន{_int_to_khmer_words(rem) if rem else ''}"
    if n < 1_000_000:
        hundred_thousands, rem = divmod(n, 100_000)
        return f"{_KHMER_ONES[hundred_thousands]}សែន{_int_to_khmer_words(rem) if rem else ''}"
    if n < 1_000_000_000:
        millions, rem = divmod(n, 1_000_000)
        return f"{_int_to_khmer_words(millions)}លាន{_int_to_khmer_words(rem) if rem else ''}"
    if n < 1_000_000_000_000:
        billions, rem = divmod(n, 1_000_000_000)
        return f"{_int_to_khmer_words(billions)}ពាន់លាន{_int_to_khmer_words(rem) if rem else ''}"
    return " ".join(_KHMER_DIGIT_WORDS[int(ch)] for ch in str(n))


def _number_str_to_khmer(raw_num: str) -> str:
    """Convert a Khmer or Arabic numeric string (integer, decimal, or leading-zero code) to words."""
    ascii_num = raw_num.translate(_KHMER_TO_ASCII_DIGITS).replace(",", "")
    if "." in ascii_num:
        int_part, frac_part = ascii_num.split(".", 1)
        int_words = _number_str_to_khmer(int_part) if int_part else "សូន្យ"
        frac_words = " ".join(_KHMER_DIGIT_WORDS[int(ch)] for ch in frac_part)
        return f"{int_words} ចុច {frac_words}".strip()
    if len(ascii_num) > 1 and ascii_num.startswith("0"):
        return " ".join(_KHMER_DIGIT_WORDS[int(ch)] for ch in ascii_num)
    return _int_to_khmer_words(int(ascii_num))


def normalize_khmer_numbers(text: str) -> str:
    """Replace Khmer and Arabic numbers, ranges, and percentages with spoken Khmer words."""
    if not text:
        return ""

    text = _NUMBER_RANGE_RE.sub(
        lambda m: f" {_number_str_to_khmer(m.group(1))} ដល់ {_number_str_to_khmer(m.group(2))} ",
        text,
    )
    text = _NUMBER_PERCENT_RE.sub(
        lambda m: f" {_number_str_to_khmer(m.group(1))} ភាគរយ ",
        text,
    )
    text = _NUMBER_TOKEN_RE.sub(lambda m: f" {_number_str_to_khmer(m.group(0))} ", text)
    return text


def clean_khmer_text(
    text: str,
    strip_punctuation: bool = False,
    normalize_numbers: bool = True,
) -> str:
    """Normalize and clean Khmer text for MMS-TTS inference and dataset preparation.

    Steps:
    1. Apply Unicode NFC normalization.
    2. Replace zero-width spaces (U+200B) with standard spaces so word boundaries
       align with the MMS-TTS Khmer vocabulary.
    3. Remove BOM / zero-width joiners / soft hyphens.
    4. Optionally convert Khmer and Arabic digits/ranges/percentages into Khmer words.
    5. Optionally replace punctuation with spaces (useful for strict vocab matching).
    6. Collapse repeated whitespace and trim leading/trailing spaces.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = _INVISIBLE_SPACE_RE.sub(" ", normalized)
    normalized = _INVISIBLE_DROP_RE.sub("", normalized)
    if normalize_numbers:
        normalized = normalize_khmer_numbers(normalized)
    if strip_punctuation:
        normalized = _KHMER_PUNCTUATION_RE.sub(" ", normalized)
    normalized = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    return normalized


def split_khmer_sentences(
    text: str,
    strip_punctuation: bool = True,
    normalize_numbers: bool = True,
    max_chars: int = 220,
) -> list[str]:
    """Split long Khmer text into clean sentence chunks for stable VITS synthesis."""
    precleaned = clean_khmer_text(
        text,
        strip_punctuation=False,
        normalize_numbers=normalize_numbers,
    )
    if not precleaned:
        return []

    chunks: list[str] = []
    for raw_part in _SENTENCE_SPLIT_RE.split(precleaned):
        part = clean_khmer_text(
            raw_part,
            strip_punctuation=strip_punctuation,
            normalize_numbers=False,
        )
        if not part:
            continue
        if len(part) <= max_chars:
            chunks.append(part)
            continue

        # Fallback wrap on word spaces for very long sentences without ។
        words = part.split(" ")
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= max_chars or not current:
                current = candidate
            else:
                chunks.append(current)
                current = word
        if current:
            chunks.append(current)

    return chunks


def find_oov_characters(text: str) -> list[str]:
    """Return sorted unique characters in `text` missing from facebook/mms-tts-khm vocab."""
    cleaned = clean_khmer_text(text, strip_punctuation=False)
    oov = {ch for ch in cleaned if ch not in MMS_KHM_VOCAB_CHARS}
    return sorted(oov)
