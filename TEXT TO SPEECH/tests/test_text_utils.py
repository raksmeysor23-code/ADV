"""Unit tests for Khmer text normalization and vocabulary checking."""

from src.text_utils import (
    clean_khmer_text,
    find_oov_characters,
    normalize_khmer_numbers,
    split_khmer_sentences,
)


def test_clean_khmer_text_normalizes_zero_width_space_and_whitespace() -> None:
    raw = "  \ufeffសួស្តី\u200bអ្នក\u200cទាំងអស់គ្នា   ។  "
    cleaned = clean_khmer_text(raw, strip_punctuation=True)
    assert cleaned == "សួស្តី អ្នកទាំងអស់គ្នា"


def test_clean_khmer_text_preserves_punctuation_when_requested() -> None:
    raw = "សួស្តីអ្នកទាំងអស់គ្នា។"
    assert clean_khmer_text(raw, strip_punctuation=False) == "សួស្តីអ្នកទាំងអស់គ្នា។"


def test_find_oov_characters_identifies_non_vocab_chars() -> None:
    # Standard Khmer words have zero OOV characters once punctuation is stripped
    cleaned = clean_khmer_text("សួស្តីអ្នកទាំងអស់គ្នា។", strip_punctuation=True)
    assert find_oov_characters(cleaned) == []

    # Punctuation and Latin/digits outside the 74-char MMS vocab are flagged
    assert "។" in find_oov_characters("សួស្តី។")
    assert "A" in find_oov_characters("សួស្តី A")


def test_clean_khmer_text_normalizes_khmer_and_arabic_numbers() -> None:
    assert (
        clean_khmer_text("មានសិស្ស ៤៥ នាក់ និង 1 គ្រូ។", strip_punctuation=True)
        == "មានសិស្ស សែសិបប្រាំ នាក់ និង មួយ គ្រូ"
    )
    assert clean_khmer_text("១០០-២០០ នាក់", strip_punctuation=True) == "មួយរយ ដល់ ពីររយ នាក់"
    assert clean_khmer_text("៧៥.៥%", strip_punctuation=True) == "ចិតសិបប្រាំ ចុច ប្រាំ ភាគរយ"
    assert clean_khmer_text("កូដ 007", strip_punctuation=True) == "កូដ សូន្យ សូន្យ ប្រាំពីរ"
    assert find_oov_characters("មានសិស្ស ៤៥ នាក់") == []
    assert normalize_khmer_numbers("២០២៦").strip() == "ពីរពាន់ម្ភៃប្រាំមួយ"


def test_split_khmer_sentences_splits_and_wraps() -> None:
    chunks = split_khmer_sentences("សួស្តីអ្នកទាំងអស់គ្នា។ តើអ្នកសុខសប្បាយទេ?", strip_punctuation=True)
    assert chunks == ["សួស្តីអ្នកទាំងអស់គ្នា", "តើអ្នកសុខសប្បាយទេ"]

    long_words = " ".join(["សួស្តី"] * 10)
    wrapped = split_khmer_sentences(long_words, strip_punctuation=True, max_chars=20)
    assert len(wrapped) > 1
    assert all(len(c) <= 20 for c in wrapped)
    assert " ".join(wrapped) == long_words
