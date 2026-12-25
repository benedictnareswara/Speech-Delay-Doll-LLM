"""Matching recognizer text to labels."""

import pytest
from speechllm_core.detection.phonemes import PHONEME_MAP, extract_phoneme


@pytest.mark.parametrize(("text", "label"), [(k, v[0]) for k, v in PHONEME_MAP.items()])
def test_every_mapped_spelling_reaches_its_label(text, label):
    result = extract_phoneme(text, 0.9)
    assert (result.phoneme, result.confidence) == (label, 0.9)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Makan.", "MAKAN"),
        ("Tidak.", "TIDAK"),
        ("Mau?", "MAU"),
        ("Da! Da! Da! Da! Da! Da", "DA"),
        ("Tata-tata.", "TA"),
        ("Lala, Lala.", "JARGON"),
        ("Aaaaah", "A"),
        ("Uuuu!", "U"),
        ("Oh...", "O"),
        ("Ma... Ma... Ma...", "MA"),
        ("mamamama", "MA"),
        ("Dan ini", "INI"),
    ],
)
def test_whisper_writing_styles(text, label):
    result = extract_phoneme(text, 0.9)
    assert (result.phoneme, result.confidence) == (label, 0.9)


@pytest.mark.parametrize(
    "text",
    [
        "", "   ", "...", "1", "k", "*sensis*", "Bye!", "Terima kasih.",
        # Ordinary words one letter away from a short label.
        "dia", "bu", "apa", "kaki", "dua", "nama", "bola", "aku", "ibu", "satu",
        # A sentence that only happens to contain a label.
        "ini sudah malam sekali", "besok pagi kamu mau ikut",
    ],
)
def test_other_speech_is_noise(text):
    result = extract_phoneme(text, 0.9)
    assert (result.phoneme, result.confidence) == ("NOISE", 0.0)


def test_misspelled_long_word_matches_with_less_confidence():
    result = extract_phoneme("Minun.", 0.9)
    assert result.phoneme == "MINUM"
    assert result.confidence == pytest.approx(0.63)


def test_most_frequent_label_wins_then_the_earliest():
    assert extract_phoneme("ba ma ma", 0.9).phoneme == "MA"
    assert extract_phoneme("mau susu", 0.9).phoneme == "MAU"
