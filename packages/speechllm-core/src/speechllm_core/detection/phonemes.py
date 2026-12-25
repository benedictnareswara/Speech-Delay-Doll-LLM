"""
Phoneme extractor

Maps recognizer text to one of the labels that the device can answer: single
vowels, simple syllables, a few early words, babble, or NOISE.

Everything downstream (intents, templates, phrase-bank tracks) is keyed on these
labels, so adding one means updating routing/intents.py and routing/templates.py
in lockstep. tools/verify_bank.py enforces that.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PhonemeResult:
    """Canonical phoneme extracted from raw speech input."""
    phoneme: str         # canonical label, e.g. "MA", "A", "NOISE"
    confidence: float    # combined recognizer + mapping confidence
    raw_text: str        # original recognizer output
    category: str        # "vowel", "syllable", "early_word", "noise"


# Maps recognizer text output → (canonical_phoneme, category)
PHONEME_MAP: dict[str, tuple[str, str]] = {
    # ── Pure Vowels ──
    "a":     ("A", "vowel"),
    "ah":    ("A", "vowel"),
    "ha":    ("A", "vowel"),
    "aa":    ("A", "vowel"),
    "i":     ("I", "vowel"),
    "ih":    ("I", "vowel"),
    "hi":    ("I", "vowel"),
    "ii":    ("I", "vowel"),
    "u":     ("U", "vowel"),
    "uh":    ("U", "vowel"),
    "hu":    ("U", "vowel"),
    "uu":    ("U", "vowel"),
    "e":     ("E", "vowel"),
    "eh":    ("E", "vowel"),
    "he":    ("E", "vowel"),
    "o":     ("O", "vowel"),
    "oh":    ("O", "vowel"),
    "ho":    ("O", "vowel"),

    # ── Bilabial Syllables (earliest consonants) ──
    "ma":    ("MA", "syllable"),
    "mah":   ("MA", "syllable"),
    "mama":  ("MA", "syllable"),
    "mam":   ("MA", "syllable"),
    "ba":    ("BA", "syllable"),
    "bah":   ("BA", "syllable"),
    "baba":  ("BA", "syllable"),
    "pa":    ("PA", "syllable"),
    "pah":   ("PA", "syllable"),
    "papa":  ("PA", "syllable"),
    "pap":   ("PA", "syllable"),

    # ── Dental / Alveolar ──
    "da":    ("DA", "syllable"),
    "dah":   ("DA", "syllable"),
    "dada":  ("DA", "syllable"),
    "ta":    ("TA", "syllable"),
    "tah":   ("TA", "syllable"),
    "tata":  ("TA", "syllable"),
    "na":    ("NA", "syllable"),
    "nah":   ("NA", "syllable"),

    # ── Early Words (18-36 month milestones) ──
    "mau":   ("MAU", "early_word"),
    "itu":   ("ITU", "early_word"),
    "tu":    ("ITU", "early_word"),
    "ini":   ("INI", "early_word"),
    "ni":    ("INI", "early_word"),
    "iya":   ("IYA", "early_word"),
    "ya":    ("IYA", "early_word"),
    "yah":   ("IYA", "early_word"),
    "tidak": ("TIDAK", "early_word"),
    "dak":   ("TIDAK", "early_word"),
    "nggak": ("TIDAK", "early_word"),
    "gak":   ("TIDAK", "early_word"),
    "makan": ("MAKAN", "early_word"),
    "kan":   ("MAKAN", "early_word"),
    "minum": ("MINUM", "early_word"),
    "num":   ("MINUM", "early_word"),
    "susu":  ("SUSU", "early_word"),
    "su":    ("SUSU", "early_word"),
    # NOTE: "kucing" → "KUCING" was mapped here but had no entry in
    # routing/intents.py and no phrases in routing/templates.py, so it silently
    # degraded to the NOISE pool. Removed rather than left half-wired. To add it
    # for real, touch all three in lockstep — this map, INTENT_REGISTRY, and
    # TEMPLATES — then re-run tools/render_bank.py. test_bank.py enforces it.

    # ── Melodic Jargon (common babble patterns) ──
    "la":     ("JARGON", "jargon"),
    "lala":   ("JARGON", "jargon"),
    "lalala": ("JARGON", "jargon"),
    "nana":   ("NA", "syllable"),
    "dede":   ("DA", "syllable"),
    "bebe":   ("BA", "syllable"),
}


_NOT_LETTERS = re.compile(r"[\W\d_]+")
_LONG_VOWEL = re.compile(r"([aiueo])\1+")
_REPEATED = re.compile(r"(\w{1,3}?)\1{2,}")

# Laughter, which would otherwise shrink to the vowel "ha".
_LAUGHTER = re.compile(r"(h[aiueo])\1+")


def _syllables(raw_text: str) -> list[str]:
    """Split recognizer text into comparable words.

    Whisper writes sentences, so the same sound comes back as "Ma!", "ma, ma" or
    "Maaaa". Punctuation goes, held vowels shrink to one letter, and a word that
    is one syllable three or more times ("mamama") shrinks to that syllable.
    """
    words = _NOT_LETTERS.sub(" ", raw_text.lower()).split()
    words = [_LONG_VOWEL.sub(r"\1", word) for word in words]
    return [
        m.group(1)
        if (m := _REPEATED.fullmatch(word)) and not _LAUGHTER.fullmatch(word)
        else word
        for word in words
    ]


def extract_phoneme(raw_text: str, recognizer_confidence: float) -> PhonemeResult:
    """Map recognizer text to a canonical phoneme, or NOISE.

    Every word is looked up and the most frequent label wins, the earliest on a
    tie. More than half of the words have to match, which keeps a sentence spoken
    near the device from counting because it happens to contain "ini" or "mau".

    Near misses are not accepted. One edit turns a short sound into almost any
    other ("dia" and "da", "nama" and "mama"), and it is not worth it for the
    longer words either: "makin" and "makan" are both ordinary Indonesian.
    """
    words = _syllables(raw_text)
    matches = [PHONEME_MAP[word] for word in words if word in PHONEME_MAP]
    if 2 * len(matches) <= len(words):
        logger.debug("No phoneme match for %r", raw_text)
        return PhonemeResult(phoneme="NOISE", confidence=0.0, raw_text=raw_text, category="noise")

    [((phoneme, category), _)] = Counter(matches).most_common(1)
    return PhonemeResult(
        phoneme=phoneme,
        confidence=recognizer_confidence,
        raw_text=raw_text,
        category=category,
    )
