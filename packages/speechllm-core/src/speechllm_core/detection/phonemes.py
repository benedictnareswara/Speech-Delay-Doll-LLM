"""
Phoneme Extractor

Maps raw speech-recognition text to canonical phoneme categories.
Tailored for Indonesian children aged 18–36 months (early words stage).

This is the semantic chokepoint of the whole system: everything downstream
(intents, templates, phrase-bank tracks) is keyed on the labels produced here,
so adding a label means updating routing/intents.py and routing/templates.py
in lockstep. tools/verify_bank.py enforces that.

At this stage, children typically produce:
- Clear vowels: A, I, U, E, O
- Bilabial consonants: M, B, P
- Early CVCV words: Mama, Papa, Baba
- Dental/alveolar: D, T, N
- Some early words: mau, itu, ini
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass

from speechllm_core.settings import settings

logger = logging.getLogger(__name__)


def levenshtein_distance(a: str, b: str) -> int:
    """Edit distance between two short strings.

    Hand-rolled rather than pulled from python-Levenshtein. That package's only
    use here was this one two-argument call, and it drags in the rapidfuzz C
    extension — a native wheel that has to build on aarch64 and has already
    broken one Orange Pi install. Without it `speechllm-core` has no
    third-party dependencies at all.

    Inputs are capped at 5 characters against keys of at most 6, so the two-row
    DP is free next to Whisper's 0.8–2.5 s.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,                      # deletion
                    current[j - 1] + 1,                   # insertion
                    previous[j - 1] + (char_a != char_b),  # substitution
                )
            )
        previous = current
    return previous[-1]


@dataclass
class PhonemeResult:
    """Canonical phoneme extracted from raw speech input."""
    phoneme: str         # canonical label, e.g. "MA", "A", "NOISE"
    confidence: float    # combined recognizer + mapping confidence
    raw_text: str        # original recognizer output
    category: str        # "vowel", "syllable", "early_word", "noise"


# ── Exact Match Map ──────────────────────────────────────────
# Maps recognizer text output → (canonical_phoneme, category)
# Ordered by frequency in Indonesian child speech (18-36mo)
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

# Fuzzy matching only reaches words this long. One edit turns a two-letter
# syllable into almost any other, so "bu" would match "u" and "dia" would match
# "da". It also has to agree on the first letter: "nama" is not "mama".
FUZZY_MIN_LENGTH = 5


def _syllables(raw_text: str) -> list[str]:
    """Split recognizer text into comparable words.

    Whisper writes sentences, so the same sound comes back as "Ma!", "ma, ma" or
    "Maaaa". Punctuation goes, held vowels shrink to one letter, and a word that
    is one syllable three or more times ("mamama") shrinks to that syllable.
    """
    words = _NOT_LETTERS.sub(" ", raw_text.lower()).split()
    words = [_LONG_VOWEL.sub(r"\1", word) for word in words]
    return [m.group(1) if (m := _REPEATED.fullmatch(word)) else word for word in words]


def _match(word: str) -> tuple[str, str, int] | None:
    """Return (phoneme, category, edits) for one word, or None."""
    if word in PHONEME_MAP:
        return (*PHONEME_MAP[word], 0)
    if len(word) < FUZZY_MIN_LENGTH:
        return None
    distance, key = min(
        (levenshtein_distance(word, key), key)
        for key in PHONEME_MAP
        if len(key) >= FUZZY_MIN_LENGTH
    )
    if distance > settings.phoneme_fuzzy_max_distance or key[0] != word[0]:
        return None
    return (*PHONEME_MAP[key], distance)


def extract_phoneme(raw_text: str, recognizer_confidence: float) -> PhonemeResult:
    """Map recognizer text to a canonical phoneme, or NOISE.

    Every word is looked up and the most frequent label wins, the earliest on a
    tie. At least half of the words have to match, which keeps a sentence spoken
    near the device from counting because it happens to contain "ini" or "mau".
    """
    words = _syllables(raw_text)
    matches = [m for m in map(_match, words) if m is not None]
    if not matches or 2 * len(matches) < len(words):
        logger.debug("No phoneme match for %r", raw_text)
        return PhonemeResult(phoneme="NOISE", confidence=0.0, raw_text=raw_text, category="noise")

    counts = Counter(phoneme for phoneme, _, _ in matches)
    phoneme, category, edits = max(matches, key=lambda m: (counts[m[0]], -m[2]))
    return PhonemeResult(
        phoneme=phoneme,
        confidence=recognizer_confidence * (1.0 - 0.3 * edits),
        raw_text=raw_text,
        category=category,
    )
