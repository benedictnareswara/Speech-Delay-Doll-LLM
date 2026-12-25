"""
Therapeutic intents

How the device responds to each canonical phoneme: which kind of response it is,
and which speech-therapy technique the phrases in routing/templates.py use.
Both labels go into the interaction log for later review.

The technique names, as used in this project:

- expansion: take the child's sound or word and build it into something longer
- modeling: say a correct example word for the child to copy
- melodic_response: answer babble warmly and point it toward a real word
- redirect: invite the child to try again when nothing was recognized
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TherapeuticIntent:
    category: str
    technique: str


# Every label that extract_phoneme() can produce. tests/test_bank.py checks that
# this table, PHONEME_MAP and TEMPLATES cover the same labels.
INTENT_REGISTRY: dict[str, TherapeuticIntent] = {
    "A": TherapeuticIntent("vowel_expansion", "expansion"),
    "I": TherapeuticIntent("vowel_expansion", "expansion"),
    "U": TherapeuticIntent("vowel_expansion", "expansion"),
    "E": TherapeuticIntent("vowel_expansion", "expansion"),
    "O": TherapeuticIntent("vowel_expansion", "expansion"),

    "MA": TherapeuticIntent("syllable_modeling", "modeling"),
    "BA": TherapeuticIntent("syllable_modeling", "modeling"),
    "PA": TherapeuticIntent("syllable_modeling", "modeling"),
    "DA": TherapeuticIntent("syllable_modeling", "modeling"),
    "TA": TherapeuticIntent("syllable_modeling", "modeling"),
    "NA": TherapeuticIntent("syllable_modeling", "modeling"),

    "MAU": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "ITU": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "INI": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "IYA": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "TIDAK": TherapeuticIntent("early_word_reinforcement", "modeling"),
    "MAKAN": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "MINUM": TherapeuticIntent("early_word_reinforcement", "expansion"),
    "SUSU": TherapeuticIntent("early_word_reinforcement", "expansion"),

    "JARGON": TherapeuticIntent("melodic_jargon_response", "melodic_response"),
    "NOISE": TherapeuticIntent("noise_fallback", "redirect"),
}


def get_intent(phoneme: str) -> TherapeuticIntent:
    """Look up the intent for a phoneme. Unknown labels get the NOISE intent."""
    return INTENT_REGISTRY.get(phoneme, INTENT_REGISTRY["NOISE"])
