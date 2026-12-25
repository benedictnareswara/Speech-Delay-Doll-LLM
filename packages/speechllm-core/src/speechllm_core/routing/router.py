"""
Semantic Router

Decides how to respond to a detected phoneme, and is the single entry point for
the whole response path.

Every response is a template, which is what makes it playable from the
pre-rendered SD card: the device can only say "play track 47", so a response
with no track on the card is unspeakable by construction.

The returned TherapyResponse carries `bank_phoneme`/`bank_variant`, identifying
exactly which pre-rendered phrase was chosen. The device maps that pair to a
track number; it never matches on the text.
"""

import random
from dataclasses import dataclass

from speechllm_core.detection.phonemes import PhonemeResult
from speechllm_core.routing.intents import get_intent
from speechllm_core.routing.templates import pick_template_variant
from speechllm_core.settings import settings


@dataclass
class TherapyResponse:
    """Final response to be spoken to the child."""
    text: str                    # the response text in Indonesian
    source: str                  # "template" | "fallback"
    phoneme: str                 # detected phoneme
    intent_category: str         # therapeutic intent category
    technique: str               # see routing/intents.py
    confidence: float            # detection confidence

    # Which pre-rendered phrase this is, for SD-card playback. Always set now
    # that every response comes from the template pools, but kept optional so a
    # sink can still fail loudly rather than guess if that ever stops holding.
    bank_phoneme: str | None = None
    bank_variant: int | None = None


class SemanticRouter:
    """Routes detected phonemes to therapeutic responses.

    Remembers the last variant played from each pool, so a child who repeats a
    sound does not hear the same phrase twice in a row for it. Pass a seeded
    `rng` for a reproducible sequence.
    """

    def __init__(self, rng: random.Random | None = None):
        self._rng = rng
        self._last_variant: dict[str, int] = {}

    def route(self, phoneme_result: PhonemeResult) -> TherapyResponse:
        """Choose a response, falling back to the NOISE pool when unsure."""
        recognized = (
            phoneme_result.phoneme != "NOISE"
            and phoneme_result.confidence >= settings.phoneme_confidence_threshold
        )
        label = phoneme_result.phoneme if recognized else "NOISE"
        intent = get_intent(label)
        bank_phoneme, variant, text = pick_template_variant(
            label, avoid=self._last_variant.get(label), rng=self._rng
        )
        self._last_variant[bank_phoneme] = variant

        return TherapyResponse(
            text=text,
            source="template" if recognized else "fallback",
            phoneme=phoneme_result.phoneme,
            intent_category=intent.category,
            technique=intent.technique,
            confidence=phoneme_result.confidence,
            bank_phoneme=bank_phoneme,
            bank_variant=variant,
        )
