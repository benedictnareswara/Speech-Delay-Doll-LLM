"""
Speech recognition

Runs Whisper tiny through faster-whisper, offline. It is by far the slowest step
of a reply: measure it on the board with tools/bench_device.py before tuning
anything else.

The model is fetched from Hugging Face on first use. The device install stages it
beforehand and sets HF_HUB_OFFLINE=1, so a unit without a network never waits for
a download that cannot succeed.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from speechllm_core.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """What a recognizer made of one utterance."""

    text: str
    confidence: float


def load_whisper():
    """Load the configured Whisper model for the CPU."""
    logger.info(
        "Loading faster-whisper %r (%s, %d threads)",
        settings.stt_model_size, settings.stt_compute_type, settings.stt_threads,
    )
    if os.getenv("HF_HUB_OFFLINE") == "1":
        logger.info("HF_HUB_OFFLINE=1: using the pre-staged model only")

    from faster_whisper import WhisperModel

    return WhisperModel(
        settings.stt_model_size,
        device="cpu",
        compute_type=settings.stt_compute_type,
        cpu_threads=settings.stt_threads,
    )


def build_recognizer():
    """The recognizer that RECOGNIZER asks for."""
    if settings.recognizer == "whisper":
        return WhisperRecognizer()
    if settings.recognizer == "sounds":
        from speechllm_device.input.sounds import SoundRecognizer

        return SoundRecognizer()
    raise ValueError(f"RECOGNIZER must be 'whisper' or 'sounds', not {settings.recognizer!r}")


class WhisperRecognizer:
    """Transcribes a short utterance to Indonesian text.

    Errors from the model are raised: an empty result would look like a child
    who made an unclear sound, and hide a broken recognizer.
    """

    # Whisper does poorly on very short clips, so they are padded to a second.
    MIN_SAMPLES = 16000

    def __init__(self):
        self._model = load_whisper()

    def transcribe(self, audio: np.ndarray) -> RecognitionResult:
        """Transcribe 16 kHz mono audio, int16 or float32 in [-1, 1]."""
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32768.0
        if len(audio) < self.MIN_SAMPLES:
            audio = np.pad(audio, (0, self.MIN_SAMPLES - len(audio)))

        # Do not add without_timestamps=True as an optimization. Timestamp tokens
        # help the decoder decide to stop, and it loops far more often without them.
        segments, _ = self._model.transcribe(
            audio,
            language=settings.stt_language,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            # Babble makes Whisper repeat a token until it reaches its 448-token
            # limit. Every expected utterance is a word or two.
            max_new_tokens=settings.stt_max_new_tokens,
        )
        segments = list(segments)
        text = " ".join(seg.text.strip() for seg in segments).strip().lower()
        if not text:
            return RecognitionResult(text="", confidence=0.0)

        # The decoder's mean probability per token. (info.language_probability
        # looks like a confidence but is always 1 when the language is given.)
        tokens = [len(seg.tokens) + 1 for seg in segments]
        mean_logprob = np.average([seg.avg_logprob for seg in segments], weights=tokens)
        confidence = float(np.exp(mean_logprob))
        logger.debug("Whisper: %r (%.2f)", text, confidence)
        return RecognitionResult(text=text, confidence=confidence)
