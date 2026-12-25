"""
Closed-set sound recognizer (RECOGNIZER=sounds)

Whisper is trained to write sentences. Given a lone "pa" it writes "Bye!", and it
misses most of the bare vowels and syllables this device exists to answer. But
the device only ever needs to tell 20 sounds apart, and Whisper's encoder already
represents them well. So this recognizer runs the same encoder, skips the text
decoder, and gives the encoder's output to a linear classifier.

The classifier has only been trained and measured on synthetic adult voices
(tools/train_sounds.py), which is why it is not the default. Try it against
recordings of real children with tools/eval_recognition.py before relying on it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from speechllm_core.settings import settings

from speechllm_device.input.stt import RecognitionResult, load_whisper

logger = logging.getLogger(__name__)

WEIGHTS = Path(__file__).with_name("sounds.npz")

# One encoder output frame covers 20 ms.
FRAME = 320
MAX_FRAMES = 160
# The sound is cut into this many equal parts, so that "ma" and "am" differ.
PARTS = 4


def encode(model, audio: np.ndarray) -> np.ndarray:
    """Run Whisper's encoder on float32 audio. Returns (frames, width)."""
    from faster_whisper.audio import pad_or_trim

    features = pad_or_trim(model.feature_extractor(audio))
    return np.asarray(model.encode(features))[0, :MAX_FRAMES]


def describe(encoded: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """Summarize the audible part of a clip as one fixed-length vector.

    The silence around the sound is cut off by level, so the result does not
    depend on VAD_SILENCE_MS or on how much pre-roll the segmenter kept.
    """
    count = max(1, min(len(encoded), len(audio) // FRAME))
    frames = audio[: count * FRAME].reshape(count, -1)
    level = np.sqrt(np.mean(frames**2, axis=1))
    loud = np.flatnonzero(level > 0.15 * level.max())
    first, last = (loud[0], loud[-1]) if len(loud) else (0, count - 1)
    # At least one frame per part, even at the end of the clip.
    first = max(0, min(first - 1, count - PARTS))
    span = encoded[first : max(last + 2, first + PARTS)]
    parts = [part.mean(axis=0) for part in np.array_split(span, PARTS)]
    return np.concatenate([*parts, span.std(axis=0)])


class SoundClassifier:
    """Linear classifier over describe() vectors."""

    def __init__(self, path: Path = WEIGHTS):
        with np.load(path) as data:
            self.words = [str(w) for w in data["words"]]
            self._mean = data["mean"].astype(np.float32)
            self._scale = data["scale"].astype(np.float32)
            self._weights = data["weights"].astype(np.float32)
            self._slope, self._offset = (float(x) for x in data["calibration"])

    @property
    def width(self) -> int:
        return len(self._mean)

    def classify(self, vector: np.ndarray) -> tuple[str, float]:
        """Return the word for the best label ("" for none) and P(correct)."""
        scores = np.append((vector - self._mean) / self._scale, 1.0) @ self._weights
        runner_up, best = np.sort(scores)[-2:]
        confidence = 1.0 / (1.0 + np.exp(-(self._slope * (best - runner_up) + self._offset)))
        return self.words[int(scores.argmax())], float(confidence)


class SoundRecognizer:
    """Drop-in replacement for WhisperRecognizer that only knows our labels.

    Its text is the word extract_phoneme() maps to the label ("ma" for MA), or
    empty when the sound is none of them or the classifier is unsure.
    """

    def __init__(self, weights: Path = WEIGHTS, *, min_confidence: float | None = None):
        self._classifier = SoundClassifier(weights)
        self._min_confidence = (
            settings.sounds_min_confidence if min_confidence is None else min_confidence
        )
        self._model = load_whisper()
        # Fails here rather than on the first sound if the weights do not fit.
        silence = np.zeros(16000, dtype=np.float32)
        width = len(describe(encode(self._model, silence), silence))
        if width != self._classifier.width:
            raise ValueError(
                f"RECOGNIZER=sounds was trained on Whisper tiny and does not fit "
                f"STT_MODEL_SIZE={settings.stt_model_size}"
            )

    def transcribe(self, audio: np.ndarray) -> RecognitionResult:
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32768.0
        vector = describe(encode(self._model, audio), audio)
        word, confidence = self._classifier.classify(vector)
        logger.debug("Sound: %r (%.2f)", word, confidence)
        if not word or confidence < self._min_confidence:
            return RecognitionResult(text="", confidence=0.0)
        return RecognitionResult(text=word, confidence=confidence)
