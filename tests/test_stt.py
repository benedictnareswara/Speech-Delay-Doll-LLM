"""Both recognizers, with the Whisper model faked."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from speechllm_core.detection.phonemes import extract_phoneme
from speechllm_core.routing.templates import TEMPLATES
from speechllm_device.input import sounds, stt


def segment(text, logprob, tokens):
    return SimpleNamespace(text=text, avg_logprob=logprob, tokens=[0] * tokens)


def whisper(monkeypatch, segments):
    seen = []

    def transcribe(audio, **_options):
        seen.append(audio)
        if isinstance(segments, Exception):
            raise segments
        return iter(segments), SimpleNamespace(language_probability=1)

    monkeypatch.setattr(stt, "load_whisper", lambda: SimpleNamespace(transcribe=transcribe))
    return stt.WhisperRecognizer(), seen


SHORT = np.full(4000, 16384, dtype=np.int16)


def test_confidence_comes_from_the_decoder_not_the_forced_language(monkeypatch):
    recognizer, _ = whisper(monkeypatch, [segment(" Ma", -0.2, 1), segment(" ma.", -1.0, 3)])
    result = recognizer.transcribe(SHORT)
    assert result.text == "ma ma."
    # Weighted by tokens + 1, because avg_logprob also counts the end token.
    assert result.confidence == pytest.approx(np.exp((-0.2 * 2 - 1.0 * 4) / 6))


def test_short_audio_is_scaled_and_padded(monkeypatch):
    recognizer, seen = whisper(monkeypatch, [])
    assert recognizer.transcribe(SHORT) == stt.RecognitionResult("", 0.0)
    assert seen[0].dtype == np.float32 and len(seen[0]) == 16000
    assert seen[0].max() == 0.5


def test_a_broken_model_raises(monkeypatch):
    recognizer, _ = whisper(monkeypatch, RuntimeError("model is gone"))
    with pytest.raises(RuntimeError, match="model is gone"):
        recognizer.transcribe(SHORT)


def test_unknown_recognizer_is_refused(monkeypatch):
    monkeypatch.setattr(stt, "settings", dataclasses.replace(stt.settings, recognizer="magic"))
    with pytest.raises(ValueError, match="magic"):
        stt.build_recognizer()


# ── The closed-set classifier ────────────────────────────────


def test_shipped_words_map_back_to_every_label():
    words = sounds.SoundClassifier().words
    assert len(words) == len(TEMPLATES)
    assert {extract_phoneme(w, 1.0).phoneme for w in words} == set(TEMPLATES)


def test_description_ignores_the_silence_around_a_sound():
    rng = np.random.default_rng(0)
    encoded, voice = rng.normal(size=(40, 8)), rng.normal(size=20 * sounds.FRAME)

    def clip(before, after):
        frames = np.concatenate([np.zeros((before, 8)), encoded[:20], np.zeros((after, 8))])
        pad = [np.zeros(n * sounds.FRAME) for n in (before, after)]
        return sounds.describe(frames, np.concatenate([pad[0], voice, pad[1]]))

    np.testing.assert_allclose(clip(10, 25), clip(3, 12))


@pytest.mark.parametrize("seconds", [0.01, 0.03, 0.5, 4.0])
@pytest.mark.parametrize("level", [0.0, 0.1])
def test_description_has_a_fixed_length(seconds, level):
    audio = np.full(int(16000 * seconds), level, dtype=np.float32)
    vector = sounds.describe(np.ones((sounds.MAX_FRAMES, 8)), audio)
    assert vector.shape == (8 * (sounds.PARTS + 1),)
    assert np.isfinite(vector).all()


@pytest.mark.parametrize(
    ("answer", "expected"),
    [(("ma", 0.8), ("ma", 0.8)), (("ma", 0.4), ("", 0.0)), (("", 0.9), ("", 0.0))],
)
def test_unsure_or_unknown_sounds_give_no_text(monkeypatch, answer, expected):
    monkeypatch.setattr(sounds, "load_whisper", lambda: None)
    monkeypatch.setattr(sounds, "encode", lambda _model, _audio: np.ones((160, 384)))
    monkeypatch.setattr(sounds.SoundClassifier, "classify", lambda _self, _vector: answer)
    result = sounds.SoundRecognizer(min_confidence=0.5).transcribe(SHORT)
    assert (result.text, result.confidence) == expected


def test_shipped_weights_recognize_a_known_sound():
    """Each label's weights, read as a sound, must come back as that label's word."""
    classifier = sounds.SoundClassifier()
    for i, word in enumerate(classifier.words):
        w = classifier._weights[:-1]
        direction = w[:, i] - np.delete(w, i, axis=1).mean(axis=1)
        direction *= 20 / np.linalg.norm(direction)
        heard, confidence = classifier.classify(classifier._mean + classifier._scale * direction)
        assert heard == word
        assert confidence > 0.5


def test_order_within_a_sound_matters():
    audio = np.ones(20 * sounds.FRAME, dtype=np.float32)
    rising = np.repeat(np.arange(20.0), 2).reshape(20, 2)
    vector = sounds.describe(rising, audio)
    means = vector[: 2 * sounds.PARTS : 2]
    assert list(means) == sorted(means) and means[0] < means[-1]


def test_sounds_refuses_a_whisper_size_it_was_not_trained_on(monkeypatch):
    monkeypatch.setattr(sounds, "load_whisper", lambda: None)
    monkeypatch.setattr(sounds, "encode", lambda _model, _audio: np.ones((160, 512)))
    with pytest.raises(ValueError, match="STT_MODEL_SIZE"):
        sounds.SoundRecognizer()


def test_sounds_scales_int16_audio(monkeypatch):
    seen = []

    def encode(_model, audio):
        seen.append(audio)
        return np.ones((160, 384))

    monkeypatch.setattr(sounds, "load_whisper", lambda: None)
    monkeypatch.setattr(sounds, "encode", encode)
    sounds.SoundRecognizer().transcribe(SHORT)
    assert seen[-1].dtype == np.float32 and seen[-1].max() == 0.5


def test_recognizer_setting_selects_the_class(monkeypatch):
    monkeypatch.setattr(sounds, "SoundRecognizer", lambda: "sounds")
    monkeypatch.setattr(stt, "WhisperRecognizer", lambda: "whisper")
    for name in ("sounds", "whisper"):
        monkeypatch.setattr(stt, "settings", dataclasses.replace(stt.settings, recognizer=name))
        assert stt.build_recognizer() == name


def test_whisper_is_held_to_indonesian_and_a_few_tokens(monkeypatch):
    options = {}

    def transcribe(_audio, **given):
        options.update(given)
        return iter([]), None

    monkeypatch.setattr(stt, "load_whisper", lambda: SimpleNamespace(transcribe=transcribe))
    stt.WhisperRecognizer().transcribe(SHORT)
    assert options["language"] == "id"
    assert options["max_new_tokens"] == 16
