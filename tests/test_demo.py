"""Tests for tools/demo.py. The VAD and Whisper are faked; the pipeline is real."""

import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from speechllm_core.settings import settings
from speechllm_device.input.stt import RecognitionResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import demo  # noqa: E402


def write_wav(path: Path, samples: np.ndarray, *, rate=16000, channels=1, width=2) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return path


class LoudIsSpeech:
    def detect(self, frame):
        loud = bool(np.abs(frame.astype(np.int32)).max() > 1000)
        return loud, 0.9 if loud else 0.0

    def reset(self):
        pass


def test_typed_sounds_are_answered_in_order(capsys):
    assert demo.main(["ma", "zzz"]) == 0
    first, second = capsys.readouterr().out.strip().split("\n\n")
    assert "label      MA\n" in first and "01/0" in first
    assert "label      not recognized\n" in second


def test_sounds_can_be_typed_on_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("susu\n\n mau \n"))
    assert demo.main([]) == 0
    out = capsys.readouterr().out
    assert [line.split()[1] for line in out.splitlines() if line.startswith("label")] == [
        "SUSU",
        "MAU",
    ]


@pytest.mark.parametrize(("rate", "channels"), [(16000, 1), (44100, 2)])
def test_every_sound_in_a_recording_goes_through_the_pipeline(tmp_path, capsys, rate, channels):
    tone = np.full(rate // 2, 8000, np.int16)
    gap = np.zeros(rate, np.int16)
    # No silence after the last sound, as in a trimmed clip.
    audio = np.concatenate([gap, tone, gap, tone])
    path = write_wav(
        tmp_path / "clip.wav", np.repeat(audio, channels), rate=rate, channels=channels
    )
    heard = iter(["ma", "susu"])
    recognizer = SimpleNamespace(
        transcribe=lambda audio: RecognitionResult(next(heard), 0.9, is_partial=False)
    )
    assert demo.play_recording(demo.WavCapture(path), LoudIsSpeech(), recognizer) == 2
    out = capsys.readouterr().out
    assert "label      MA\n" in out and "label      SUSU\n" in out


def test_channels_are_mixed_and_the_rate_converted(tmp_path):
    left_only = np.column_stack([np.full(48000, 8000), np.zeros(48000)]).astype(np.int16)
    path = write_wav(tmp_path / "clip.wav", left_only, rate=48000, channels=2)
    frames = list(demo.WavCapture(path).frames())
    assert {len(f) for f in frames} == {settings.audio_block_size}
    audio = np.concatenate(frames)
    assert audio[8000] == pytest.approx(4000, abs=5)
    assert np.count_nonzero(np.abs(audio) > 2000) == pytest.approx(16000, abs=20)


def test_unusable_files_are_explained_without_a_traceback(tmp_path, capsys):
    (tmp_path / "song.mp3").write_bytes(b"ID3" + bytes(100))
    (tmp_path / "empty.wav").touch()
    write_wav(tmp_path / "deep.wav", np.zeros(300, np.uint8), width=3)
    for name in ("song.mp3", "empty.wav", "deep.wav"):
        assert demo.main(["--wav", str(tmp_path / name)]) == 1
        assert "is not a 16-bit PCM WAV file" in capsys.readouterr().out
    assert demo.main(["--wav", str(tmp_path / "missing.wav")]) == 1
    assert "No such file" in capsys.readouterr().out
