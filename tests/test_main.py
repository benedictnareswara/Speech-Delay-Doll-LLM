"""How the process ends: exit codes and signals, which systemd acts on."""

import dataclasses
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import speechllm_device.__main__ as app
from speechllm_core.settings import settings
from speechllm_device.input import capture, stt, vad

SPEECH = np.full(512, 5000, np.int16)
SILENCE = np.zeros(512, np.int16)


class Capture:
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def frames(self):
        while True:
            yield from [SPEECH] * 10 + [SILENCE] * 30

    def drain(self):
        return 0


class LostMicrophone(Capture):
    def frames(self):
        yield SILENCE
        raise capture.AudioDeviceError("microphone gone")


class VAD:
    def __init__(self, path):
        pass

    def detect(self, frame):
        return bool(frame.any()), 0.9

    def reset(self):
        pass


class Recognizer:
    def transcribe(self, audio):
        return stt.RecognitionResult(text="ma", confidence=0.9)


class BrokenRecognizer(Recognizer):
    def transcribe(self, audio):
        raise RuntimeError("broken")


class Sink:
    def __init__(self):
        self.closed = False

    def play_ui(self, sound, *, wait=False):
        pass

    def speak(self, response):
        pass

    def close(self):
        self.closed = True


def terminate_and_wait():
    """Block as playback does, with SIGTERM arriving meanwhile."""
    threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGTERM)).start()
    time.sleep(30)


@pytest.fixture
def sink(monkeypatch, tmp_path):
    sink = Sink()
    monkeypatch.setattr(app, "_build_sink", lambda dry_run, manifest: sink)
    monkeypatch.setattr(
        app,
        "settings",
        dataclasses.replace(
            settings, interaction_log=tmp_path / "log.jsonl", interaction_log_enabled=True
        ),
    )
    monkeypatch.setattr(capture, "AudioCapture", Capture)
    monkeypatch.setattr(vad, "SileroVAD", VAD)
    monkeypatch.setattr(stt, "build_recognizer", Recognizer)
    monkeypatch.setattr("speechllm_device.pipeline.orchestrator.settings",
                        dataclasses.replace(settings, speak_cooldown_ms=0))
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield sink
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


@pytest.mark.parametrize(
    "owner, method", [(Sink, "speak"), (Recognizer, "transcribe"), (Capture, "drain")]
)
def test_sigterm_ends_a_blocking_step_cleanly(monkeypatch, sink, owner, method):
    monkeypatch.setattr(owner, method, lambda *args: terminate_and_wait())
    started = time.monotonic()
    with pytest.raises(SystemExit) as exit_info:
        app.main([])
    assert exit_info.value.code == 0
    assert time.monotonic() - started < 5
    assert sink.closed


def test_a_lost_microphone_exits_for_a_restart(monkeypatch, sink, caplog):
    monkeypatch.setattr(capture, "AudioCapture", LostMicrophone)
    assert app.main([]) == app.EXIT_RETRY
    assert sink.closed
    assert "microphone gone" in caplog.text


def test_a_recognizer_that_keeps_failing_exits_for_a_restart(monkeypatch, sink):
    monkeypatch.setattr(stt, "build_recognizer", BrokenRecognizer)
    assert app.main([]) == app.EXIT_RETRY
    assert sink.closed


def test_missing_models_are_not_worth_a_restart(monkeypatch, sink, caplog):
    def missing():
        raise RuntimeError("not in the cache")

    monkeypatch.setattr(stt, "build_recognizer", missing)
    assert app.main([]) == app.EXIT_NEEDS_FIXING
    assert "setup_models.py" in caplog.text


def test_a_bad_setting_is_named_and_not_worth_a_restart():
    result = subprocess.run(
        [sys.executable, "-m", "speechllm_device", "--dry-run"],
        env={**os.environ, "VAD_SILENCE_MS": "400ms"}, capture_output=True, text=True,
    )
    assert result.returncode == app.EXIT_NEEDS_FIXING
    assert "VAD_SILENCE_MS='400ms'" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("enabled", [True, False])
def test_interaction_log_can_be_turned_off(monkeypatch, sink, enabled):
    monkeypatch.setattr(
        app, "settings", dataclasses.replace(app.settings, interaction_log_enabled=enabled)
    )

    class OneUtterance(Capture):
        def frames(self):
            yield from [SPEECH] * 10 + [SILENCE] * 30

    monkeypatch.setattr(capture, "AudioCapture", OneUtterance)
    app.main([])
    assert app.settings.interaction_log.exists() is enabled
