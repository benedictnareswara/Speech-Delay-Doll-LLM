"""
Tests for microphone capture: queueing, resampling and losing the device.

`sounddevice` needs the PortAudio library even to import, so a fake module stands
in for it. Tests push blocks through the callback exactly as PortAudio would.
"""

import logging
import sys
import types

import numpy as np
import pytest

pytest.importorskip("soxr")

from speechllm_device.input.capture import AudioCapture, AudioDeviceError

RATE = 16000


class FakeInputStream:
    def __init__(self, *, blocksize, channels, callback, **_):
        self._blocksize = blocksize
        self._channels = channels
        self._callback = callback
        # PortAudio reuses one buffer for every callback.
        self._buffer = np.zeros((blocksize, channels), dtype=np.int16)

    def start(self): ...
    def stop(self): ...
    def close(self): ...

    def deliver(self, samples):
        """Call the callback once per whole block in `samples`."""
        for start in range(0, len(samples) - self._blocksize + 1, self._blocksize):
            self._buffer[:] = samples[start : start + self._blocksize, None]
            self._callback(self._buffer, self._blocksize, None, None)


@pytest.fixture
def open_capture(monkeypatch):
    module = types.SimpleNamespace(InputStream=FakeInputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    captures = []

    def _open(rate=RATE):
        capture = AudioCapture(
            sample_rate=RATE, block_size=512, channels=1, device="", capture_rate=rate
        )
        capture.start()
        captures.append(capture)
        return capture, capture._stream

    yield _open
    for capture in captures:
        capture.stop()


def take(capture, count):
    frames = capture.frames(timeout=0.01)
    return [next(frames) for _ in range(count)]


def tone(freq, rate, seconds):
    t = np.arange(int(rate * seconds)) / rate
    return (10000 * np.sin(2 * np.pi * freq * t)).astype(np.int16)


class TestResampling:
    @pytest.mark.parametrize("rate", [48000, 44100])
    def test_no_artefact_at_block_boundaries(self, open_capture, rate):
        capture, stream = open_capture(rate)
        stream.deliver(tone(1000, rate, 1.5))
        # 46 frames went in. Only the filter delay may be missing.
        frames = take(capture, 44)

        assert {f.shape for f in frames} == {(512,)}
        assert {f.dtype for f in frames} == {np.dtype(np.int16)}

        # A pure tone in must be the same pure tone out. Skip the filter's onset.
        audio = np.concatenate(frames[2:]).astype(float)
        t = np.arange(len(audio)) / RATE
        basis = np.column_stack([np.sin(2 * np.pi * 1000 * t), np.cos(2 * np.pi * 1000 * t)])
        fit = basis @ np.linalg.lstsq(basis, audio, rcond=None)[0]
        error_db = 10 * np.log10(np.mean((audio - fit) ** 2) / np.mean(fit**2))
        assert error_db < -60


class TestDrain:
    @pytest.mark.parametrize("rate", [16000, 48000])
    def test_nothing_captured_before_the_drain_is_heard_after_it(self, open_capture, rate):
        capture, stream = open_capture(rate)
        stream.deliver(tone(1000, rate, 0.5))
        frames = capture.frames(timeout=0.01)
        next(frames)

        assert capture.drain() > 0
        stream.deliver(np.zeros(rate // 2, dtype=np.int16))

        after = np.concatenate([next(frames) for _ in range(8)])
        # soxr dithers, so silence comes out as the odd ±1.
        assert np.abs(after).max() <= 2

    def test_overflow_while_gated_is_not_reported(self, open_capture, caplog):
        capture, stream = open_capture()
        with caplog.at_level(logging.WARNING):
            stream.deliver(np.zeros(100 * 512, dtype=np.int16))
            assert capture.drain() == 100
            stream.deliver(np.ones(512, dtype=np.int16))
            next(capture.frames(timeout=0.01))
        assert caplog.records == []


class TestQueue:
    def test_a_stalled_reader_loses_the_oldest_audio(self, open_capture, caplog):
        capture, stream = open_capture()
        numbered = np.repeat(np.arange(100, dtype=np.int16), 512)
        with caplog.at_level(logging.WARNING):
            stream.deliver(numbered)
            heard = [int(f[0]) for f in take(capture, 64)]
        assert heard == list(range(36, 100))
        assert [r.getMessage() for r in caplog.records] == [
            "Fell behind the microphone: lost 36 blocks"
        ]


class TestUnpluggedMicrophone:
    # On the old code frames() never returned, so run it where it can be abandoned.
    def test_frames_raises_when_audio_stops_arriving(self, open_capture):
        import threading

        capture, stream = open_capture()
        stream.deliver(np.ones(2 * 512, dtype=np.int16))
        result = []

        def listen():
            try:
                for frame in capture.frames(timeout=0.05):
                    result.append(frame)
            except AudioDeviceError as e:
                result.append(e)

        listener = threading.Thread(target=listen, daemon=True)
        listener.start()
        listener.join(timeout=2)

        assert not listener.is_alive()
        assert len(result) == 3
        assert "no audio" in str(result[-1])
