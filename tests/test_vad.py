"""
Tests for the Silero wrapper against a fake ONNX session.

The real model is a download, and the ways to misuse it raise nothing: it accepts
a frame without its context and returns wrong probabilities. So these tests check
what the session is fed.
"""

import types

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from speechllm_device.input.vad import SileroVAD


class FakeSession:
    """Records its inputs. Each call returns state filled with the call number."""

    def __init__(self, inputs):
        self._inputs = inputs
        self.calls = []
        self.probability = 0.9

    def get_inputs(self):
        return [types.SimpleNamespace(name=name) for name in self._inputs]

    def run(self, _outputs, feed):
        assert set(feed) == set(self._inputs)
        self.calls.append(feed)
        state = [
            np.full_like(feed[name], len(self.calls))
            for name in self._inputs
            if name in ("state", "h", "c")
        ]
        return [np.array([[self.probability]], dtype=np.float32), *state]


@pytest.fixture
def make_vad(monkeypatch):
    def _make(*inputs):
        session = FakeSession(inputs)
        monkeypatch.setattr("onnxruntime.InferenceSession", lambda *_, **__: session)
        return SileroVAD("fake.onnx"), session

    return _make


def ramp(start):
    return np.arange(start, start + 512, dtype=np.int16)


def test_v5_gets_the_tail_of_the_previous_frame(make_vad):
    vad, session = make_vad("input", "state", "sr")
    assert vad.model_generation == "v5+"
    vad.detect(ramp(1))
    vad.detect(ramp(513))

    first, second = (np.rint(c["input"] * 32768).astype(int) for c in session.calls)
    assert first.tolist() == [[0] * 64 + list(range(1, 513))]
    assert second.tolist() == [list(range(449, 1025))]
    assert session.calls[1]["state"].shape == (2, 1, 128)
    assert (session.calls[1]["state"] == 1).all()


def test_v4_gets_the_bare_frame(make_vad):
    vad, session = make_vad("input", "h", "c", "sr")
    assert vad.model_generation == "v4"
    vad.detect(ramp(1))
    vad.detect(ramp(513))

    second = session.calls[1]
    assert np.rint(second["input"] * 32768).astype(int).tolist() == [list(range(513, 1025))]
    assert second["h"].shape == second["c"].shape == (2, 1, 64)
    assert (second["h"] == 1).all() and (second["c"] == 1).all()


def test_reset_forgets_the_previous_audio(make_vad):
    vad, session = make_vad("input", "state", "sr")
    vad.detect(ramp(1))
    vad.reset()
    vad.detect(ramp(1))
    np.testing.assert_array_equal(session.calls[0]["input"], session.calls[1]["input"])
    assert not session.calls[1]["state"].any()


def test_threshold_is_inclusive(make_vad):
    vad, session = make_vad("input", "state", "sr")
    vad._threshold = 0.5
    session.probability = 0.5
    assert vad.detect(ramp(0)) == (True, 0.5)
    session.probability = 0.25
    assert vad.detect(ramp(0)) == (False, 0.25)


@pytest.mark.parametrize("size", [511, 576])
def test_wrong_frame_size_is_refused(make_vad, size):
    vad, _ = make_vad("input", "state", "sr")
    with pytest.raises(ValueError, match="512"):
        vad.detect(np.zeros(size, dtype=np.int16))


def test_unknown_model_is_refused(make_vad):
    with pytest.raises(RuntimeError, match="Unrecognized"):
        make_vad("input", "sr")
