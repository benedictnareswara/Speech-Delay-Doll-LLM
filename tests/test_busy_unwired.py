"""DFPlayer sink with the BUSY line not wired (the reference build).

With no BUSY wire the sink must time playback straight from the manifest,
without first waiting out BUSY_ASSERT_TIMEOUT_S for a pin that will never move.
"""

from types import SimpleNamespace

import pytest
import speechllm_device.output.dfplayer_sink as sink_mod
from speechllm_core.bank.numbering import UiSound
from speechllm_device.hardware.gpio import MockBusyPin, open_busy_pin
from speechllm_device.output.dfplayer_sink import DFPlayerSink


class _FakePlayer:
    def __init__(self):
        self.played = []

    def play(self, folder, track):
        self.played.append((folder, track))

    def poll(self):
        return []

    def close(self):
        pass


def _manifest():
    track = SimpleNamespace(phoneme="MA", variant=0, duration_ms=3200)
    return SimpleNamespace(
        tracks=[track], ui_tracks={}, ui_durations_ms={"ready": 900}, track_number=lambda p, v: 6
    )


def test_force_mock_returns_unavailable_pin():
    pin = open_busy_pin(force_mock=True)
    assert isinstance(pin, MockBusyPin)
    assert pin.available is False


@pytest.fixture
def clock(monkeypatch):
    """Time that only passes when the sink sleeps."""
    fake = SimpleNamespace(now=0.0)
    fake.monotonic = lambda: fake.now
    fake.sleep = lambda s: setattr(fake, "now", fake.now + s)
    monkeypatch.setattr(sink_mod, "time", fake)
    return fake


def _response(variant=0):
    return SimpleNamespace(
        bank_phoneme="MA", bank_variant=variant, phoneme="MA", text="Mama!", source="test"
    )


def test_unwired_waits_the_manifest_duration_only(clock):
    player = _FakePlayer()
    DFPlayerSink(player, _manifest(), MockBusyPin()).speak(_response())

    assert player.played == [(1, 6)]
    assert clock.now == pytest.approx(3.2 + sink_mod.START_ALLOWANCE_S)


def test_ui_sound_blocks_only_when_asked(clock):
    sink = DFPlayerSink(_FakePlayer(), _manifest(), MockBusyPin())
    sink.play_ui(UiSound.READY)
    assert clock.now == 0
    sink.play_ui(UiSound.READY, wait=True)
    assert clock.now == pytest.approx(0.9 + sink_mod.START_ALLOWANCE_S)


def test_unknown_duration_waits_as_long_as_the_longest_track(clock):
    # Zero here would reopen the microphone while the sound is still playing.
    sink = DFPlayerSink(_FakePlayer(), _manifest(), MockBusyPin())
    sink.play_ui(UiSound.ERROR, wait=True)
    assert clock.now >= 3.2


def test_no_durations_at_all_still_waits(clock):
    manifest = _manifest()
    manifest.tracks[0].duration_ms = 0
    DFPlayerSink(_FakePlayer(), manifest, MockBusyPin()).speak(_response())
    assert clock.now >= sink_mod.UNKNOWN_DURATION_S


def test_wired_busy_survives_the_gap_between_chime_and_reply(clock):
    # Busy with the chime, released for 100 ms, then busy with the reply until 4 s.
    pin = SimpleNamespace(
        available=True, is_busy=lambda: clock.now < 0.5 or 0.6 <= clock.now < 4.0
    )
    DFPlayerSink(_FakePlayer(), _manifest(), pin).speak(_response())
    assert clock.now >= 4.0


def test_busy_wired_defaults_to_false(monkeypatch):
    monkeypatch.delenv("DFPLAYER_BUSY_WIRED", raising=False)
    from speechllm_core.settings import Settings

    assert Settings().dfplayer_busy_wired is False
    monkeypatch.setenv("DFPLAYER_BUSY_WIRED", "1")
    assert Settings().dfplayer_busy_wired is True
