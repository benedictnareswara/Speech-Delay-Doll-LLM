"""
DFPlayer Audio Sink

Maps a TherapyResponse to a pre-rendered track on the DFPlayer's SD card and
plays it, blocking until it has finished: until the BUSY line clears where that is
wired, otherwise for the track's length in the manifest.

The mapping is by `(bank_phoneme, bank_variant)` — the router reports exactly
which template variant it chose — not by matching the response text. Text
matching would break as soon as two phrases in different pools shared wording.

Responses with no bank position raise UnspeakableResponse: this device has no
runtime text-to-speech, and silently playing an unrelated phrase would be worse
than reporting the failure.
"""

from __future__ import annotations

import logging
import time

from speechllm_core.bank.manifest import BankManifest
from speechllm_core.bank.numbering import BANK_FOLDER, UI_FOLDER, UiSound
from speechllm_core.routing.router import TherapyResponse

from speechllm_device.hardware.dfplayer import DFPlayer
from speechllm_device.hardware.gpio import BusyPin
from speechllm_device.output.base import UnspeakableResponse

logger = logging.getLogger(__name__)

# The module takes a moment to pull BUSY low after the play command. Without
# this grace period, is_busy() reads "idle" immediately and we would treat a
# track that is about to start as already finished.
BUSY_ASSERT_TIMEOUT_S = 0.6
BUSY_POLL_INTERVAL_S = 0.02

# BUSY has to stay clear this long to count as finished. A reply can interrupt the
# thinking chime, and the line may release between the two tracks.
BUSY_CLEAR_S = 0.2

# Allowance for the gap between the play command and the first sound, added to
# every timed wait. Not measured on hardware; SPEAK_COOLDOWN_MS is the knob to
# raise if the device still hears the end of its own phrases.
START_ALLOWANCE_S = 0.3

# How often a timed wait checks the module for error reports.
FAULT_POLL_INTERVAL_S = 0.1

# Only used when the manifest has no durations at all. Longer than every phrase in
# the current bank (4.7 s).
UNKNOWN_DURATION_S = 5.0


class DFPlayerSink:
    """Plays pre-rendered phrases through a DFPlayer Mini."""

    def __init__(
        self,
        player: DFPlayer,
        manifest: BankManifest,
        busy_pin: BusyPin,
        *,
        playback_timeout_s: float = 15.0,
    ):
        self._player = player
        self._manifest = manifest
        self._busy = busy_pin
        self._timeout = playback_timeout_s
        # Stands in for a track whose length was never measured. Reopening the
        # microphone late costs a pause; reopening it early makes the device
        # answer itself.
        longest_ms = max((t.duration_ms for t in manifest.tracks), default=0)
        self._unknown_s = longest_ms / 1000.0 or UNKNOWN_DURATION_S

    # ── Playback ─────────────────────────────────────────────

    def speak(self, response: TherapyResponse) -> float:
        if response.bank_phoneme is None or response.bank_variant is None:
            raise UnspeakableResponse(
                f"Response from {response.source!r} has no pre-rendered track: {response.text!r}"
            )

        try:
            track = self._manifest.track_number(response.bank_phoneme, response.bank_variant)
        except KeyError as e:
            raise UnspeakableResponse(str(e)) from e

        start = time.monotonic()
        logger.info(
            "say %02d/%03d [%s] %s",
            BANK_FOLDER, track, response.phoneme, response.text,
        )
        self._player.play(BANK_FOLDER, track)
        self._wait_for_playback(self._expected_duration_ms(response))
        return time.monotonic() - start

    def play_ui(self, sound: UiSound, *, wait: bool = False) -> None:
        name = sound.name.lower()
        track = self._manifest.ui_tracks.get(name, int(sound))
        logger.debug("ui %s: %02d/%03d", name, UI_FOLDER, track)
        self._player.play(UI_FOLDER, track)
        # Without `wait` the sound may still be playing when the reply is ready.
        # That is fine: the module drops the current track for the new one, and
        # cutting off a hum beats delaying the answer.
        if wait:
            self._wait_for_playback(self._manifest.ui_durations_ms.get(name, 0))

    def close(self) -> None:
        self._player.close()
        self._busy.close()

    # ── Waiting for playback ─────────────────────────────────

    def _expected_duration_ms(self, response: TherapyResponse) -> int:
        for t in self._manifest.tracks:
            if t.phoneme == response.bank_phoneme and t.variant == response.bank_variant:
                return t.duration_ms
        return 0

    def _wait_for_playback(self, expected_ms: int) -> None:
        """Block until the track is over. `expected_ms` of 0 means unknown."""
        expected_s = expected_ms / 1000.0 if expected_ms > 0 else self._unknown_s

        # No BUSY wire: time it rather than first burning BUSY_ASSERT_TIMEOUT_S.
        if not self._busy.available:
            self._wait_timed(expected_s)
            return

        # 1. Wait for BUSY to assert, confirming the track actually started.
        deadline = time.monotonic() + BUSY_ASSERT_TIMEOUT_S
        while not self._busy.is_busy():
            if time.monotonic() >= deadline:
                # Miswired pin or missing track. Keep the mic gated for the
                # phrase's length in case it is playing after all.
                logger.debug("BUSY never asserted; timing %.2fs from the manifest", expected_s)
                self._wait_timed(expected_s)
                return
            time.sleep(BUSY_POLL_INTERVAL_S)

        # 2. Wait for it to clear, and stay clear.
        started = last_busy = time.monotonic()
        while (now := time.monotonic()) - last_busy < BUSY_CLEAR_S:
            if now - started > self._timeout:
                logger.warning(
                    "BUSY still asserted after %.0fs — module may have hung; continuing",
                    self._timeout,
                )
                break
            time.sleep(BUSY_POLL_INTERVAL_S)
            if self._busy.is_busy():
                last_busy = time.monotonic()
        self._player.poll()

    def _wait_timed(self, seconds: float) -> None:
        """Wait out a track's length, logging anything the module reports meanwhile."""
        deadline = time.monotonic() + seconds + START_ALLOWANCE_S
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(remaining, FAULT_POLL_INTERVAL_S))
            self._player.poll()
