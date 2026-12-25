"""
Audio Capture

Real-time microphone capture, yielding fixed-size int16 frames at the rate
Silero VAD requires (512 samples @ 16 kHz).

Two device realities this has to absorb:

* **USB microphones often refuse 16 kHz.** Most cheap capsules advertise only
  44.1/48 kHz. Set `AUDIO_CAPTURE_RATE=48000` and frames are captured at that
  rate and resampled down here, so everything downstream still sees clean
  16 kHz. The resampler is a stream that carries its filter across blocks:
  resampling each block on its own puts an edge artefact at every boundary, 31
  times a second. The price is up to two frames (64 ms) of delay.

* **Card ordering is not stable across boots.** `AUDIO_INPUT_DEVICE` accepts a
  substring of the device name (e.g. "USB") rather than an index, so a
  re-enumerated card doesn't silently switch the system to the wrong input.

PortAudio delivers blocks on its own thread. Only the block queue is shared with
it, under a lock; the resampler belongs to the thread that iterates `frames()`
and calls `drain()`.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterator

import numpy as np
from speechllm_core.settings import settings

logger = logging.getLogger(__name__)

# Blocks kept for a consumer that has fallen behind, about 2 s.
QUEUE_BLOCKS = 64


class AudioDeviceError(RuntimeError):
    """No usable capture device, or the one in use stopped delivering audio."""


def find_input_device(name_hint: str | int = "") -> int | None:
    """Resolve AUDIO_INPUT_DEVICE to a sounddevice index.

    Accepts a name substring ("GVAUDIO"), a bare index ("3"), or "" for the
    system default.

    Prefer the name. Card order is not stable across boots, so an index that
    works today can point at HDMI tomorrow — and HDMI has no capture channel,
    which surfaces as an unrelated-looking stream error. The index form exists
    as a bring-up escape hatch when a name is ambiguous.

    Note that ALSA PCM strings like "plug:hw:3,0" are NOT accepted here:
    sounddevice matches against PortAudio device names, not ALSA PCM names.
    Use the name substring, or fix /etc/asound.conf.
    """
    # Both escape hatches resolve without touching PortAudio, so a broken audio
    # backend cannot stop you forcing a known-good index during bring-up.
    if name_hint == "" or name_hint is None:
        return None

    if isinstance(name_hint, int) or str(name_hint).strip().isdigit():
        return int(name_hint)

    import sounddevice as sd

    name_hint = str(name_hint)
    devices = sd.query_devices()
    matches = [
        i
        for i, d in enumerate(devices)
        if d["max_input_channels"] > 0 and name_hint.lower() in d["name"].lower()
    ]
    if not matches:
        available = [
            f"[{i}] {d['name']}"
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]
        raise AudioDeviceError(
            f"AUDIO_INPUT_DEVICE={name_hint!r} matches no capture device.\n"
            "  Available inputs:\n    " + "\n    ".join(available) + "\n"
            "  Set AUDIO_INPUT_DEVICE in /etc/speechllm/device.env to a substring "
            "of one of the names above (or its index)."
        )
    if len(matches) > 1:
        logger.warning(
            "Multiple inputs match %r, using index %d (%s)",
            name_hint, matches[0], sd.query_devices()[matches[0]]["name"],
        )
    return matches[0]


def list_input_devices() -> list[tuple[int, str, int]]:
    """(index, name, default_samplerate) for every capture device."""
    import sounddevice as sd

    return [
        (i, d["name"], int(d["default_samplerate"]))
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


class AudioCapture:
    """Blocking frame iterator over the microphone.

    Usage:
        with AudioCapture() as capture:
            for frame in capture.frames():
                ...  # frame: int16 ndarray, shape (512,) at 16 kHz
    """

    def __init__(
        self,
        sample_rate: int | None = None,
        block_size: int | None = None,
        channels: int | None = None,
        device: str | int | None = None,
        capture_rate: int | None = None,
    ):
        self._sample_rate = sample_rate or settings.audio_sample_rate
        self._block_size = block_size or settings.audio_block_size
        self._channels = channels or settings.audio_channels

        hint = settings.audio_input_device if device is None else device
        self._device = hint if isinstance(hint, int) else find_input_device(hint or "")

        rate = settings.audio_capture_rate if capture_rate is None else capture_rate
        self._capture_rate = rate or self._sample_rate
        self._needs_resample = self._capture_rate != self._sample_rate

        if self._needs_resample:
            self._capture_block = round(
                self._block_size * self._capture_rate / self._sample_rate
            )
            logger.info(
                "Capturing at %d Hz → resampling to %d Hz (%d → %d samples/frame)",
                self._capture_rate, self._sample_rate, self._capture_block, self._block_size,
            )
        else:
            self._capture_block = self._block_size

        # Bounded: a stalled consumer loses the oldest audio, because stale frames
        # are worthless in a live conversation.
        self._blocks: deque[np.ndarray] = deque(maxlen=QUEUE_BLOCKS)
        self._ready = threading.Condition()
        self._overwritten = 0  # since the last read or drain
        self._lost_total = 0
        self._stream = None
        self._running = threading.Event()
        self._reset_resampler()

    # ── Lifecycle ────────────────────────────────────────────

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("Audio status: %s", status)
        # PortAudio reuses indata once this returns.
        block = indata[:, 0].copy()
        with self._ready:
            if len(self._blocks) == QUEUE_BLOCKS:
                self._overwritten += 1
            self._blocks.append(block)
            self._ready.notify()

    def start(self) -> None:
        import sounddevice as sd

        logger.info(
            "Starting capture: device=%s rate=%dHz block=%d ch=%d",
            self._device if self._device is not None else "default",
            self._capture_rate, self._capture_block, self._channels,
        )
        self._stream = sd.InputStream(
            samplerate=self._capture_rate,
            blocksize=self._capture_block,
            channels=self._channels,
            dtype=settings.audio_dtype,
            device=self._device,
            callback=self._callback,
        )
        self._stream.start()
        self._running.set()

    def stop(self) -> None:
        self._running.clear()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Capture stopped (%d blocks lost)", self._lost_total)

    def __enter__(self) -> AudioCapture:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    # ── Frames ───────────────────────────────────────────────

    def _reset_resampler(self) -> None:
        self._pending = np.zeros(0, dtype=np.int16)
        if self._needs_resample:
            import soxr

            self._resampler = soxr.ResampleStream(
                self._capture_rate, self._sample_rate, 1, dtype="int16"
            )

    def _next_block(self, timeout: float) -> np.ndarray:
        with self._ready:
            if not self._ready.wait_for(lambda: self._blocks, timeout):
                raise AudioDeviceError(
                    f"The microphone has delivered no audio for {timeout:g} s. "
                    "Check that it is still plugged in."
                )
            lost, self._overwritten = self._overwritten, 0
            block = self._blocks.popleft()
        if lost:
            self._lost_total += lost
            logger.warning("Fell behind the microphone: lost %d blocks", lost)
        return block

    def frames(self, timeout: float = 3.0) -> Iterator[np.ndarray]:
        """Yield int16 frames of exactly `block_size` samples at `sample_rate`.

        Raises AudioDeviceError if no audio arrives for `timeout` seconds. An
        unplugged USB microphone reports no error; its callbacks just stop.
        """
        while self._running.is_set():
            if self._pending.size < self._block_size:
                block = self._next_block(timeout)
                if self._needs_resample:
                    # Returns anything from nothing to two frames' worth.
                    block = self._resampler.resample_chunk(block)
                self._pending = np.concatenate([self._pending, block])
                continue
            frame = self._pending[: self._block_size]
            # Before the yield: the consumer may call drain() before it resumes us.
            self._pending = self._pending[self._block_size :]
            yield frame

    def drain(self) -> int:
        """Discard everything captured so far. Returns the number of blocks dropped.

        Called after playback: audio captured while the device was speaking is
        exactly what must never reach the VAD. That includes the tail held in the
        resampler. Blocks overwritten in the meantime were never wanted, so they
        do not count as lost.
        """
        with self._ready:
            dropped = len(self._blocks) + self._overwritten
            self._blocks.clear()
            self._overwritten = 0
        self._reset_resampler()
        return dropped
