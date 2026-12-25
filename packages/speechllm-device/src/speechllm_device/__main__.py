"""
SpeechLLM Device — Entry Point

    python -m speechllm_device                 # normal run (systemd uses this)
    python -m speechllm_device --dry-run       # no DFPlayer; log responses only
    python -m speechllm_device --list-devices  # show input devices and exit

Startup order matters. Models load before the DFPlayer is opened so a missing
ONNX file fails fast, and the phrase bank is validated against templates.py
before the first sound plays — a stale SD card means the child hears the wrong
response to their sound, which is worse than refusing to start.

Exit codes, which speechllm.service acts on:

    0  asked to stop (SIGTERM or Ctrl-C)
    1  something failed that a restart may cure: a USB device missing or
       unplugged, or the recognizer failing repeatedly
    2  a person has to fix it: a bad setting, no models, or a phrase bank that
       does not match
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from types import FrameType
from typing import NoReturn

EXIT_RETRY = 1
EXIT_NEEDS_FIXING = 2

# Settings are read on import, so a typo in device.env surfaces right here.
try:
    from speechllm_core.settings import settings
except ValueError as e:
    print(f"Bad setting: {e}. Correct it in /etc/speechllm/device.env.", file=sys.stderr)
    raise SystemExit(EXIT_NEEDS_FIXING) from None

from speechllm_core.bank.manifest import BankManifest, BankMismatchError  # noqa: E402
from speechllm_core.routing.router import SemanticRouter  # noqa: E402

logger = logging.getLogger("speechllm")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s │ %(name)-28s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # These are noisy at DEBUG and drown out the pipeline's own logs.
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)


def _build_sink(dry_run: bool, manifest: BankManifest):
    from speechllm_device.output.null_sink import NullSink

    if dry_run or settings.audio_sink == "null":
        logger.info("Audio sink: null (dry run — nothing will be played)")
        return NullSink(simulate_duration=True)

    from speechllm_device.hardware.dfplayer import DFPlayer
    from speechllm_device.hardware.gpio import open_busy_pin
    from speechllm_device.output.dfplayer_sink import DFPlayerSink

    player = DFPlayer(settings.dfplayer_port, settings.dfplayer_baud)
    player.open()
    player.set_volume(settings.dfplayer_volume)

    busy = open_busy_pin(
        settings.dfplayer_gpiochip,
        settings.dfplayer_busy_gpio,
        force_mock=not settings.dfplayer_busy_wired,
    )
    if not settings.dfplayer_busy_wired:
        logger.info("BUSY line not wired: playback timed from manifest durations")
    logger.info(
        "Audio sink: DFPlayer on %s, volume %d/30", settings.dfplayer_port, settings.dfplayer_volume
    )
    return DFPlayerSink(player, manifest, busy, playback_timeout_s=settings.playback_timeout_s)


def _stop(signum: int, _frame: FrameType | None) -> NoReturn:
    """Turn a shutdown signal into an exception.

    Raising interrupts the waits for audio and for playback. Whisper is native
    code, so there it takes effect when the current call returns.
    """
    logger.info("%s: stopping", signal.Signals(signum).name)
    raise SystemExit(0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="speechllm-device")
    parser.add_argument("--dry-run", action="store_true", help="log responses instead of playing")
    parser.add_argument("--list-devices", action="store_true", help="list audio inputs and exit")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)

    if args.list_devices:
        from speechllm_device.input.capture import list_input_devices

        print(f"{'idx':>4}  {'default Hz':>10}  name")
        for index, name, rate in list_input_devices():
            print(f"{index:>4}  {rate:>10}  {name}")
        return 0

    # ── Phrase bank ──────────────────────────────────────────
    try:
        manifest = BankManifest.load(settings.bank_manifest)
        manifest.require_valid()
    except FileNotFoundError:
        logger.error(
            "No phrase bank at %s. Run: python tools/render_bank.py", settings.bank_manifest
        )
        return EXIT_NEEDS_FIXING
    except BankMismatchError as e:
        logger.error("%s", e)
        return EXIT_NEEDS_FIXING
    logger.info(
        "Phrase bank: %d tracks, voice=%s, rendered %s",
        len(manifest.tracks), manifest.voice, manifest.rendered_at or "unknown",
    )

    # ── Models ───────────────────────────────────────────────
    from speechllm_device.input.stt import build_recognizer
    from speechllm_device.input.vad import SileroVAD

    warm_start = time.monotonic()
    try:
        vad = SileroVAD(str(settings.vad_model_path))
        recognizer = build_recognizer()
    except Exception as e:  # noqa: BLE001 - every library here has its own
        logger.error("Could not load the models: %s", e)
        logger.error("With a network connection, run: python setup_models.py")
        return EXIT_NEEDS_FIXING
    logger.info("Models loaded in %.1fs", time.monotonic() - warm_start)

    # Until here the default action, dying at once, is the right one.
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    # ── Audio out ────────────────────────────────────────────
    try:
        sink = _build_sink(args.dry_run, manifest)
    except Exception as e:  # noqa: BLE001
        logger.error("Could not open the audio sink: %s", e)
        logger.error("Check the DFPlayer wiring, that %s exists, and that you are "
                     "in the 'dialout' group.", settings.dfplayer_port)
        return EXIT_RETRY

    # ── Capture + run ────────────────────────────────────────
    from speechllm_device.input.capture import AudioCapture, AudioDeviceError
    from speechllm_device.pipeline.interaction_log import InteractionLog
    from speechllm_device.pipeline.orchestrator import Orchestrator

    log = None
    if settings.interaction_log_enabled:
        log = InteractionLog(
            settings.interaction_log, max_bytes=settings.interaction_log_max_kb * 1024
        )
        logger.info("Transcripts are kept in %s", settings.interaction_log)

    try:
        with AudioCapture() as capture:
            Orchestrator(capture, vad, recognizer, SemanticRouter(), sink, log=log).run()
        logger.error("Audio capture ended")
    except AudioDeviceError as e:
        logger.error("%s", e)
        logger.error("To see the inputs: python -m speechllm_device --list-devices")
    except Exception:
        logger.exception("Stopping after an unexpected error")
    finally:
        # A second signal must not cut this short and leave a phrase playing.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        sink.close()
    return EXIT_RETRY


if __name__ == "__main__":
    raise SystemExit(main())
