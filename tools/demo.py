#!/usr/bin/env python3
"""
Try the response path on a laptop, with no doll, microphone or DFPlayer.

    python tools/demo.py ma susu lalala     # what the recognizer would have heard
    python tools/demo.py                    # the same, typed one per line
    python tools/demo.py --wav clip.wav     # a recording, through VAD and Whisper

For each sound it prints the label it was mapped to, the technique, the phrase
the child would hear and that phrase's file on the SD card.

Typed sounds need only Python. --wav runs the device's own pipeline, so it needs
packages/speechllm-device installed and `python setup_models.py` run once. The
file must be 16-bit PCM; any sample rate will do.
"""

from __future__ import annotations

import argparse
import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-core" / "src"))
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-device" / "src"))

from speechllm_core.bank.numbering import BANK_FOLDER, UiSound, track_for  # noqa: E402
from speechllm_core.detection.phonemes import extract_phoneme  # noqa: E402
from speechllm_core.routing.router import SemanticRouter, TherapyResponse  # noqa: E402
from speechllm_core.settings import settings  # noqa: E402

if TYPE_CHECKING:
    import numpy as np


def show(heard: str, response: TherapyResponse) -> None:
    label = response.phoneme
    if label == "NOISE":
        label = "not recognized"
    elif response.source == "fallback":
        label += " (too uncertain to act on)"
    track = track_for(response.bank_phoneme, response.bank_variant)
    print(f"heard      {heard!r}")
    print(f"label      {label}")
    print(f"technique  {response.technique}")
    print(f"phrase     {response.text}")
    print(f"track      {BANK_FOLDER:02d}/{track:03d}.mp3\n")


# ── Typed sounds ─────────────────────────────────────────────


def typed_lines() -> Iterator[str]:
    print("Type a sound and press Enter, for example: ma. Ctrl-D (Windows: Ctrl-Z) to stop.")
    for line in sys.stdin:
        if line.strip():
            yield line.strip()


# ── Recordings ───────────────────────────────────────────────


class WavCapture:
    """Stands in for AudioCapture, reading frames from a file."""

    def __init__(self, path: Path):
        import numpy as np

        with wave.open(str(path), "rb") as wav:
            if wav.getsampwidth() != 2:
                raise ValueError(f"it has {8 * wav.getsampwidth()}-bit samples")
            rate, channels = wav.getframerate(), wav.getnchannels()
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.int16)
        if rate != settings.audio_sample_rate:
            import soxr

            audio = soxr.resample(audio, rate, settings.audio_sample_rate)
        # An utterance ends on silence, which a trimmed recording may not have.
        silence = settings.audio_sample_rate * (settings.vad_silence_ms + 500) // 1000
        self._audio = np.concatenate([audio, np.zeros(silence, np.int16)])

    def frames(self) -> Iterator[np.ndarray]:
        size = settings.audio_block_size
        for start in range(0, len(self._audio) - size + 1, size):
            yield self._audio[start : start + size]

    def drain(self) -> int:
        return 0


class PrintingSink:
    """Prints each response beside the text that the recognizer returned for it."""

    def __init__(self, recognizer):
        self._recognizer = recognizer
        self._heard = ""

    def transcribe(self, audio: np.ndarray):
        result = self._recognizer.transcribe(audio)
        self._heard = result.text
        return result

    def speak(self, response: TherapyResponse) -> float:
        show(self._heard, response)
        return 0.0

    def play_ui(self, sound: UiSound, *, wait: bool = False) -> None:
        pass

    def close(self) -> None:
        pass


def play_recording(capture: WavCapture, vad, recognizer) -> int:
    """Run a recording through the device pipeline. Returns the utterance count."""
    from speechllm_device.pipeline.orchestrator import Orchestrator

    sink = PrintingSink(recognizer)
    orchestrator = Orchestrator(
        capture,
        vad,
        sink,
        SemanticRouter(),
        sink,
        cooldown_ms=0,
        noise_limit=0,  # show every sound, however many in a row are unrecognized
    )
    orchestrator.run()
    return orchestrator.stats.utterances


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sounds", nargs="*", metavar="sound", help='for example "ma"')
    parser.add_argument("--wav", type=Path, help="a recording to run through the pipeline")
    args = parser.parse_args(argv)

    if args.wav is None:
        router = SemanticRouter()
        for sound in args.sounds or typed_lines():
            show(sound, router.route(extract_phoneme(sound, 1.0)))
        return 0

    try:
        from speechllm_device.input.stt import WhisperRecognizer
        from speechllm_device.input.vad import SileroVAD

        capture = WavCapture(args.wav)
    except ImportError as e:
        print(f"--wav needs the device package ({e}). Run: pip install -r requirements-dev.txt")
        return 1
    except OSError as e:
        print(f"Could not read {args.wav}: {e.strerror}")
        return 1
    except (EOFError, ValueError, wave.Error) as e:
        print(f"{args.wav} is not a 16-bit PCM WAV file ({str(e) or 'it is empty'}).")
        print("Convert it first: ffmpeg -i recording.m4a -ac 1 -c:a pcm_s16le clip.wav")
        return 1

    try:
        vad, recognizer = SileroVAD(), WhisperRecognizer()
    except Exception as e:  # noqa: BLE001 - onnxruntime and huggingface-hub raise their own types
        print(f"Could not load the models: {e}\nRun: python setup_models.py")
        return 1

    if not play_recording(capture, vad, recognizer):
        print("No speech detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
