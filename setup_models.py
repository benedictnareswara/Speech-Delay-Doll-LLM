"""
Fetch the two models the device needs.

    python setup_models.py

  1. Silero VAD (2 MB), from GitHub, to VAD_MODEL_PATH (default: models/)
  2. Whisper weights (about 75 MB for tiny), from Hugging Face, to HF_HOME

Needs a network connection and both packages installed. Which model to fetch and
where to put it come from the same settings the device app reads, including
/etc/speechllm/device.env when it exists, so what is staged is what gets loaded.

Safe to run again: a model that is already present and intact is kept. Exits
non-zero if either model is not ready afterwards.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from speechllm_core.settings import settings

# Pinned to a tag, not master: the upstream file has changed its ONNX inputs in
# place before (see input/vad.py). Changing the tag means changing the checksum.
SILERO_URL = (
    "https://github.com/snakers4/silero-vad/raw/v5.1/src/silero_vad/data/silero_vad.onnx"
)
SILERO_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_silero(dest: Path) -> None:
    """Put the pinned Silero model at `dest`, replacing a damaged or different one."""
    if dest.exists():
        if _sha256(dest.read_bytes()) == SILERO_SHA256:
            print(f"Silero VAD: already at {dest}")
            return
        print(f"Silero VAD: {dest} is not the pinned version, replacing it")

    print(f"Silero VAD: downloading {SILERO_URL}")
    with urllib.request.urlopen(SILERO_URL, timeout=60) as response:
        data = response.read()
    if _sha256(data) != SILERO_SHA256:
        raise RuntimeError(f"checksum mismatch in the {len(data)} bytes received; not saved")

    # Written beside the target and renamed, so an interruption cannot leave half
    # a model under the real name.
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, dest)
    print(f"Silero VAD: saved to {dest}")


def fetch_whisper() -> None:
    """Download the Whisper weights if needed, and load them to prove they work."""
    from faster_whisper import WhisperModel

    size = settings.stt_model_size
    print(f"Whisper: loading '{size}', downloading it first if it is not cached")
    WhisperModel(size, device="cpu", compute_type=settings.stt_compute_type)
    print(f"Whisper: '{size}' ready in {os.getenv('HF_HOME', '~/.cache/huggingface')}")


def main() -> int:
    # device.env turns this on for the service. This script is the one that downloads.
    os.environ.pop("HF_HUB_OFFLINE", None)

    failed = []
    for name, fetch in [
        ("Silero VAD", lambda: fetch_silero(settings.vad_model_path)),
        ("Whisper", fetch_whisper),
    ]:
        try:
            fetch()
        except Exception as e:  # noqa: BLE001 - reported below, and the other is still worth having
            print(f"{name}: FAILED: {e}", file=sys.stderr)
            failed.append(name)

    if failed:
        print(f"\nNot ready: {', '.join(failed)}. The device app will not start.", file=sys.stderr)
        return 1
    print("\nBoth models are ready. Try: python -m speechllm_device --dry-run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
