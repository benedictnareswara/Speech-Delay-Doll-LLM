#!/usr/bin/env python3
"""
Render the phrase bank to MP3 files for the DFPlayer's SD card.

Runs on your laptop, not the device. This is the only place a text-to-speech
service is used — the Orange Pi never synthesizes anything at runtime, which is
what lets it work with no network and no API key.

    python tools/render_bank.py                      # gTTS, free, no key
    python tools/render_bank.py --voice google-cloud # better id-ID voices
    python tools/render_bank.py --dry-run            # list what would be synthesized
    python tools/render_bank.py --force              # re-render everything

Output (default assets/bank/):

    01/001.mp3 … 01/105.mp3   therapy phrases
    02/001.mp3 … 02/003.mp3   ready / thinking / error tones
    manifest.json             index, committed to git

Only changed phrases are re-synthesized: each phrase's text and render settings
are hashed and compared against the existing manifest, so editing one template
costs one API call rather than 105. Existing audio is found by that hash and not
by track number, because adding a phrase renumbers every track after it.

New audio collects in <out>/.pending, and the numbered files and the manifest are
replaced only once every phrase is there. A run that stops early leaves the
previous bank untouched, and the next run picks up from .pending.

Requires ffmpeg and ffprobe.

Copying to the card — FAT32, MBR, <=32GB. Full instructions in
deploy/orangepi/SETUP.md Phase 4.

    Windows (admin PowerShell):
        diskpart  ->  clean / create partition primary / format fs=fat32
        robocopy .\\assets\\bank\\01 E:\\01 /E
        robocopy .\\assets\\bank\\02 E:\\02 /E

    macOS:
        diskutil eraseDisk FAT32 BANK MBRFormat /dev/diskN
        cp -R assets/bank/01 assets/bank/02 /Volumes/BANK/
        dot_clean /Volumes/BANK && find /Volumes/BANK -name '._*' -delete

That last step is not optional on macOS. Finder writes AppleDouble `._` files
that the DFPlayer counts as tracks, shifting every index.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-core" / "src"))

from speechllm_core.bank.manifest import (  # noqa: E402
    MANIFEST_VERSION,
    BankManifest,
    Track,
)
from speechllm_core.bank.numbering import UI_FOLDER, UiSound, iter_bank_entries  # noqa: E402

# Short, non-verbal tones. Rendered as speech only as a fallback; prefer
# dropping real chime files in assets/ui_source/ (ready.mp3 etc.) and they will
# be used verbatim.
UI_SOUNDS: dict[UiSound, str] = {
    UiSound.READY: "Halo sayang!",
    UiSound.THINKING: "Mmm...",
    UiSound.ERROR: "Aduh, coba lagi ya!",
}


def sha_of(text: str, voice: str, *, normalized: bool = True) -> str:
    """Hash the inputs that determine the audio, so re-renders are incremental.

    Loudness normalization is the default and adds nothing to the hash, which
    keeps manifests written before it was tracked valid.
    """
    suffix = "" if normalized else "\x00raw"
    return hashlib.sha256(f"{voice}\x00{text}{suffix}".encode()).hexdigest()[:16]


# ── TTS backends ─────────────────────────────────────────────

# gTTS talks to an undocumented Google Translate endpoint that rate-limits
# bursts. Rendering 105 phrases back-to-back reliably trips it, so every
# synthesis is retried with backoff and paced with a small delay.
SYNTH_ATTEMPTS = 4
SYNTH_BACKOFF_S = 3.0
GTTS_PACING_S = 0.4


def with_retry(fn, *args, attempts: int = SYNTH_ATTEMPTS, **kwargs) -> None:
    """Call a synthesizer, retrying transient network/rate-limit failures."""
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            fn(*args, **kwargs)
            return
        except Exception as e:  # noqa: BLE001 - any failure is worth a retry here
            last = e
            if attempt < attempts:
                delay = SYNTH_BACKOFF_S * attempt
                print(f"    … attempt {attempt} failed ({e}); retrying in {delay:.0f}s")
                time.sleep(delay)
    raise RuntimeError(f"synthesis failed after {attempts} attempts: {last}")


def synth_gtts(text: str, dest: Path, lang: str = "id") -> None:
    from gtts import gTTS

    # slow=True gives clearer articulation, which is the point for a child
    # learning to form these sounds.
    gTTS(text=text, lang=lang, slow=True).save(str(dest))
    time.sleep(GTTS_PACING_S)


def synth_google_cloud(text: str, dest: Path, voice_name: str = "id-ID-Wavenet-A") -> None:
    from google.cloud import texttospeech

    client = texttospeech.TextToSpeechClient()
    response = client.synthesize_speech(
        input=texttospeech.SynthesisInput(text=text),
        voice=texttospeech.VoiceSelectionParams(language_code="id-ID", name=voice_name),
        audio_config=texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3,
            speaking_rate=0.85,   # slower than default: these are teaching prompts
            pitch=2.0,            # slightly brighter, reads as warmer to children
        ),
    )
    dest.write_bytes(response.audio_content)


SYNTHESIZERS = {
    "gtts": synth_gtts,
    "google-cloud": synth_google_cloud,
}


# ── Post-processing ──────────────────────────────────────────


def normalize(path: Path) -> None:
    """Even out loudness so no phrase startles a toddler.

    EBU R128 at -16 LUFS, a common target for speech playback.
    """
    tmp = path.with_suffix(".norm.mp3")
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(path),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-codec:a", "libmp3lame", "-b:a", "64k", "-ar", "44100", "-ac", "1",
            str(tmp),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not normalize the audio: {result.stderr.strip()[:200]}")
    tmp.replace(path)


def duration_ms(path: Path) -> int:
    """Probe the length of a file, raising if it is not playable audio.

    Without a BUSY wire the device keeps the microphone gated for exactly this
    long, so an unknown length must stop the render and not be recorded as 0.
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        ms = int(float(result.stdout.strip()) * 1000)
    except ValueError:
        ms = 0
    if ms <= 0:
        raise RuntimeError(f"{path} is not playable audio")
    return ms


# Slack for ffprobe versions that estimate MP3 length slightly differently.
DURATION_TOLERANCE_MS = 60


# ── Reuse ────────────────────────────────────────────────────


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def existing_audio(out_dir: Path) -> dict[str, Path]:
    """Map each hash in the current manifest to the file that holds its audio.

    The MP3s are not in git, so the files here can be older than the manifest
    that was just pulled. A file is reused only if it is the one the manifest
    describes. Manifests without audio hashes have only the lengths to go by, and
    single phrases can share a length, so there all of them have to agree.
    """
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        tracks = BankManifest.load(manifest_path).tracks
    except Exception as e:  # noqa: BLE001
        print(f"Ignoring unreadable manifest ({e}); rendering everything.")
        return {}
    present = [(t, out_dir / t.filename) for t in tracks if (out_dir / t.filename).exists()]
    if any(not t.audio_sha256 for t, _ in present):
        if all(same_length(path, t.duration_ms) for t, path in present):
            return {t.sha256: path for t, path in present}
        print("The audio here is not what the manifest describes; rendering everything.")
        return {}
    return {t.sha256: path for t, path in present if hash_file(path) == t.audio_sha256}


def same_length(path: Path, expected_ms: int) -> bool:
    try:
        return abs(duration_ms(path) - expected_ms) <= DURATION_TOLERANCE_MS
    except RuntimeError:
        return False


def render(synth: Callable[[str, Path], None], text: str, dest: Path, *, loudnorm: bool) -> None:
    """Synthesize to a temporary name, so `dest` only ever holds finished audio."""
    part = dest.with_suffix(".part.mp3")
    with_retry(synth, text, part)
    if loudnorm:
        normalize(part)
    duration_ms(part)
    part.replace(dest)


def replace_file(source: Path, dest: Path) -> None:
    """Copy so that an interruption cannot leave a truncated `dest`."""
    part = dest.with_suffix(".part.mp3")
    shutil.copyfile(source, part)
    part.replace(dest)


# ── Main ─────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--voice", choices=sorted(SYNTHESIZERS), default="gtts")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "bank")
    parser.add_argument(
        "--force", action="store_true", help="ignore the current bank and re-render every phrase"
    )
    parser.add_argument("--no-normalize", action="store_true", help="skip loudness normalization")
    parser.add_argument("--dry-run", action="store_true", help="list what would be synthesized")
    args = parser.parse_args(argv)

    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        print(f"! {' and '.join(missing)} not found. See tools/requirements-tools.txt.")
        return 1

    synth = SYNTHESIZERS[args.voice]
    loudnorm = not args.no_normalize
    out_dir: Path = args.out
    pending = out_dir / ".pending"

    entries = list(iter_bank_entries())
    digests = [sha_of(e.text, args.voice, normalized=loudnorm) for e in entries]
    existing = {} if args.force else existing_audio(out_dir)

    ui_source = REPO_ROOT / "assets" / "ui_source"
    ui_files = {s: out_dir / f"{UI_FOLDER:02d}" / f"{int(s):03d}.mp3" for s in UI_SOUNDS}

    # Where the audio for each file on the card will come from. Two pools can
    # share a phrase, so there may be fewer sources than tracks.
    sources: dict[Path, Path] = {}
    to_render: dict[Path, str] = {}

    for entry, digest in zip(entries, digests, strict=True):
        staged = pending / f"{digest}.mp3"
        sources[out_dir / entry.filename] = staged
        if digest not in existing and not staged.exists():
            to_render[staged] = entry.text
    phrases_to_render = len(to_render)

    for sound, text in UI_SOUNDS.items():
        dest = ui_files[sound]
        supplied = ui_source / f"{sound.name.lower()}.mp3"
        staged = pending / f"{sha_of(text, args.voice, normalized=loudnorm)}.mp3"
        if supplied.exists():
            sources[dest] = supplied
        elif staged.exists():
            sources[dest] = staged
        elif args.force or not dest.exists():
            sources[dest] = staged
            to_render[staged] = text
        else:
            sources[dest] = dest

    print(f"Phrase bank: {len(entries)} phrases, voice={args.voice}, out={out_dir}")
    print(
        f"  {len(to_render)} to synthesize, {len(set(digests)) - phrases_to_render} phrases reused"
    )

    if args.dry_run:
        for text in to_render.values():
            print(f"  {text!r}")
        return 0

    pending.mkdir(parents=True, exist_ok=True)
    try:
        for n, (staged, text) in enumerate(to_render.items(), start=1):
            print(f"  [{n:3d}/{len(to_render)}] {text!r}")
            render(synth, text, staged, loudnorm=loudnorm)

        # Copy reused audio aside before writing any numbered file: when tracks
        # have shifted, the file about to be overwritten can be the only copy of
        # another phrase.
        for digest, path in existing.items():
            staged = pending / f"{digest}.mp3"
            if digest in digests and not staged.exists():
                duration_ms(path)  # names the numbered file if it is damaged
                replace_file(path, staged)

        durations = {dest: duration_ms(source) for dest, source in sources.items()}
    except Exception as e:  # noqa: BLE001
        print(f"    ! {e}")
        print(f"      The current bank is unchanged. Finished audio is kept in {pending};")
        print("      re-run to continue from there. If the message names a damaged file in the")
        print("      bank, delete that file first.")
        return 1

    for dest, source in sources.items():
        if source != dest:
            dest.parent.mkdir(exist_ok=True)
            replace_file(source, dest)

    tracks = [
        Track(
            phoneme=entry.phoneme,
            variant=entry.variant,
            text=entry.text,
            folder=entry.folder,
            track=entry.track,
            duration_ms=durations[out_dir / entry.filename],
            sha256=digest,
            voice=args.voice,
            audio_sha256=hash_file(out_dir / entry.filename),
        )
        for entry, digest in zip(entries, digests, strict=True)
    ]
    manifest_path = out_dir / "manifest.json"
    BankManifest(
        version=MANIFEST_VERSION,
        voice=args.voice,
        rendered_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        tracks=tracks,
        ui_tracks={s.name.lower(): int(s) for s in ui_files},
        ui_durations_ms={s.name.lower(): durations[f] for s, f in ui_files.items()},
    ).dump(manifest_path)
    shutil.rmtree(pending)

    total_s = sum(t.duration_ms for t in tracks) / 1000
    print(
        f"\n{len(tracks)} tracks, {total_s:.0f}s of audio, "
        f"{len(to_render)} files synthesized\nmanifest: {manifest_path}"
    )
    print("\nNext: copy assets/bank/01 and 02 to a FAT32/MBR card (SETUP.md Phase 4),")
    print("      then verify it:  python tools/verify_bank.py --card <card path>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
