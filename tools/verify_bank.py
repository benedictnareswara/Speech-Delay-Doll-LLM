#!/usr/bin/env python3
"""
Verify the phrase bank is complete and internally consistent.

    python tools/verify_bank.py                    # check code invariants
    python tools/verify_bank.py --card /Volumes/BANK  # also check a mounted SD card

Checks, in order of how badly each one bites:

1.  Every phoneme the extractor can emit has an intent AND templates.
    This is the failure that produced the orphaned KUCING label: a phoneme with
    no templates silently degrades to the NOISE pool, so the child gets a
    generic prompt instead of the response their sound earned.
2.  Every phrase fits the ≤10-word therapy constraint.
3.  The manifest matches templates.py exactly (text and track numbers), and
    every track has a length: the device times the microphone gate from it.
4.  With --card: every referenced file exists on the card and holds the audio
    the manifest describes, and no stray files (notably macOS `._` AppleDouble
    entries) are present. The device cannot read its own card back, so this is
    the only point at which a stale card can be caught.

Exit code is non-zero if anything fails, so this works in CI. tests/test_bank.py
runs checks 1-3 as part of the normal pytest run.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-core" / "src"))

from render_bank import DURATION_TOLERANCE_MS, duration_ms, hash_file  # noqa: E402
from speechllm_core.bank.manifest import BankManifest  # noqa: E402
from speechllm_core.bank.numbering import UI_FOLDER, iter_bank_entries  # noqa: E402
from speechllm_core.detection.phonemes import PHONEME_MAP  # noqa: E402
from speechllm_core.routing.intents import INTENT_REGISTRY  # noqa: E402
from speechllm_core.routing.templates import TEMPLATES  # noqa: E402

MAX_WORDS = 10



def check_phoneme_coverage() -> list[str]:
    """Every emittable phoneme needs both an intent and templates."""
    problems = []
    emittable = {phoneme for phoneme, _ in PHONEME_MAP.values()} | {"NOISE"}

    for phoneme in sorted(emittable):
        if phoneme not in INTENT_REGISTRY:
            problems.append(
                f"{phoneme}: extractor can emit it, but INTENT_REGISTRY has no entry "
                f"→ silently falls back to the NOISE intent"
            )
        if phoneme not in TEMPLATES:
            problems.append(
                f"{phoneme}: extractor can emit it, but TEMPLATES has no phrases "
                f"→ silently plays a NOISE-pool response"
            )

    for phoneme in sorted(set(INTENT_REGISTRY) - emittable):
        problems.append(
            f"{phoneme}: has an intent but the extractor can never emit it (dead entry)"
        )

    for phoneme in sorted(set(TEMPLATES) - emittable):
        problems.append(
            f"{phoneme}: has templates but the extractor can never emit it (dead entry)"
        )

    return problems


def check_phrase_lengths() -> list[str]:
    problems = []
    for phoneme, phrases in sorted(TEMPLATES.items()):
        for i, text in enumerate(phrases):
            words = len(text.split())
            if words > MAX_WORDS:
                problems.append(f"{phoneme}[{i}]: {words} words (max {MAX_WORDS}) — {text!r}")
            if not text.strip():
                problems.append(f"{phoneme}[{i}]: empty phrase")
    return problems


def check_manifest(manifest_path: Path) -> list[str]:
    if not manifest_path.exists():
        return [f"no manifest at {manifest_path} — run tools/render_bank.py"]
    try:
        manifest = BankManifest.load(manifest_path)
    except Exception as e:  # noqa: BLE001
        return [f"could not read manifest: {e}"]
    return manifest.validate_against_templates() + [
        f"{t.filename}: no duration recorded ({t.text!r})"
        for t in manifest.tracks
        if t.duration_ms <= 0
    ]


def check_audio(
    path: Path, rendered: Path, expected_ms: int | None, expected_hash: str
) -> str | None:
    """Compare one card file to what the manifest says was rendered.

    Manifests without audio hashes have only the length on record, so there the
    file is also compared to the rendered bank on this machine.

    The MP3s are not in git: a second machine may have none, or have some that
    are older than the manifest it just pulled.
    """
    if expected_hash:
        return None if hash_file(path) == expected_hash else "not the audio in the manifest"
    if rendered.exists() and not filecmp.cmp(path, rendered, shallow=False):
        return f"not the same audio as {rendered}"
    if expected_ms is None or shutil.which("ffprobe") is None:
        return None
    try:
        actual_ms = duration_ms(path)
    except RuntimeError:
        return "not playable"
    if abs(actual_ms - expected_ms) > DURATION_TOLERANCE_MS:
        return f"{actual_ms} ms long, but the manifest says {expected_ms} ms"
    return None


def check_card(card: Path, manifest_path: Path) -> list[str]:
    problems: list[str] = []
    if not card.exists():
        return [f"card path {card} does not exist"]

    expected: dict[str, tuple[str, int | None, str]] = {
        e.filename: (e.text, None, "") for e in iter_bank_entries()
    }
    if manifest_path.exists():
        manifest = BankManifest.load(manifest_path)
        expected.update(
            {t.filename: (t.text, t.duration_ms, t.audio_sha256) for t in manifest.tracks}
        )
        for name, track in manifest.ui_tracks.items():
            expected[f"{UI_FOLDER:02d}/{track:03d}.mp3"] = (
                f"ui sound {name}",
                manifest.ui_durations_ms.get(name),
                "",
            )

    for filename, (what, expected_ms, expected_hash) in expected.items():
        if not (card / filename).exists():
            problems.append(f"missing on card: {filename} ({what!r})")
        elif wrong := check_audio(
            card / filename, manifest_path.parent / filename, expected_ms, expected_hash
        ):
            problems.append(f"wrong audio on card: {filename} ({what!r}) is {wrong}")

    # Host-OS leftovers. macOS AppleDouble files are the dangerous ones: they
    # end in .mp3, so the DFPlayer counts them as tracks. The rest only make the
    # card confusing to inspect.
    junk = [p for p in card.rglob("._*")]
    junk += [p for p in card.rglob(".DS_Store")]
    junk += [p for p in card.glob(".Spotlight-V100")]
    junk += [p for p in card.glob(".Trashes")]
    junk += [p for p in card.rglob("Thumbs.db")]
    junk += [p for p in card.rglob("desktop.ini")]
    junk += [p for p in card.glob("System Volume Information")]
    junk += [p for p in card.glob("$RECYCLE.BIN")]
    if junk:
        names = ", ".join(sorted({p.name for p in junk})[:5])
        problems.append(
            f"{len(junk)} stray host-OS file(s) on the card ({names}). Fix:\n"
            f"      macOS:   dot_clean {card} && find {card} -name '._*' -delete && "
            f"find {card} -name '.DS_Store' -delete\n"
            f"      Windows: attrib -h -s {card}* /S /D, then delete them in Explorer"
        )

    for path in sorted(card.rglob("*.mp3")):
        rel = path.relative_to(card)
        if not (len(rel.parts) == 2 and rel.parts[0].isdigit() and rel.stem.isdigit()):
            problems.append(f"unexpected file layout: {rel} (expected NN/NNN.mp3)")

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the SpeechLLM phrase bank")
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "assets" / "bank" / "manifest.json"
    )
    parser.add_argument("--card", type=Path, default=None, help="mounted SD card to check")
    parser.add_argument("--skip-manifest", action="store_true", help="check code invariants only")
    args = parser.parse_args(argv)

    sections: list[tuple[str, list[str]]] = [
        ("phoneme coverage", check_phoneme_coverage()),
        ("phrase lengths", check_phrase_lengths()),
    ]
    if not args.skip_manifest:
        sections.append(("manifest ↔ templates", check_manifest(args.manifest)))
    if args.card is not None:
        if shutil.which("ffprobe") is None:
            print("! ffprobe not found: the length of each file on the card is not checked")
        sections.append((f"SD card {args.card}", check_card(args.card, args.manifest)))

    failed = False
    for name, problems in sections:
        if problems:
            failed = True
            print(f"✗ {name}: {len(problems)} problem(s)")
            for p in problems:
                print(f"    {p}")
        else:
            print(f"✓ {name}")

    if not failed:
        total = sum(len(v) for v in TEMPLATES.values())
        print(f"\n✅ Bank is consistent: {len(TEMPLATES)} phonemes, {total} phrases")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
