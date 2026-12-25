#!/usr/bin/env python3
"""
Train the closed-set sound classifier (RECOGNIZER=sounds).

    python tools/eval_recognition.py generate corpus/ --piper ... --espeak ...
    python tools/train_sounds.py corpus/

First it scores each voice with a classifier that never heard that voice or a
close relative of it, nor, for words and sentences it should ignore, the same text
in another voice. Those are the numbers to quote. Then it trains on everything and
writes input/sounds.npz for the device, replacing the one in the checkout.

The corpus layout is the one in tools/eval_recognition.py. Recordings of real
children are worth far more than additional synthetic voices: copy them in as
further groups, one folder per child.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-core" / "src"))
sys.path.insert(0, str(REPO_ROOT / "packages" / "speechllm-device" / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from eval_recognition import read_wav  # noqa: E402
from speechllm_core.settings import settings  # noqa: E402
from speechllm_device.input.sounds import WEIGHTS, describe, encode  # noqa: E402
from speechllm_device.input.stt import load_whisper  # noqa: E402

# Fixed before any held-out voice was scored; not a tuned value.
RIDGE = 300.0

TEXT_FOLDS = 5

# What the recognizer reports for each label. extract_phoneme() maps it back.
WORDS = {"NOISE": "", "JARGON": "lala"}


def speaker_of(group: str) -> str:
    return re.sub(r"^(words|sentences)-", "", group)


def family_of(speaker: str) -> str:
    """Voices that share an engine or a model count as one when holding out."""
    if speaker.startswith("espeak-"):
        return "espeak"
    # Piper names end in a quality, then the speaker for multi-speaker models.
    return re.sub(r"(-(?:x_low|low|medium|high))-\d+$", r"\1", speaker)


def text_fold(name: str) -> int:
    """Which fifth of the ignored words and sentences a clip belongs to, or -1.

    The same out-of-vocabulary words are spoken by every voice. Unless the words
    are held out too, the score only shows that it learned this list.
    """
    label, group, stem = Path(name).with_suffix("").parts
    if label != "NOISE" or not group.startswith(("words-", "sentences-")):
        return -1
    text = stem.rsplit("_x", 1)[0]
    return hashlib.sha256(text.encode()).digest()[0] % TEXT_FOLDS


def load(corpus: Path, cache: Path) -> tuple[list[str], np.ndarray]:
    """Return clip names and their vectors, encoding only audio not seen before."""
    paths = sorted(corpus.glob("*/*/*.wav"))
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as data:
            known = dict(zip(data["hashes"], data["vectors"], strict=True))
    # Keyed by content, because a regenerated clip keeps its name.
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    model = None
    for i, (path, digest) in enumerate(zip(paths, hashes, strict=True)):
        if digest in known:
            continue
        model = model or load_whisper()
        audio = read_wav(path).astype(np.float32) / 32768.0
        known[digest] = describe(encode(model, audio), audio)
        if i % 200 == 0:
            print(f"  encoded {i}/{len(paths)}", flush=True)
    if not paths:
        return [], np.zeros((0, 0))
    vectors = np.stack([known[digest] for digest in hashes])
    np.savez(cache, hashes=hashes, vectors=vectors)
    return [path.relative_to(corpus).as_posix() for path in paths], vectors


def held_out_scores(
    x: np.ndarray, y: np.ndarray, classes: int, families: np.ndarray, folds: np.ndarray
) -> np.ndarray:
    """Score every clip with a model that saw neither its voice nor its text."""
    scores = np.zeros((len(x), classes))
    for family in sorted(set(families)):
        for fold in sorted(set(folds[families == family])):
            test = (families == family) & (folds == fold)
            train = families != family
            if fold >= 0:
                train &= folds != fold
            scores[test] = score(fit(x[train], y[train], classes), x[test])
    return scores


def fit(x: np.ndarray, y: np.ndarray, classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge regression onto one-hot labels, rare labels weighted up."""
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = np.c_[(x - mean) / scale, np.ones(len(x))].astype(np.float64)
    weight = 1.0 / np.sqrt(np.bincount(y, minlength=classes)[y])
    zw = z * weight[:, None]
    gram = zw.T @ zw + RIDGE * weight.mean() ** 2 * np.eye(z.shape[1])
    return mean, scale, np.linalg.solve(gram, zw.T @ (np.eye(classes)[y] * weight[:, None]))


def score(model: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    mean, scale, weights = model
    return np.c_[(x - mean) / scale, np.ones(len(x))] @ weights


def margins(scores: np.ndarray) -> np.ndarray:
    top = np.sort(scores, axis=1)
    return top[:, -1] - top[:, -2]


def calibrate(margin: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Logistic fit of P(correct) against the margin, by Newton's method."""
    x = np.c_[margin, np.ones(len(margin))]
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (correct - p))
    return w


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--save", type=Path, metavar="JSON",
                        help="save the held-out answers, for eval_recognition.py compare")
    args = parser.parse_args(argv)

    names, x = load(args.corpus, args.corpus / "encoded.npz")
    labels = np.array([name.split("/")[0] for name in names])
    groups = [name.split("/")[1] for name in names]
    families = np.array([family_of(speaker_of(g)) for g in groups])
    if "NOISE" not in labels:
        parser.error(f"{args.corpus} needs a NOISE/<group>/ folder of sounds to ignore")
    if len(set(families[labels != "NOISE"])) < 3:
        parser.error("need at least 3 speakers, to score each on a model trained without it")

    classes = sorted(set(labels))
    y = np.array([classes.index(label) for label in labels])
    noise = classes.index("NOISE")
    folds = np.array([text_fold(name) for name in names])
    held_out = held_out_scores(x, y, len(classes), families, folds)
    margin, best = margins(held_out), held_out.argmax(axis=1)

    # Each family's confidence is calibrated on the others, so the threshold's
    # effect is measured on voices that played no part in setting it either.
    confidence = np.zeros(len(x))
    for family in sorted(set(families)):
        test = families == family
        slope, offset = calibrate(margin[~test], best[~test] == y[~test])
        confidence[test] = 1 / (1 + np.exp(-(slope * margin[test] + offset)))
    heard = np.where(confidence >= settings.sounds_min_confidence, best, noise)

    if args.save:
        rows = [
            {"clip": n, "label": label, "group": g, "heard": classes[h], "text": "",
             "confidence": round(float(c), 3), "ms": 0.0}
            for n, label, g, h, c in zip(names, labels, groups, heard, confidence, strict=True)
        ]
        args.save.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def line(name: str, keep: np.ndarray) -> None:
        right = np.mean(heard[keep] == y[keep])
        silent = np.mean((heard[keep] == noise) & (y[keep] != noise))
        print(f"  {name:<32}{keep.sum():5d}  {right:5.0%} right  "
              f"{1 - right - silent:4.0%} wrong  {silent:4.0%} no answer")

    print("Each voice scored without having been trained on:")
    for family in sorted(set(families[y != noise])):
        line(family, (families == family) & (y != noise))
    line("all sounds", y != noise)
    for label in classes:
        line(f"  {label}", y == y[labels == label][0])

    mean, scale, weights = fit(x, y, len(classes))
    np.savez_compressed(
        args.out,
        words=[WORDS.get(c, c.lower()) for c in classes],
        mean=mean.astype(np.float16),
        scale=scale.astype(np.float16),
        weights=weights.astype(np.float16),
        calibration=calibrate(margin, best == y),
    )
    print(f"{args.out}: {args.out.stat().st_size / 1024:.0f} KB, "
          f"{len(classes)} labels, {len(set(families))} voices or noise kinds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
