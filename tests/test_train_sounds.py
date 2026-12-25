"""The published accuracy is only worth something if held-out clips really are held out."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import train_sounds  # noqa: E402


def test_related_voices_are_held_out_together():
    family = train_sounds.family_of
    assert family("espeak-id") == family("espeak-id+f2")
    assert family("en_US-libritts_r-medium-3") == family("en_US-libritts_r-medium-90")
    assert family("es_ES-davefx-medium") != family("es_ES-sharvard-medium-0")
    assert family("child-01") != family("child-02")


def test_no_clip_is_scored_by_a_model_that_saw_its_voice_or_text(monkeypatch):
    names = [f"MA/v{v}/ma_x1.0_clean.wav" for v in range(3)]
    names += [f"NOISE/words-v{v}/{w}_x1.0_clean.wav" for v in range(3) for w in ("bola", "ibu")]
    names += ["NOISE/sound-hum/00.wav"]
    families = np.array(
        [train_sounds.family_of(train_sounds.speaker_of(n.split("/")[1])) for n in names]
    )
    folds = np.array([train_sounds.text_fold(n) for n in names])
    assert folds[0] == folds[-1] == -1
    assert folds[3] == folds[5] >= 0

    tested = []
    monkeypatch.setattr(train_sounds, "fit", lambda x, y, classes: set(x[:, 0].astype(int)))

    def score(trained_on, x):
        for i in x[:, 0].astype(int):
            tested.append(i)
            for j in trained_on:
                assert families[i] != families[j]
                assert folds[i] < 0 or folds[i] != folds[j]
        return np.zeros((len(x), 2))

    monkeypatch.setattr(train_sounds, "score", score)
    ids = np.arange(len(names), dtype=float)[:, None]
    train_sounds.held_out_scores(ids, np.zeros(len(names), int), 2, families, folds)
    assert sorted(tested) == list(range(len(names)))
