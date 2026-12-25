"""
Tests for tools/render_bank.py and the card check in tools/verify_bank.py.

A fake synthesizer writes the phrase itself as the "audio", so a test can read a
numbered file back and see which phrase the child would hear. No network, no
ffmpeg.
"""

import json
import sys
from pathlib import Path

import pytest
from speechllm_core.routing.templates import TEMPLATES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import render_bank  # noqa: E402
import verify_bank  # noqa: E402


def fake_duration_ms(path: Path) -> int:
    text = path.read_text()
    if not text:
        raise RuntimeError(f"{path} is not playable audio")
    return len(text) * 100


class FakeSynth:
    def __init__(self):
        self.calls: list[str] = []
        self.fail_after: int | None = None

    def __call__(self, text: str, dest: Path) -> None:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            dest.write_text("")  # a dropped connection leaves a partial file behind
            raise RuntimeError("rate limited")
        self.calls.append(text)
        dest.write_text(text)


@pytest.fixture
def templates(monkeypatch):
    """The real template table, restored after the test edits it."""
    for phoneme, phrases in TEMPLATES.items():
        monkeypatch.setitem(TEMPLATES, phoneme, list(phrases))
    return TEMPLATES


@pytest.fixture
def synth(monkeypatch):
    fake = FakeSynth()
    monkeypatch.setitem(render_bank.SYNTHESIZERS, "gtts", fake)
    monkeypatch.setattr(render_bank, "SYNTH_BACKOFF_S", 0)
    monkeypatch.setattr(render_bank, "normalize", lambda path: None)
    monkeypatch.setattr(render_bank, "duration_ms", fake_duration_ms)
    monkeypatch.setattr(verify_bank, "duration_ms", fake_duration_ms)
    monkeypatch.setattr(render_bank.shutil, "which", lambda tool: f"/usr/bin/{tool}")
    return fake


@pytest.fixture
def bank(tmp_path, synth, templates):
    """A finished bank, with the synthesizer's call log cleared."""
    out = tmp_path / "bank"
    assert render(out) == 0
    synth.calls.clear()
    return out


def render(out: Path, *args: str) -> int:
    return render_bank.main(["--out", str(out), *args])


def forget_hashes(out: Path) -> None:
    """Make the manifest look like the ones written before audio hashes."""
    path = out / "manifest.json"
    manifest = json.loads(path.read_text())
    for track in manifest["tracks"]:
        del track["audio_sha256"]
    path.write_text(json.dumps(manifest))


def assert_files_match_manifest(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    wrong = {}
    for t in manifest["tracks"]:
        heard = (out / f"01/{t['track']:03d}.mp3").read_text()
        if heard != t["text"]:
            wrong[t["track"]] = (t["text"], heard)
        assert t["duration_ms"] == len(heard) * 100
    assert not wrong, f"{len(wrong)} tracks play another phrase: {wrong}"
    assert len(manifest["tracks"]) == sum(len(p) for p in TEMPLATES.values())


class TestRender:
    def test_new_bank_matches_the_templates(self, bank):
        assert_files_match_manifest(bank)
        manifest = json.loads((bank / "manifest.json").read_text())
        assert manifest["ui_durations_ms"] == {
            sound.name.lower(): len(text) * 100 for sound, text in render_bank.UI_SOUNDS.items()
        }

    def test_unchanged_bank_synthesizes_nothing(self, bank, synth):
        assert render(bank) == 0
        assert synth.calls == []
        assert_files_match_manifest(bank)

    def test_edited_phrase_is_the_only_one_synthesized(self, bank, synth, templates):
        templates["MA"][2] = "Mandi! Yuk mandi!"
        assert render(bank) == 0
        assert synth.calls == ["Mandi! Yuk mandi!"]
        assert_files_match_manifest(bank)

    def test_added_phrase_keeps_audio_with_its_phrase(self, bank, synth, templates):
        """An insert renumbers every later track, and the audio must move too."""
        templates["A"].insert(0, "Aku! Ini aku!")
        assert render(bank) == 0
        assert synth.calls == ["Aku! Ini aku!"]
        assert_files_match_manifest(bank)

    def test_removed_phrase_keeps_audio_with_its_phrase(self, bank, synth, templates):
        del templates["BA"][0]
        assert render(bank) == 0
        assert synth.calls == []
        assert_files_match_manifest(bank)

    def test_a_dropped_request_is_retried(self, tmp_path, synth, templates, monkeypatch):
        flaky = {"left": 2}

        def sometimes(text, dest):
            if flaky["left"]:
                flaky["left"] -= 1
                raise ConnectionError("reset")
            synth(text, dest)

        monkeypatch.setitem(render_bank.SYNTHESIZERS, "gtts", sometimes)
        assert render(tmp_path / "bank") == 0
        assert_files_match_manifest(tmp_path / "bank")

    @pytest.mark.parametrize("content", ["", "Another phrase!"])
    def test_a_file_that_is_not_what_was_rendered_is_replaced(self, bank, synth, content):
        (bank / "01/001.mp3").write_text(content)
        assert render(bank) == 0
        assert synth.calls == [TEMPLATES["A"][0]]
        assert_files_match_manifest(bank)

    @pytest.mark.parametrize("hashes", [True, False])
    def test_a_newer_manifest_over_older_files_reuses_none_of_the_wrong_ones(
        self, bank, synth, templates, hashes
    ):
        """Git carries the manifest but not the MP3s."""
        older = {p: p.read_bytes() for p in bank.rglob("*.mp3")}
        templates["A"].insert(0, "Aku! Ini aku!")
        assert render(bank) == 0
        if not hashes:
            forget_hashes(bank)
        for path, content in older.items():
            path.write_bytes(content)
        assert render(bank) == 0
        assert_files_match_manifest(bank)

    def test_a_manifest_without_hashes_still_allows_reuse(self, bank, synth):
        forget_hashes(bank)
        assert render(bank) == 0
        assert synth.calls == []
        assert_files_match_manifest(bank)

    def test_failed_run_resumes_without_repeating_work(self, tmp_path, synth, templates):
        out = tmp_path / "bank"
        synth.fail_after = 40
        assert render(out) == 1
        done = list(synth.calls)
        synth.calls.clear()
        synth.fail_after = None
        assert render(out) == 0
        assert not set(done) & set(synth.calls)
        assert_files_match_manifest(out)
        assert not (out / ".pending").exists()

    def test_failed_run_leaves_the_previous_bank_alone(self, bank, synth, templates):
        before = {p: p.read_bytes() for p in bank.rglob("*") if p.is_file()}
        templates["A"].insert(0, "Aku! Ini aku!")
        templates["TA"][0] = "Tas! Ini tas!"
        synth.fail_after = 1
        assert render(bank) == 1
        assert {p: p.read_bytes() for p in before} == before

    def test_failed_ui_sound_fails_the_run(self, tmp_path, synth, templates):
        out = tmp_path / "bank"
        synth.fail_after = len({text for pool in TEMPLATES.values() for text in pool})
        assert render(out) == 1
        assert not (out / "manifest.json").exists()

    def test_audio_without_normalization_is_not_mistaken_for_normalized(self, bank, synth):
        assert render(bank, "--no-normalize") == 0
        assert synth.calls
        synth.calls.clear()
        assert render(bank) == 0
        assert synth.calls

    def test_force_renders_everything_again(self, bank, synth):
        assert render(bank, "--force") == 0
        assert set(render_bank.UI_SOUNDS.values()) < set(synth.calls)
        assert_files_match_manifest(bank)

    def test_dry_run_writes_nothing(self, tmp_path, synth, templates):
        assert render(tmp_path / "bank", "--dry-run") == 0
        assert synth.calls == []
        assert not (tmp_path / "bank").exists()

    def test_committed_manifest_hashes_are_still_recognized(self):
        """Changing sha_of() silently would re-render, and re-voice, every phrase."""
        manifest = json.loads((render_bank.REPO_ROOT / "assets/bank/manifest.json").read_text())
        for t in manifest["tracks"]:
            assert render_bank.sha_of(t["text"], t["voice"]) == t["sha256"]


class TestVerifyCard:
    @pytest.fixture
    def card(self, bank, tmp_path):
        card = tmp_path / "card"
        for path in bank.glob("0?/*.mp3"):
            dest = card / path.relative_to(bank)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
        return card

    def verify(self, bank, card) -> list[str]:
        return verify_bank.check_card(card, bank / "manifest.json")

    def test_faithful_copy_passes(self, bank, card):
        assert self.verify(bank, card) == []
        args = ["--manifest", str(bank / "manifest.json"), "--card", str(card)]
        assert verify_bank.main(args) == 0

    def test_missing_files_are_reported(self, bank, card):
        (card / "01/047.mp3").unlink()
        (card / "02/003.mp3").unlink()
        problems = self.verify(bank, card)
        assert len(problems) == 2
        assert "01/047.mp3" in problems[0]
        assert "02/003.mp3" in problems[1]

    def test_card_left_over_from_an_older_bank_is_reported(self, bank, card, templates):
        templates["A"][0] = "Abu! Warna abu!"
        assert render(bank) == 0
        problems = self.verify(bank, card)
        assert len(problems) == 1
        assert "wrong audio" in problems[0] and "01/001.mp3" in problems[0]

    def test_wrong_length_is_caught_without_the_rendered_files(self, bank, card):
        forget_hashes(bank)
        for path in bank.glob("0?/*.mp3"):
            path.unlink()
        assert self.verify(bank, card) == []
        (card / "01/001.mp3").write_text("another phrase of another length altogether")
        (card / "02/001.mp3").write_text("")
        problems = self.verify(bank, card)
        assert ["ms long" in problems[0], "not playable" in problems[1]] == [True, True]

    def test_other_audio_of_the_same_length_is_caught_by_its_hash(self, bank, card):
        for path in bank.glob("0?/*.mp3"):
            path.unlink()
        track = card / "01/001.mp3"
        track.write_text(track.read_text()[::-1])
        problems = self.verify(bank, card)
        assert len(problems) == 1 and "not the audio in the manifest" in problems[0]

    def test_rendered_files_older_than_the_manifest_do_not_vouch_for_the_card(self, bank, card):
        """After pulling a new manifest, old audio on both sides still matches itself."""
        forget_hashes(bank)
        path = bank / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["tracks"][0]["duration_ms"] += 1000
        path.write_text(json.dumps(manifest))
        problems = self.verify(bank, card)
        assert len(problems) == 1 and "01/001.mp3" in problems[0]

    def test_appledouble_files_are_reported(self, bank, card):
        (card / "01/._001.mp3").write_text("x")
        assert any("stray host-OS" in p for p in self.verify(bank, card))


class TestVerifyInvariants:
    def test_label_without_phrases_is_reported(self, monkeypatch):
        monkeypatch.setitem(verify_bank.PHONEME_MAP, "kucing", ("KUCING", "early_word"))
        problems = verify_bank.check_phoneme_coverage()
        assert len(problems) == 2 and all(p.startswith("KUCING") for p in problems)

    def test_overlong_phrase_is_reported(self, templates):
        templates["A"][0] = "satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas"
        assert ["11 words" in p for p in verify_bank.check_phrase_lengths()] == [True]

    def test_track_without_a_duration_is_reported(self, bank):
        path = bank / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["tracks"][4]["duration_ms"] = 0
        path.write_text(json.dumps(manifest))
        problems = verify_bank.check_manifest(path)
        assert len(problems) == 1 and "01/005.mp3" in problems[0]
