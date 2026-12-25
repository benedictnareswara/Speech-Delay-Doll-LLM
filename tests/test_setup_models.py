"""Model staging: a damaged download must never end up under the real name."""

import io

import pytest

import setup_models

GOOD = b"pretend this is an ONNX file"


@pytest.fixture
def served(monkeypatch):
    """The bytes GitHub returns. Assign to served['data']; served['requests'] counts them."""
    state = {"data": GOOD, "requests": 0}

    def urlopen(url, timeout):
        state["requests"] += 1
        return io.BytesIO(state["data"])

    monkeypatch.setattr(setup_models, "SILERO_SHA256", setup_models._sha256(GOOD))
    monkeypatch.setattr(setup_models.urllib.request, "urlopen", urlopen)
    return state


def test_downloads_once(served, tmp_path):
    dest = tmp_path / "models" / "silero_vad.onnx"
    setup_models.fetch_silero(dest)
    setup_models.fetch_silero(dest)
    assert dest.read_bytes() == GOOD
    assert served["requests"] == 1


def test_replaces_a_truncated_file(served, tmp_path):
    dest = tmp_path / "silero_vad.onnx"
    dest.write_bytes(GOOD[:10])
    setup_models.fetch_silero(dest)
    assert dest.read_bytes() == GOOD


def test_a_bad_download_is_not_saved(served, tmp_path):
    served["data"] = b"<html>404</html>"
    with pytest.raises(RuntimeError, match="checksum"):
        setup_models.fetch_silero(tmp_path / "silero_vad.onnx")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("whisper_works", [True, False])
def test_success_is_only_claimed_when_both_models_are_ready(
    monkeypatch, capsys, whisper_works
):
    def fetch_whisper():
        if not whisper_works:
            raise OSError("no route to host")

    monkeypatch.setattr(setup_models, "fetch_silero", lambda dest: None)
    monkeypatch.setattr(setup_models, "fetch_whisper", fetch_whisper)
    assert setup_models.main() == (0 if whisper_works else 1)
    assert ("Both models are ready" in capsys.readouterr().out) is whisper_works
