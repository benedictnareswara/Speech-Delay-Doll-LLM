"""The interaction log holds a child's transcripts: check who can read it and how big it gets."""

import json

import pytest
from speechllm_device.pipeline.interaction_log import InteractionLog


@pytest.fixture
def path(tmp_path):
    return tmp_path / "speechllm" / "interactions.jsonl"


def mode(path) -> int:
    return path.stat().st_mode & 0o777


def test_only_the_owner_can_read_it(path):
    InteractionLog(path, max_bytes=1000).append({"transcript": "mama"})
    assert mode(path) == 0o600
    assert mode(path.parent) == 0o700


def test_a_world_readable_log_from_an_older_version_is_closed(path):
    path.parent.mkdir()
    path.write_text('{"transcript": "susu"}\n')
    path.chmod(0o644)
    InteractionLog(path, max_bytes=1000).append({"transcript": "mama"})
    assert mode(path) == 0o600
    assert len(path.read_text().splitlines()) == 2


def test_size_is_bounded_and_the_newest_records_survive(path):
    log = InteractionLog(path, max_bytes=200)
    for i in range(100):
        log.append({"n": i})

    old = path.with_name(path.name + ".1")
    assert sorted(path.parent.iterdir()) == [path, old]
    assert path.stat().st_size <= 200 and old.stat().st_size <= 200
    assert mode(old) == 0o600
    kept = [json.loads(line)["n"] for f in (old, path) for line in f.read_text().splitlines()]
    assert kept == list(range(kept[0], 100))


def test_a_record_cut_short_by_a_power_loss_does_not_spoil_the_next(path):
    log = InteractionLog(path, max_bytes=1000)
    log.append({"n": 1})
    with path.open("a") as fh:
        fh.write('{"n": 2, "tran')
    log.append({"n": 3})
    lines = path.read_text().splitlines()
    assert [json.loads(line) for line in (lines[0], lines[2])] == [{"n": 1}, {"n": 3}]
