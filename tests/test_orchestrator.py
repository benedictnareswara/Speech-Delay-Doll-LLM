"""
End-to-end pipeline tests with fake hardware.

Drives the real Orchestrator, Segmenter and SemanticRouter with scripted audio,
a fake VAD and a fake recognizer — no microphone, no ONNX, no DFPlayer. This is
what makes the device logic testable on a laptop.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import speechllm_device.pipeline.orchestrator as orchestrator_module
from speechllm_core.bank.numbering import UiSound
from speechllm_core.routing.router import SemanticRouter, TherapyResponse
from speechllm_device.input.stt import RecognitionResult
from speechllm_device.output.base import UnspeakableResponse
from speechllm_device.pipeline.interaction_log import InteractionLog
from speechllm_device.pipeline.orchestrator import MAX_CONSECUTIVE_STT_FAILURES, Orchestrator
from speechllm_device.pipeline.segmenter import Segmenter

FRAME = 512


class FakeCapture:
    """Replays a scripted (frame, is_speech) sequence."""

    def __init__(self, utterances: int = 1, speech_frames: int = 13, gap_frames: int = 20):
        self.script: list[tuple[np.ndarray, bool]] = []
        for _ in range(utterances):
            self.script += [(np.zeros(FRAME, np.int16), False)] * 5
            self.script += [(np.full(FRAME, 5000, np.int16), True)] * speech_frames
            self.script += [(np.zeros(FRAME, np.int16), False)] * gap_frames
        self.drains = 0
        self.on_drain = lambda: None

    def frames(self, timeout: float = 1.0):
        yield from (f for f, _ in self.script)

    def drain(self) -> int:
        self.drains += 1
        self.on_drain()
        return 0


class FakeVAD:
    def __init__(self, script):
        self._decisions = [s for _, s in script]
        self._i = 0
        self.resets = 0

    def detect(self, frame):
        decision = self._decisions[self._i]
        self._i += 1
        return decision, 0.92 if decision else 0.03

    def reset(self):
        self.resets += 1


class FakeSTT:
    def __init__(self, words: list[str], *, failures: int = 0):
        self._words = words
        self._i = 0
        self._failures = failures
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        assert audio.dtype == np.int16, f"recognizer got {audio.dtype}, expected int16"
        assert audio.ndim == 1
        if self.calls <= self._failures:
            raise RuntimeError("simulated transcription failure")
        word = self._words[self._i % len(self._words)]
        self._i += 1
        return RecognitionResult(text=word, confidence=0.88)


class RecordingSink:
    """Records what was played, and whether anything can still be sounding."""

    def __init__(self, *, unspeakable: bool = False):
        self.spoken: list[TherapyResponse] = []
        self.ui: list[UiSound] = []
        self.sounding = False
        self.sounding_at_drain: list[bool] = []
        self._unspeakable = unspeakable

    def speak(self, response: TherapyResponse) -> float:
        if self._unspeakable:
            raise UnspeakableResponse("no track for this response")
        self.spoken.append(response)
        self.sounding = False
        return 0.0

    def play_ui(self, sound: UiSound, *, wait: bool = False) -> None:
        self.ui.append(sound)
        self.sounding = not wait

    def close(self) -> None:
        pass


def build(
    words, *, utterances=1, sink=None, stt=None, thinking_gap_ms=0, log=None, **noise_options
):
    capture = FakeCapture(utterances=utterances)
    sink = sink or RecordingSink()
    capture.on_drain = lambda: sink.sounding_at_drain.append(sink.sounding)
    orchestrator = Orchestrator(
        capture,
        FakeVAD(capture.script),
        stt or FakeSTT(words),
        SemanticRouter(),
        sink,
        Segmenter(min_speech_ms=150, max_speech_ms=3000, silence_ms=500),
        log=log,
        cooldown_ms=0,   # skip the real cooldown sleep; gating is asserted via drain()
        thinking_gap_ms=thinking_gap_ms,
        **noise_options,
    )
    return orchestrator, capture, sink


class TestHappyPath:
    def test_single_utterance_produces_one_response(self):
        orchestrator, _, sink = build(["ma"])
        orchestrator.run()
        assert orchestrator.stats.utterances == 1
        assert orchestrator.stats.responses == 1
        assert len(sink.spoken) == 1

    def test_response_matches_the_detected_phoneme(self):
        orchestrator, _, sink = build(["ma"])
        orchestrator.run()
        assert sink.spoken[0].phoneme == "MA"
        assert sink.spoken[0].technique == "modeling"

    def test_multiple_utterances_each_get_a_response(self):
        orchestrator, _, sink = build(["ma", "susu", "a"], utterances=3)
        orchestrator.run()
        assert orchestrator.stats.responses == 3
        assert [r.phoneme for r in sink.spoken] == ["MA", "SUSU", "A"]

    def test_every_response_is_playable_from_the_bank(self):
        orchestrator, _, sink = build(["ma", "susu", "a"], utterances=3)
        orchestrator.run()
        for response in sink.spoken:
            assert response.bank_phoneme is not None
            assert response.bank_variant is not None

    def test_ready_chime_plays_before_listening(self):
        orchestrator, _, sink = build(["ma"])
        orchestrator.run()
        assert sink.ui[0] is UiSound.READY

    def test_thinking_chime_plays_for_each_utterance(self):
        orchestrator, _, sink = build(["ma", "susu"], utterances=2)
        orchestrator.run()
        assert sink.ui.count(UiSound.THINKING) == 2


class TestThinkingChime:
    """The chime acknowledges the child during STT latency, but firing it on
    every utterance lands it under a second behind the previous reply and reads
    as interruption. It is gated on how long the device has been quiet."""

    def test_chime_plays_on_the_first_utterance_of_a_session(self):
        # Nothing has been said yet, so however large the gap, the first
        # utterance must still be acknowledged.
        _, _, sink = _run(["ma"], utterances=1, thinking_gap_ms=999_999)
        assert UiSound.THINKING in sink.ui

    def test_chime_suppressed_during_rapid_back_and_forth(self):
        # Three utterances back to back with a large required gap: only the
        # first is a "fresh start", the rest are mid-exchange.
        _, _, sink = _run(["ma", "ba", "pa"], utterances=3, thinking_gap_ms=999_999)
        assert sink.ui.count(UiSound.THINKING) == 1

    def test_gap_of_zero_restores_chime_on_every_utterance(self):
        _, _, sink = _run(["ma", "ba", "pa"], utterances=3, thinking_gap_ms=0)
        assert sink.ui.count(UiSound.THINKING) == 3


def _run(words, *, utterances, thinking_gap_ms):
    orchestrator, capture, sink = build(
        words, utterances=utterances, thinking_gap_ms=thinking_gap_ms
    )
    orchestrator.run()
    return orchestrator, capture, sink


class TestMicGating:
    """The device must never hear itself."""

    def test_capture_is_drained_after_the_greeting_and_every_reply(self):
        orchestrator, capture, _ = build(["ma", "susu", "a"], utterances=3)
        vad = orchestrator._vad
        orchestrator.run()
        # Silero carries LSTM state, so it is reset at the same points.
        assert capture.drains == 4
        assert vad.resets == 4

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param({}, id="reply"),
            pytest.param({"sink": RecordingSink(unspeakable=True)}, id="error sound"),
            pytest.param({"stt": FakeSTT(["ma"], failures=2)}, id="transcription fails twice"),
            pytest.param({"stt": FakeSTT(["zzzz"]), "noise_limit": 1}, id="noise is ignored"),
        ],
    )
    def test_nothing_is_sounding_when_the_microphone_reopens(self, options):
        orchestrator, _, sink = build(["ma"], utterances=3, **options)
        orchestrator.run()
        assert sink.sounding_at_drain == [False] * 4


class TestFailureHandling:
    def test_one_stt_failure_does_not_stop_the_session(self):
        orchestrator, _, sink = build(["ma"], utterances=2, stt=FakeSTT(["ma"], failures=1))
        orchestrator.run()
        assert orchestrator.stats.stt_failures == 1
        assert orchestrator.stats.responses == 1
        assert UiSound.ERROR in sink.ui

    def test_repeated_stt_failures_end_the_session(self):
        orchestrator, _, sink = build(["ma"], utterances=9, stt=FakeSTT(["ma"], failures=9))
        with pytest.raises(RuntimeError, match="simulated"):
            orchestrator.run()
        assert orchestrator.stats.stt_failures == MAX_CONSECUTIVE_STT_FAILURES
        assert sink.ui.count(UiSound.ERROR) == 1, "asked the child to try again for nothing"

    def test_unspeakable_response_is_counted_not_raised(self):
        orchestrator, _, sink = build(["ma"], sink=RecordingSink(unspeakable=True))
        orchestrator.run()
        assert orchestrator.stats.unspeakable == 1
        assert UiSound.ERROR in sink.ui

    def test_unrecognized_speech_falls_back_gracefully(self):
        orchestrator, _, sink = build(["zzzz"])
        orchestrator.run()
        assert orchestrator.stats.noise_rejects == 1
        assert sink.spoken[0].source == "fallback"
        assert sink.spoken[0].bank_phoneme == "NOISE"


class TestPersistentNoise:
    """A television reaches the same prompts as a child's unclear sound."""

    def test_goes_quiet_after_the_limit(self):
        orchestrator, _, sink = build(["zzzz"], utterances=6, noise_limit=3, noise_quiet_s=60)
        orchestrator.run()
        assert len(sink.spoken) == 3
        assert sink.ui.count(UiSound.THINKING) == 3, "chimed at noise it then ignored"
        assert orchestrator.stats.noise_rejects == 6
        assert orchestrator.stats.noise_ignored == 3

    def test_a_recognised_sound_is_answered_and_starts_the_count_again(self):
        words = ["zzzz", "zzzz", "zzzz", "ma", "zzzz", "zzzz", "zzzz"]
        orchestrator, _, sink = build(words, utterances=7, noise_limit=2, noise_quiet_s=60)
        orchestrator.run()
        assert [r.phoneme for r in sink.spoken] == ["NOISE", "NOISE", "MA", "NOISE", "NOISE"]

    def test_answers_again_after_a_quiet_spell(self, monkeypatch):
        clock = SimpleNamespace(now=1000.0)
        monkeypatch.setattr(
            orchestrator_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
        )

        class STT(FakeSTT):
            def transcribe(self, audio):
                result = super().transcribe(audio)
                if self.calls == 3:
                    clock.now += 60
                return result

        orchestrator, _, sink = build(
            [], utterances=5, stt=STT(["zzzz"]), noise_limit=1, noise_quiet_s=30
        )
        orchestrator.run()
        # Answered, ignored twice, then answered once more after the gap.
        assert len(sink.spoken) == 2
        assert orchestrator.stats.noise_ignored == 3

    def test_zero_always_answers(self):
        orchestrator, _, sink = build(["zzzz"], utterances=8, noise_limit=0)
        orchestrator.run()
        assert len(sink.spoken) == 8


class TestInteractionLog:
    def test_writes_one_jsonl_record_per_answered_sound(self, tmp_path):
        path = tmp_path / "interactions.jsonl"
        orchestrator, _, _ = build(
            ["ma", "zzzz", "zzzz"],
            utterances=3,
            noise_limit=1,
            log=InteractionLog(path, max_bytes=100_000),
        )
        orchestrator.run()

        records = [json.loads(line) for line in path.read_text().splitlines()]
        # The third was ignored as persistent noise, so it takes no space.
        assert [r["phoneme"] for r in records] == ["MA", "NOISE"]
        assert [r["transcript"] for r in records] == ["ma", "zzzz"]
        assert [r["spoken"] for r in records] == [True, True]

    def test_unwritable_log_does_not_break_the_session(self, tmp_path):
        # A full or read-only filesystem must not end a therapy session.
        blocked = tmp_path / "file.txt"
        blocked.write_text("not a directory")
        orchestrator, _, sink = build(
            ["ma"], log=InteractionLog(blocked / "log.jsonl", max_bytes=1000)
        )
        orchestrator.run()
        assert len(sink.spoken) == 1

    def test_transcripts_stay_out_of_the_journal(self, caplog):
        caplog.set_level("INFO")
        orchestrator, _, _ = build(["zzzz"])
        orchestrator.run()
        assert "zzzz" not in caplog.text
