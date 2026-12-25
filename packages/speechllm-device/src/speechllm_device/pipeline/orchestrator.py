"""
Pipeline Orchestrator

The main loop: capture → VAD → segmenter → STT → phoneme → router → sink.

    LISTENING ──frame──► VAD ──► Segmenter
                                    │ utterance
                                    ▼
                              (thinking chime)
                                    │
                              Whisper transcribe
                                    │
                              extract_phoneme
                                    │
                              SemanticRouter.route
                                    │
       ┌── mic gated ──────────► sink.speak ──► cooldown ──► drain ──► reset
       └──────────────────────────────────────────────────────────────┘

**Mic gating.** The speaker sits inches from the microphone, so nothing captured
while the device makes a sound may reach the VAD. Otherwise it transcribes its own
voice, answers that, and never stops. Every sound goes through the same gate: the
sink blocks until playback has finished, a cooldown covers the acoustic tail, and
the capture queue is drained. The thinking chime is the one sound not waited for,
because the reply that follows it closes the gate.

The loop is deliberately synchronous: a single-threaded loop with explicit
blocking is far easier to reason about on hardware than an event loop juggling
a blocking ONNX call and a blocking serial write.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from speechllm_core.bank.numbering import UiSound
from speechllm_core.detection.phonemes import extract_phoneme
from speechllm_core.routing.router import SemanticRouter, TherapyResponse
from speechllm_core.settings import settings

from speechllm_device.output.base import AudioSink, UnspeakableResponse
from speechllm_device.pipeline.interaction_log import InteractionLog
from speechllm_device.pipeline.segmenter import Segmenter, Utterance

if TYPE_CHECKING:
    # Type-only. Importing these eagerly would drag onnxruntime and
    # faster-whisper into every consumer of this module — including the tests,
    # which drive the loop with fakes and need neither.
    from speechllm_device.input.capture import AudioCapture
    from speechllm_device.input.stt import WhisperRecognizer
    from speechllm_device.input.vad import SileroVAD

logger = logging.getLogger(__name__)

# The recognizer fails the same way every time once it is broken. Give up after
# this many in a row and let systemd restart the process with a fresh one.
MAX_CONSECUTIVE_STT_FAILURES = 3

# Latency samples kept for the shutdown summary.
STATS_WINDOW = 500


@dataclass
class Stats:
    """Counters for the session, and recent latencies, logged on shutdown."""

    utterances: int = 0
    responses: int = 0
    noise_rejects: int = 0
    noise_ignored: int = 0
    stt_failures: int = 0
    unspeakable: int = 0
    stt_ms: deque[float] = field(default_factory=lambda: deque(maxlen=STATS_WINDOW))
    reply_ms: deque[float] = field(default_factory=lambda: deque(maxlen=STATS_WINDOW))

    def summary(self) -> str:
        def stat(xs: deque[float]) -> str:
            if not xs:
                return "n/a"
            ordered = sorted(xs)
            p50 = ordered[len(ordered) // 2]
            p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
            return f"p50={p50:.0f}ms p95={p95:.0f}ms max={ordered[-1]:.0f}ms"

        return (
            f"utterances={self.utterances} responses={self.responses} "
            f"noise={self.noise_rejects} (ignored {self.noise_ignored}) "
            f"stt_fail={self.stt_failures} unspeakable={self.unspeakable}\n"
            f"  STT              {stat(self.stt_ms)}\n"
            f"  UNTIL THE REPLY  {stat(self.reply_ms)}"
        )


class Orchestrator:
    """Runs the listen → respond loop until the capture ends or something raises."""

    def __init__(
        self,
        capture: AudioCapture,
        vad: SileroVAD,
        recognizer: WhisperRecognizer,
        router: SemanticRouter,
        sink: AudioSink,
        segmenter: Segmenter | None = None,
        *,
        log: InteractionLog | None = None,
        cooldown_ms: int | None = None,
        thinking_gap_ms: int | None = None,
        noise_limit: int | None = None,
        noise_quiet_s: float | None = None,
    ):
        self._capture = capture
        self._vad = vad
        self._stt = recognizer
        self._router = router
        self._sink = sink
        self._segmenter = segmenter or Segmenter(
            sample_rate=settings.audio_sample_rate,
            frame_size=settings.audio_block_size,
            min_speech_ms=settings.vad_min_speech_ms,
            max_speech_ms=settings.vad_max_speech_ms,
            silence_ms=settings.vad_silence_ms,
        )
        self._log = log
        self._cooldown_ms = (
            settings.speak_cooldown_ms if cooldown_ms is None else cooldown_ms
        )
        self._thinking_gap_ms = (
            settings.thinking_chime_min_gap_ms if thinking_gap_ms is None else thinking_gap_ms
        )
        self._noise_limit = settings.noise_prompt_limit if noise_limit is None else noise_limit
        self._noise_quiet_s = settings.noise_quiet_s if noise_quiet_s is None else noise_quiet_s
        # Far enough in the past that the first utterance of a session always
        # gets its chime.
        self._last_reply_end = float("-inf")
        self._last_noise = float("-inf")
        self._noise_streak = 0
        self._stt_failure_streak = 0
        self.stats = Stats()

    # ── Main loop ────────────────────────────────────────────

    def run(self) -> None:
        """Block, processing microphone audio.

        Returns only if the capture ends by itself. Losing the microphone and a
        shutdown signal both arrive as exceptions, for __main__ to sort out.
        """
        self._sink.play_ui(UiSound.READY, wait=True)
        self._recover()
        logger.info("Listening")

        try:
            for frame in self._capture.frames():
                is_speech, confidence = self._vad.detect(frame)
                utterance = self._segmenter.push(frame, is_speech, confidence)
                if utterance is not None:
                    self._handle(utterance)
        finally:
            logger.info("Session stats:\n%s", self.stats.summary())

    # ── One interaction ──────────────────────────────────────

    def _handle(self, utterance: Utterance) -> None:
        started = time.monotonic()
        self.stats.utterances += 1
        logger.info(
            "Utterance %.0fms (%s, peak=%.2f)",
            utterance.duration_ms, utterance.reason.value, utterance.peak_confidence,
        )

        # Feedback that we heard them, covering the seconds of STT latency.
        #
        # Suppressed during a rapid back-and-forth: chiming after every single
        # utterance lands under a second behind the previous reply and reads as
        # interruption rather than acknowledgement. It earns its place when the
        # child has been quiet and is starting something new.
        quiet_ms = (started - self._last_reply_end) * 1000
        # Also skipped when no reply is likely to follow and close the mic gate.
        if (
            quiet_ms >= self._thinking_gap_ms
            and self._stt_failure_streak == 0
            and not self._ignoring_noise(started)
        ):
            self._sink.play_ui(UiSound.THINKING)

        # ── Transcribe ───────────────────────────────────────
        stt_start = time.monotonic()
        try:
            recognition = self._stt.transcribe(utterance.audio)
        except Exception:
            self.stats.stt_failures += 1
            self._stt_failure_streak += 1
            if self._stt_failure_streak >= MAX_CONSECUTIVE_STT_FAILURES:
                raise
            logger.exception("Transcription failed")
            # The error sound asks the child to try again, which would only fail
            # again. Play it once.
            if self._stt_failure_streak == 1:
                self._sink.play_ui(UiSound.ERROR, wait=True)
                self._last_reply_end = time.monotonic()
            self._recover()
            return
        self._stt_failure_streak = 0
        stt_ms = (time.monotonic() - stt_start) * 1000
        self.stats.stt_ms.append(stt_ms)

        # ── Route ────────────────────────────────────────────
        # The lower of the two: better to treat a real sound as NOISE than to act
        # on a word that Whisper made up from something that was barely speech.
        confidence = min(recognition.confidence, utterance.peak_confidence)
        phoneme_result = extract_phoneme(recognition.text, confidence)
        response = self._router.route(phoneme_result)
        reply_ms = (time.monotonic() - started) * 1000
        self.stats.reply_ms.append(reply_ms)
        # The transcript stays out of the journal, which this process can neither
        # restrict nor expire.
        logger.info("Heard %s (STT %.0fms)", response.phoneme, stt_ms)
        logger.debug("Transcript: %r", recognition.text)

        if self._should_answer(response, started):
            spoken = self._speak(response)
            self._log_interaction(utterance, recognition.text, response, stt_ms, reply_ms, spoken)
        else:
            # Not logged either: a television left on would push the child's own
            # records out of the log within a day.
            logger.info("Not answering: %d unrecognised sounds in a row", self._noise_streak)
        self._recover()

    def _speak(self, response: TherapyResponse) -> bool:
        """Say it, with the microphone gated for the whole call."""
        try:
            self._sink.speak(response)
        except UnspeakableResponse as e:
            # Should be unreachable: every response now carries a bank position.
            # Kept so a stale manifest fails loudly instead of playing silence.
            logger.error("Cannot speak response: %s", e)
            self.stats.unspeakable += 1
            self._sink.play_ui(UiSound.ERROR, wait=True)
            return False
        else:
            self.stats.responses += 1
            return True
        finally:
            # Timed from when the reply stopped sounding, not when the utterance
            # arrived — the gap the child experiences is silence after the speaker.
            self._last_reply_end = time.monotonic()

    # ── Persistent noise ─────────────────────────────────────

    def _ignoring_noise(self, now: float) -> bool:
        return (
            0 < self._noise_limit <= self._noise_streak
            and now - self._last_noise < self._noise_quiet_s
        )

    def _should_answer(self, response: TherapyResponse, now: float) -> bool:
        """Count consecutive unrecognised sounds. False once there are too many."""
        if response.source != "fallback":
            self._noise_streak = 0
            return True

        self.stats.noise_rejects += 1
        ignoring = self._ignoring_noise(now)
        if now - self._last_noise >= self._noise_quiet_s:
            self._noise_streak = 0
        self._noise_streak += 1
        self._last_noise = now
        if ignoring:
            self.stats.noise_ignored += 1
        return not ignoring

    # ── Mic gate ─────────────────────────────────────────────

    def _recover(self) -> None:
        """Close the mic gate cleanly and return to a listening state."""
        if self._cooldown_ms:
            time.sleep(self._cooldown_ms / 1000.0)
        dropped = self._capture.drain()
        if dropped:
            logger.debug("Dropped %d frames captured while speaking", dropped)
        # Silero carries LSTM state between calls; without a reset it treats the
        # device's own speech as leading context for the child's next sound.
        self._vad.reset()
        self._segmenter.reset()

    # ── Logging ──────────────────────────────────────────────

    def _log_interaction(
        self,
        utterance: Utterance,
        text: str,
        response: TherapyResponse,
        stt_ms: float,
        reply_ms: float,
        spoken: bool,
    ) -> None:
        if self._log is None:
            return
        self._log.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "utterance_ms": round(utterance.duration_ms),
                "end_reason": utterance.reason.value,
                "vad_peak": round(utterance.peak_confidence, 3),
                "transcript": text,
                "phoneme": response.phoneme,
                "intent": response.intent_category,
                "technique": response.technique,
                "source": response.source,
                "response": response.text,
                "bank": f"{response.bank_phoneme}[{response.bank_variant}]",
                "spoken": spoken,
                "stt_ms": round(stt_ms),
                "reply_ms": round(reply_ms),
            }
        )
