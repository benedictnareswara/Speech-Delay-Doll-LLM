#!/usr/bin/env python3
"""
Measure how often the recognizer gets the child's sound right.

SYNTHETIC SPEECH IS NOT TODDLER SPEECH. `generate` renders adult text-to-speech
voices, optionally shifted up in pitch and formants. That is good for catching
regressions and comparing two versions of the code. It says nothing reliable
about how the doll will do with a real child: for that, record real sounds,
sort them into label folders and point `run` at them.

    pip install piper-tts soxr espeakng-loader     # only `generate` needs these

    python tools/eval_recognition.py generate corpus/ --piper id_ID-news_tts-medium.onnx --espeak id
    python tools/eval_recognition.py run corpus/ --save after.json

    # Same corpus against an older checkout, then side by side:
    git archive <commit> --prefix=old/ | tar x -C /tmp
    PYTHONPATH=/tmp/old/packages/speechllm-core/src:/tmp/old/packages/speechllm-device/src \\
        python tools/eval_recognition.py run corpus/ --save before.json
    python tools/eval_recognition.py compare before.json after.json

Corpus layout, the same for synthetic and recorded clips (16 kHz mono 16-bit):

    corpus/<LABEL>/<group>/*.wav     MA/child01/03.wav, TIDAK/id+f2/tidak.wav
    corpus/NOISE/<group>/*.wav       words outside the vocabulary, toys, knocks, TV

<LABEL> is a label from detection/phonemes.py. <group> is a speaker or a kind of
noise; results are broken down by it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

# What gets spoken for each label. A dash separates repeated syllables so the
# synthesiser gives each its own beat, as babble does.
SPOKEN: dict[str, list[str]] = {
    "A": ["a", "ah"],
    "I": ["i", "ih"],
    "U": ["u", "uh"],
    "E": ["e", "eh"],
    "O": ["o", "oh"],
    "MA": ["ma", "mama", "ma, ma, ma"],
    "BA": ["ba", "baba", "ba, ba, ba"],
    "PA": ["pa", "papa", "pa, pa, pa"],
    "DA": ["da", "dada", "da, da, da"],
    "TA": ["ta", "tata", "ta, ta, ta"],
    "NA": ["na", "nana", "na, na, na"],
    "MAU": ["mau"],
    "ITU": ["itu"],
    "INI": ["ini"],
    "IYA": ["iya", "ya"],
    "TIDAK": ["tidak", "nggak"],
    "MAKAN": ["makan"],
    "MINUM": ["minum"],
    "SUSU": ["susu"],
    "JARGON": ["lalala", "la, la, la"],
}

# Things a toddler or a parent says near the doll that it has no reply for.
# The right answer is NOISE; any other label is a wrong reply.
OUT_OF_VOCABULARY = [
    "bola", "ibu", "ayah", "kucing", "anjing", "mobil", "buku", "dia", "air", "ikan",
    "kaki", "topi", "sepatu", "nasi", "roti", "kue", "gigi", "satu", "dua", "lima",
    "rumah", "kakak", "adik", "sini", "sana", "tidur", "mandi", "main", "lagi", "habis",
    "sudah", "belum", "panas", "dingin", "tolong", "apa", "siapa", "di mana", "ayo", "halo",
]

# Adults talking to each other near the doll. Also NOISE.
SENTENCES = [
    "ayo pakai sepatu dulu", "ini sudah malam", "kamu mau ke mana", "makan dulu baru main",
    "itu bukan punya kita", "nanti kita beli susu", "iya sebentar lagi", "tidak boleh begitu",
    "mama masih di kantor", "tolong ambil minum di meja", "adik jangan nangis ya",
    "besok libur sekolah", "airnya sudah habis", "siapa yang datang tadi", "coba lihat ke sini",
    "filmnya bagus sekali", "jangan lupa bawa payung", "papa pulang jam enam",
]

PITCH_FACTORS = (1.0, 1.25, 1.5)
SNRS_DB: tuple[float | None, ...] = (None, 20.0, 10.0)


# ── Audio helpers ────────────────────────────────────────────


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        spec = (wf.getframerate(), wf.getnchannels(), wf.getsampwidth())
        if spec != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: need 16 kHz mono 16-bit, got {spec}")
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    # Flat below 50 Hz so the room does not turn into a rumble.
    noise = np.fft.irfft(spectrum / np.sqrt(np.maximum(freqs, 50.0)), n)
    return noise / np.sqrt(np.mean(noise**2))


def as_utterance(voice: np.ndarray, snr_db: float | None, rng: np.random.Generator) -> np.ndarray:
    """Pad like the segmenter does (pre-roll, endpoint silence) and add room noise."""
    loud = np.abs(voice) > 0.02 * np.max(np.abs(voice))
    first, last = np.flatnonzero(loud)[[0, -1]]
    voice = voice[first : last + 1]
    rms = np.sqrt(np.mean(voice**2))
    gain = 10 ** (rng.uniform(-30, -16) / 20) / rms  # quiet child to close child
    clip = np.concatenate([np.zeros(3200), voice * gain, np.zeros(8000)])
    floor_db = 45.0 if snr_db is None else snr_db
    return clip + pink_noise(len(clip), rng) * rms * gain * 10 ** (-floor_db / 20)


def non_speech(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Sounds that can get past the voice detector: hums, tunes, knocks."""
    t = np.arange(int(SAMPLE_RATE * 1.5)) / SAMPLE_RATE

    def note(freq: float, start: float, length: float) -> np.ndarray:
        env = np.where((t >= start) & (t < start + length), np.exp(-(t - start) * 5), 0.0)
        return env * sum(np.sin(2 * np.pi * freq * k * t) / k**2 for k in (1, 2, 3))

    base = rng.uniform(250, 600)
    knocks = sum(
        np.where(t >= s, np.exp(-(t - s) * 60), 0.0) for s in np.sort(rng.uniform(0, 1.2, 3))
    )
    sweep = 2 * np.pi * np.cumsum(np.linspace(base, base * rng.uniform(1.5, 3), len(t)))
    f0 = rng.uniform(110, 400)
    sounds = {
        "noise": pink_noise(len(t), rng) * 0.05,
        "tune": 0.15 * sum(note(base * 2 ** (s / 12), i * 0.3, 0.3)
                           for i, s in enumerate(rng.choice([0, 2, 4, 7, 9, 12], 5))),
        "beep": 0.1 * np.sin(2 * np.pi * rng.uniform(400, 2500) * t) * (t % 0.5 < 0.25),
        "sweep": 0.1 * np.sin(sweep / SAMPLE_RATE),
        "hum": 0.1 * sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6)),
        "knock": 0.5 * knocks * rng.normal(size=len(t)),
    }
    return {name: s + pink_noise(len(t), rng) * 0.001 for name, s in sounds.items()}


# ── Synthetic voices ─────────────────────────────────────────


class PiperSpeaker:
    """A Piper voice, always given Indonesian phonemes whatever its own language.

    Only one Indonesian Piper voice exists. Spanish and Italian voices reading
    Indonesian phonemes are accented but add genuinely different speakers.
    """

    def __init__(self, model: str):
        from piper import PiperVoice

        path, _, speaker = model.partition("#")
        self._voice = PiperVoice.load(path)
        self._voice.config.espeak_voice = "id"
        self._speaker = int(speaker) if speaker else None
        self.name = Path(path).stem + (f"-{speaker}" if speaker else "")

    def say(self, text: str, stretch: float, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig

        config = SynthesisConfig(
            speaker_id=self._speaker,
            length_scale=float(rng.uniform(1.0, 1.6)) * stretch,
            noise_scale=float(rng.uniform(0.4, 0.9)),
            noise_w_scale=float(rng.uniform(0.4, 0.9)),
        )
        chunks = [c.audio_float_array for c in self._voice.synthesize(text, config)]
        return np.concatenate(chunks), self._voice.config.sample_rate


class EspeakSpeaker:
    """espeak-ng formant synthesis: robotic, but unrelated to any Piper voice."""

    def __init__(self, voice: str):
        import ctypes

        import espeakng_loader

        self._ct = ctypes
        self._lib = ctypes.CDLL(espeakng_loader.get_library_path())
        # 2 = AUDIO_OUTPUT_SYNCHRONOUS: no sound card, samples go to the callback.
        self._rate = self._lib.espeak_Initialize(
            2, 0, espeakng_loader.get_data_path().encode(), 0
        )
        self._samples: list[np.ndarray] = []
        callback = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p
        )
        self._callback = callback(self._collect)  # espeak keeps the pointer
        self.name = "espeak-" + voice
        self._voice = voice.encode()

    def _collect(self, samples, count, _events) -> int:
        if samples and count > 0:
            self._samples.append(np.ctypeslib.as_array(samples, (count,)).copy())
        return 0

    def say(self, text: str, stretch: float, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        self._samples = []
        self._lib.espeak_SetSynthCallback(self._callback)
        if self._lib.espeak_SetVoiceByName(self._voice) != 0:
            raise ValueError(f"espeak-ng has no voice {self._voice.decode()!r}")
        self._lib.espeak_SetParameter(1, int(rng.uniform(100, 160) / stretch), 0)  # rate, wpm
        self._lib.espeak_SetParameter(3, int(rng.uniform(40, 70)), 0)  # pitch, 0-100
        data = text.encode()
        self._lib.espeak_Synth(
            data, self._ct.c_size_t(len(data) + 1), 0, 1, 0, 1, None, None
        )
        return np.concatenate(self._samples).astype(np.float32) / 32768.0, self._rate


def generate(args: argparse.Namespace) -> int:
    import soxr

    speakers = [PiperSpeaker(m) for m in args.piper] + [EspeakSpeaker(v) for v in args.espeak]
    if not speakers:
        print("Give at least one --piper model or --espeak voice")
        return 2
    written = 0
    for speaker in speakers:
        # Seeded per speaker, so adding one leaves the others' settings alone.
        # Piper draws its own noise internally: keep the WAVs, not the seed, when
        # two runs must be comparable.
        rng = np.random.default_rng([args.seed, *speaker.name.encode()])
        jobs = [(label, t) for label, texts in SPOKEN.items() for t in texts for _ in PITCH_FACTORS]
        jobs += [("NOISE", word) for word in OUT_OF_VOCABULARY]
        jobs += [("NOISE", sentence) for sentence in SENTENCES]
        for i, (label, text) in enumerate(jobs):
            sentence = text in SENTENCES
            pitch = 1.0 if sentence else PITCH_FACTORS[i % len(PITCH_FACTORS)]
            snr = SNRS_DB[int(rng.integers(len(SNRS_DB)))]
            audio, rate = speaker.say(text, 0.75 if sentence else pitch, rng)
            # Playing the clip faster raises pitch and formants together, as a
            # shorter vocal tract does; `stretch` above keeps the tempo.
            audio = soxr.resample(audio, rate * pitch, SAMPLE_RATE)
            audio = audio[: SAMPLE_RATE * 3]  # the segmenter cuts at VAD_MAX_SPEECH_MS
            group = speaker.name
            if label == "NOISE":
                group = ("sentences-" if sentence else "words-") + group
            condition = "clean" if snr is None else f"{snr:.0f}dB"
            stem = f"{text.replace(', ', '-').replace(' ', '_')}_x{pitch}_{condition}"
            write_wav(args.corpus / label / group / f"{stem}.wav", as_utterance(audio, snr, rng))
            written += 1
        print(f"  {speaker.name}: {len(jobs)} clips")
    rng = np.random.default_rng(args.seed)
    for i in range(args.sounds):
        for kind, audio in non_speech(rng).items():
            write_wav(args.corpus / "NOISE" / f"sound-{kind}" / f"{i:02d}.wav", audio)
            written += 1
    print(f"{written} clips in {args.corpus}")
    return 0


# ── Recognizers ──────────────────────────────────────────────


def device_backend(_args: argparse.Namespace):
    """The recognizer the device runs, as RECOGNIZER selects it. STT_MODEL_SIZE
    accepts a local model directory."""
    from speechllm_device.input import stt

    # A checkout from before RECOGNIZER existed has only the one class.
    recognizer = getattr(stt, "build_recognizer", stt.WhisperRecognizer)()

    def transcribe(clip: np.ndarray) -> tuple[str, float]:
        result = recognizer.transcribe(clip)
        return result.text, result.confidence

    return transcribe


def sherpa_backend(args: argparse.Namespace):
    """The same Whisper weights through sherpa-onnx, whose models are on GitHub
    rather than Hugging Face. It reports no confidence, so nothing is rejected
    for being unsure; compare text and matching only."""
    import sherpa_onnx

    if args.sherpa_dir is None:
        raise SystemExit("--backend sherpa needs --sherpa-dir")
    prefix = str(args.sherpa_dir / "tiny-")
    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=prefix + "encoder.int8.onnx", decoder=prefix + "decoder.int8.onnx",
        tokens=prefix + "tokens.txt", language="id", num_threads=2,
    )

    def transcribe(clip: np.ndarray) -> tuple[str, float]:
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, clip.astype(np.float32) / 32768.0)
        recognizer.decode_stream(stream)
        return stream.result.text, 1.0

    return transcribe


BACKENDS = {"device": device_backend, "sherpa": sherpa_backend}


def run(args: argparse.Namespace) -> int:
    from speechllm_core.detection.phonemes import extract_phoneme
    from speechllm_core.settings import settings

    paths = sorted(args.corpus.glob("*/**/*.wav"))
    if not paths:
        print(f"No <LABEL>/<group>/*.wav under {args.corpus}")
        return 1
    transcribe = BACKENDS[args.backend](args)
    rows = []
    for path in paths:
        parts = path.relative_to(args.corpus).parts
        clip = read_wav(path)
        started = time.monotonic()
        text, confidence = transcribe(clip)
        elapsed_ms = (time.monotonic() - started) * 1000
        found = extract_phoneme(text, confidence)
        accepted = found.confidence >= settings.phoneme_confidence_threshold
        rows.append({
            "clip": "/".join(parts),
            "label": parts[0],
            "group": parts[1] if len(parts) > 2 else "-",
            "heard": found.phoneme if accepted else "NOISE",
            "text": text,
            "confidence": round(confidence, 3),
            "ms": round(elapsed_ms, 1),
        })
    if args.save:
        args.save.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print_report([(None, rows)])
    if args.transcripts:
        print_transcripts(rows)
    return 0


# ── Reporting ────────────────────────────────────────────────


def tally(rows: list[dict]) -> tuple[float, float, float]:
    """Percent answered right, answered wrong, and not answered."""
    right = sum(r["heard"] == r["label"] for r in rows if r["label"] != "NOISE")
    silent = sum(r["heard"] == "NOISE" for r in rows)
    wrong = len(rows) - right - silent
    return tuple(100 * n / len(rows) for n in (right, wrong, silent))


def print_report(runs: list[tuple[str | None, list[dict]]]) -> None:
    def table(title: str, key, keep) -> None:
        names = sorted({key(r) for _, rows in runs for r in rows if keep(r)})
        if not names:
            return
        width = max(24, *(len(n) for n in names))
        print(f"\n{title:<{width}}" + "".join(f"  {name or '':>22}" for name, _ in runs))
        print(" " * width + "      n  right wrong none" * len(runs))
        for name in names + ["total"]:
            line = f"{name:<{width}}"
            for _, rows in runs:
                picked = [r for r in rows if keep(r) and name in ("total", key(r))]
                if picked:
                    line += "  {:5d}  {:4.0f}% {:4.0f}% {:3.0f}%".format(
                        len(picked), *tally(picked))
                else:
                    line += " " * 25
            print(line)

    def in_vocabulary(row: dict) -> bool:
        return row["label"] != "NOISE"

    table("By label", lambda r: r["label"], in_vocabulary)
    table("By speaker", lambda r: r["group"], in_vocabulary)
    def kind_of_noise(row: dict) -> str:
        kind = row["group"].split("-")[0]
        return kind if kind in ("words", "sentences") else row["group"]

    table("Should be ignored", kind_of_noise, lambda r: not in_vocabulary(r))
    print()
    for name, rows in runs:
        times = sorted(r["ms"] for r in rows)
        print(f"{name or 'recognition'}: median {times[len(times) // 2]:.0f} ms, "
              f"p95 {times[int(len(times) * 0.95)]:.0f} ms per clip on this machine")


def print_transcripts(rows: list[dict]) -> None:
    by_label: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_label[r["label"]][f"{r['text']!r}→{r['heard']}"] += 1
    for label, counts in by_label.items():
        print(f"\n{label}: " + "  ".join(f"{t} ×{n}" for t, n in counts.most_common(25)))


def compare(args: argparse.Namespace) -> int:
    runs = [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in (args.before, args.after)]
    if {r["clip"] for r in runs[0][1]} != {r["clip"] for r in runs[1][1]}:
        print("The two runs used different clips; generate the corpus once and reuse it")
        return 1
    print_report(runs)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("generate", help="render a labelled synthetic corpus")
    p.add_argument("corpus", type=Path)
    p.add_argument("--piper", action="append", default=[], metavar="MODEL.onnx[#SPEAKER]")
    p.add_argument("--espeak", action="append", default=[], metavar="VOICE", help="e.g. id, id+f2")
    p.add_argument("--sounds", type=int, default=10, help="clips of each non-speech sound")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=generate)

    p = commands.add_parser("run", help="recognize a corpus and score it")
    p.add_argument("corpus", type=Path)
    p.add_argument("--backend", choices=BACKENDS, default="device")
    p.add_argument("--sherpa-dir", type=Path, help="unpacked sherpa-onnx-whisper-tiny")
    p.add_argument("--save", type=Path, metavar="JSON")
    p.add_argument("--transcripts", action="store_true", help="also list what was heard")
    p.set_defaults(func=run)

    p = commands.add_parser("compare", help="put two saved runs side by side")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.set_defaults(func=compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
