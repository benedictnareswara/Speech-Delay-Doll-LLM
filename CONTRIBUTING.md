# Contributing

How to set up SpeechLLM for development and how to submit a change.

## Development setup

### Prerequisites

- Python 3.10 or newer
- An Orange Pi Zero 3 is **not** required — everything except the DFPlayer and GPIO code runs on a laptop

### Clone and install

```bash
git clone https://github.com/benedictnareswara/Speech-Delay-Doll-LLM.git
cd Speech-Delay-Doll-LLM
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

This installs both packages from the checkout, with pytest and ruff.

### Try it without a doll

```bash
python tools/demo.py ma susu lalala      # as if these sounds had been recognized
python setup_models.py                   # once: downloads the VAD and Whisper models
python tools/demo.py --wav clip.wav      # a recording, through VAD and Whisper
python -m speechllm_device --dry-run     # your microphone; phrases are logged, not played
```

On Linux the last one also needs PortAudio: `sudo apt install libportaudio2`.

`.env.example` lists every setting and how to change it.

### Run the tests

```bash
pytest -q
```

The tests use fakes for the microphone, the DFPlayer and Whisper, so they need no hardware and no models. On the device, `deploy/orangepi/doctor.sh` checks the real parts.

### Lint

```bash
ruff check .
```

The code is not formatted with `ruff format`; running it would rewrite most files.

CI runs these checks, `python tools/verify_bank.py` and `shellcheck --severity=error deploy/orangepi/*.sh` on every pull request.

## Project structure

```
packages/speechllm-core/     Pure logic: detection, routing, phrase bank (zero dependencies)
packages/speechllm-device/   Orange Pi application: capture, VAD, STT, pipeline, hardware
tools/                       Laptop tools: demo, evaluation, training, phrase bank; bench_device for the Pi
deploy/orangepi/             Installer, diagnostics, systemd unit, wiring reference
assets/bank/manifest.json    Index of what's on the DFPlayer SD card
tests/                       All tests
```

`speechllm-core` has **no third-party dependencies** — keep it that way. This is a deliberate constraint: the device may not have a compiler, and this package must build everywhere.

## Making changes

### Adding a new phoneme

Three files must be updated together, or the new phoneme silently falls through to the generic noise pool:

1. `PHONEME_MAP` in `packages/speechllm-core/src/speechllm_core/detection/phonemes.py`
2. `INTENT_REGISTRY` in `packages/speechllm-core/src/speechllm_core/routing/intents.py`
3. `TEMPLATES` in `packages/speechllm-core/src/speechllm_core/routing/templates.py`

After changing these, re-render and re-burn the DFPlayer SD card:

```bash
python tools/render_bank.py
python tools/verify_bank.py
```

`tests/test_bank.py` enforces that all three tables stay in sync.

The optional `sounds` recognizer also has to learn the new label: add it to `SPOKEN` in `tools/eval_recognition.py`, generate the clips again and run `tools/train_sounds.py`. A test fails until its labels match the tables.

### Editing a therapy phrase

Modify the template text in `routing/templates.py`, then re-render only the changed phrase:

```bash
python tools/render_bank.py          # only changed phrases are re-synthesized
python tools/verify_bank.py
```

Every response must be **≤10 words**. The test suite enforces this across the entire template table.

### Code conventions

- Line length: 100 characters (configured in `pyproject.toml`)
- Use type hints for function signatures
- Keep `speechllm-core` dependency-free
- All therapy phrases are in Indonesian

## Submitting changes

1. Fork the repository
2. Create a branch from `main`
3. Make your changes and add tests if applicable
4. Run `pytest -q` and `ruff check .`
5. Open a pull request with a clear description of what changed and why

## Reporting issues

Open a GitHub issue. For hardware problems, include:

- Output of `sudo ./deploy/orangepi/doctor.sh`
- Board model and kernel version (`uname -a`)
- Serial port configuration (`ls /dev/ttyS* /dev/ttyUSB*`)
