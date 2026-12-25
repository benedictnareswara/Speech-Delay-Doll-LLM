# SpeechLLM: an offline speech-practice doll for Indonesian toddlers

A toddler says "ma". The doll answers "Mama! Iya Mama di sini sayang!"

SpeechLLM listens for early sounds from Indonesian children aged 18 to 36 months, works out which of 20 sounds it heard, and answers with one of 105 recorded phrases. It runs on an Orange Pi Zero 3 with no internet connection, account or API key.

It is a prototype. It has not been tested with children or reviewed by a speech therapist, and it is not a medical device.

## Try it

No doll needed, only Python 3.10 or newer:

```bash
git clone https://github.com/benedictnareswara/Speech-Delay-Doll-LLM.git
cd Speech-Delay-Doll-LLM
python3 tools/demo.py ma susu lalala
```

```
heard      'ma'
label      MA
technique  modeling
phrase     Makan! Yuk makan, enak!
track      01/047.mp3
```

To run a recording through the real listening pipeline:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python setup_models.py              # once: downloads the voice detector and Whisper tiny
python tools/demo.py --wav clip.wav
```

## How it works

```
microphone → voice detection → recognizer → label → phrase → DFPlayer plays track 047
             (Silero VAD)      (Whisper)     MA      MA[1]
```

The speaker module, a DFPlayer Mini, plays numbered MP3 files from its own SD card and cannot say anything else. So every phrase is rendered once on a laptop, and at runtime the board only chooses a track number. That is why the doll needs no network, and why it can never say something nobody wrote down.

Three details do most of the work of making this usable:

- **It must not hear itself.** The speaker sits next to the microphone. The microphone stays closed until each phrase has finished and the room has gone quiet, for the greeting and the error sound as well.
- **Short sounds must survive.** The voice detector needs a few frames to be sure, by which time the consonant that separates "ma" from "a" is over. The segmenter keeps the audio from just before the trigger and puts it back.
- **Code and recordings must agree.** Track numbers are derived from the phrase table. The device refuses to start if the table and the manifest of the rendered bank differ, and `tools/verify_bank.py --card` checks the SD card itself.

## Recognition

This is the hard part. Whisper is trained to write sentences, and toddlers at this stage do not speak in sentences: given a lone "pa", Whisper tiny often writes "Bye!".

There are two recognizers, chosen with `RECOGNIZER`:

- `whisper` (default) transcribes, then matches the text to a label.
- `sounds` runs only Whisper's encoder and feeds it to an 80 KB linear classifier for the 20 sounds, plus "none of these".

| | Right | Wrong | No answer | Vowels and syllables right | Other words answered by mistake | Adult sentences answered by mistake |
|---|---|---|---|---|---|---|
| First version of this repo | 21% | 25% | 54% | 15% | 20% | 33% |
| `whisper` | 21% | 20% | 59% | 15% | 7% | 1% |
| `sounds` | 47% | 10% | 43% | 36% | 18% | 0% |

The first three columns cover 480 clips of the 20 sounds. The mistakes were counted on 147 clips of other words and 70 of adult sentences. The clips go straight to the recognizer, so sounds that the voice detector misses are not counted: it misses more of the high-pitched ones.

**These are synthetic adult voices, not children.** The clips come from 20 text-to-speech voices, some raised in pitch, some with added room noise. `sounds` was scored on each voice by a classifier that had never heard that voice, its close relatives, or the same words to ignore. Real toddlers will be harder. `sounds` stays optional until someone has tried it on recordings of real children. To do that, sort 16 kHz mono WAV files into folders by label and run:

```bash
python tools/eval_recognition.py run recordings/                     # recordings/MA/child01/03.wav
RECOGNIZER=sounds python tools/eval_recognition.py run recordings/
```

`tools/eval_recognition.py --help` explains how to generate the synthetic clips. To train on recordings as well, copy them in among those clips, one group per child, and run `tools/train_sounds.py` on the folder.

## How it responds

| Technique | Child | Doll |
|---|---|---|
| Expansion: build the sound or word into something longer | "susu" | "Susu enak! Yuk minum susu!" |
| Modeling: say a clear example word | "ma" | "Mama! Iya Mama di sini sayang!" |
| Melodic response: welcome babble, offer a real word | "lalala" | "Wah suara bagus! Coba bilang Mama!" |

Phrases have at most 10 words, which the tests enforce. The same phrase is never played twice in a row for the same sound. After several unrecognized noises in a row, such as a television, the doll goes quiet until it recognizes something again or the room settles.

## Privacy

Audio is never saved. The doll does keep a local log of what it recognized and how it answered, so that an adult can follow progress. The [deployment guide](deploy/orangepi/README.md#what-the-device-records) lists every field and shows how to turn the log off or delete it. The service has no network access.

## Hardware

| Part | Notes |
|---|---|
| Orange Pi Zero 3 | Allwinner H618, quad Cortex-A53 |
| USB microphone | Any UAC capsule |
| DFPlayer Mini + microSD | FAT32, ≤32 GB, separate from the OS card |
| Speaker 4Ω 3W | Driven directly from DFPlayer SPK_1 (6) / SPK_2 (8) |
| 1kΩ resistor | Series on the Pi TX → DFPlayer RX line |
| Powerbank, 5V 3A, 10,000 mAh | Feeds the Pi's USB-C; the DFPlayer takes 5V from header pin 2 |

The [setup guide](deploy/orangepi/SETUP.md) goes from a blank SD card to a running doll, with a check after every stage. The [hardware reference](deploy/orangepi/README.md) has the wiring, power notes and troubleshooting.

## Installing on the board

```bash
git clone https://github.com/benedictnareswara/Speech-Delay-Doll-LLM.git ~/Speech-Delay-Doll-LLM
cd ~/Speech-Delay-Doll-LLM
sudo ./deploy/orangepi/install.sh
sudo ./deploy/orangepi/doctor.sh     # checks the whole install and names the fix for each failure
```

Measure the board with `tools/bench_device.py` before tuning anything: recognition is the slowest step.

## Recording the phrases

This runs on a laptop and is the only step that uses a text-to-speech service. It needs ffmpeg.

```bash
pip install -r tools/requirements-tools.txt
python tools/render_bank.py                        # gTTS, free, no key
python tools/render_bank.py --voice google-cloud   # or a Google Cloud voice
python tools/verify_bank.py
```

Only changed phrases are rendered again. Then copy to the DFPlayer's card — FAT32 with an **MBR** partition table, ≤32 GB, laid out as `01/001.mp3 … 01/105.mp3` and `02/001.mp3 … 02/003.mp3`. The [setup guide](deploy/orangepi/SETUP.md) has the full steps (Phase 4). In short:

```powershell
# Windows: diskpart → clean → create partition primary → format fs=fat32
robocopy .\assets\bank\01 E:\01 /E ; robocopy .\assets\bank\02 E:\02 /E
python tools\verify_bank.py --card E:\
```

```bash
# macOS: stripping AppleDouble metadata is NOT optional — the DFPlayer counts ._ files as tracks
diskutil eraseDisk FAT32 BANK MBRFormat /dev/diskN
cp -R assets/bank/01 assets/bank/02 /Volumes/BANK/
dot_clean /Volumes/BANK && find /Volumes/BANK -name '._*' -delete
python tools/verify_bank.py --card /Volumes/BANK
```

## Layout

```
packages/speechllm-core/     labels, routing, phrase bank; no dependencies, no hardware
packages/speechllm-device/   microphone, voice detection, recognizers, main loop, speaker
tools/                       demo, evaluation, training, phrase rendering, benchmark
deploy/orangepi/             installer, health check, service, wiring and setup guides
assets/bank/manifest.json    which phrase is on which track
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers the tests and how to add a sound or a phrase.

## License

MIT
