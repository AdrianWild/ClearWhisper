# ClearWhisper release for Linux

Version 2026.12.25

This is the Linux release of ClearWhisper. The same source is also released for macOS and for Windows. Those notes are in `releases/macos.md` and `releases/windows.md`.

## Machine

- Ubuntu 24.04 x86_64
- CPU with AVX2
- Python 3.14
- About 16 GB of memory on the machine that ran the Linux check

The pinned wheels do not run on a CPU without AVX2.

## What this release contains

The program, the tests, the fitted confidence files, and the notes. It does not contain the virtualenv, the footage, or the downloaded model weights. Those are created on the Linux machine that will run it.

## Install

Ubuntu 24.04 does not ship Python 3.14. These steps add it, then install FFmpeg and the libraries MediaPipe and OpenCV load.

```sh
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.14 python3.14-venv ffmpeg espeak-ng libegl1 libgl1 libglib2.0-0 libsndfile1
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/setup_models.py
```

`libegl1` is required. Without it, face tracking stops with `libEGL.so.1: cannot open shared object file`.

`setup_models.py` downloads the face model, the YuNet small-face detector, the Light-ASD weights, Auto-AVSR, the lip-reading weights, the multilingual lip-reading weights, and the VisualVoice weights, and it caches Whisper, wav2vec2, and the speaker model. After that the program runs offline.

## Run

```sh
.venv/bin/python clearwhisper.py video.mp4 --language en
.venv/bin/python clearwhisper.py talk.wav --language en --lips off
.venv/bin/python clearwhisper_ui.py video.mp4
.venv/bin/python -m pytest tests -q
```

A sound-only file opens in the same review window. There is no face to read. A blue and orange landscape follows the sound and turns while the file plays. The ridges cover 0–8 kHz, the same band as the spectrogram.

The review window language menu offers Detect automatically and the spoken languages listed in `docs/SUPPORTED_LANGUAGES.md`, including Korean, Japanese, Manipuri, the Tibetan dialects, and the Mongolian languages. Lip reading runs for English, Spanish, French, Arabic, and Chinese. The header shows the ECLECTIC DESIGNS mark in front of ClearWhisper, with “by ECLECTIC DESIGNS Inc.” under the name.

The synthetic test tools use `espeak-ng`, or `espeak` if that is the installed command. Those voices differ from macOS `say`.

On Linux, Whisper runs on one CPU thread. On the Linux machine used for this release, the library's own thread count changed the words from one run of the same file to the next. macOS keeps the library default.

## Build this archive

From a git checkout, on Linux or on macOS:

```sh
.venv/bin/python tools/make_release.py --platform linux
```

The archive is written to `releases/dist/clearwhisper-linux-<commit>.tar.gz`. `BUILD.txt` inside it points at this note. The same command with `--platform macos` or `--platform windows` writes that archive. `--platform all` writes all three. The program in the archives is the same.

## What was checked on this machine

On 20 December 2026 this build was installed on Ubuntu 24.04 x86_64 with Python 3.14.11.

- The pinned packages installed.
- `tools/setup_models.py` downloaded the face model, Light-ASD, Auto-AVSR, the lip-reading weights, and the VisualVoice weights.
- `pytest tests -q` passed 27 tests.
- `clearwhisper.py` transcribed the GRID clip `bbaf2n.mpg` with `--language en --lips on`. The face was found in every frame. The transcript was `Bimblue F2 now.`

A later check on the same day opened sound-only WAV and MP3 files, including a poor recording, and played them in the review window. The landscape, the word rows, and the quality strip are in the README pictures. `pytest tests -q` then passed 28 tests, including the check that builds both release archives.

That check shows the Linux build runs. The word-error and confidence percentages in the README were measured on the Mac, and this Linux check does not replace those measurements.

On 21 December 2026 the same Linux machine scored French. `tools/eval_french.py` transcribed 40 FLEURS French test clips with Whisper `small` and `--language fr`. Words wrong were 25.0%. The table is `docs/checks/french_pack_check.txt`. `clearwhisper.py` on one of those clips printed that the fitted English confidence scores were not used. `pytest tests -q` passed 29 tests.

Later the same day the machine scored the other languages on 40 shared FLEURS sentences. Words wrong were English 5.4%, Spanish 5.5%, Russian 8.9%, French 20.1%, Arabic 35.3%, and Hindi 56.4%. Chinese was 9.0% characters wrong after Traditional characters were converted to Simplified. The summary is `docs/checks/language_pack_check.txt`.

The same day the sound-only landscape was checked against the spectrogram. The landscape had been reading frequencies out to 22 or 24 kHz, so 37 of its 56 ridges sat above the spectrogram's 8 kHz top and did not move. It now uses 0–8 kHz. `pytest tests -q` passed 31 tests.

## Licence

ClearWhisper's own code is free for personal use, private study, and unpaid research. Commercial use needs a paid licence. The terms are in `LICENSE`. Lip-reading weights stay under the research terms of their training data.
