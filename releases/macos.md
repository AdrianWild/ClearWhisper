# ClearWhisper release for macOS

Version 2026.12.25

This is the macOS release of ClearWhisper. The same source is also released for Linux and for Windows. Those notes are in `releases/linux.md` and `releases/windows.md`.

## Machine

- Apple Silicon
- macOS 15 or newer
- Python 3.14
- CPU path. The measured runs used the CPU. An experimental Apple GPU mode exists in the transcription engine and is not the default.

## What this release contains

The program, the tests, the fitted confidence files, and the notes. It does not contain the virtualenv, the footage, or the downloaded model weights. Those are created on the Mac that will run it.

## Install

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/setup_models.py
```

`setup_models.py` downloads the face model, the YuNet small-face detector, the Light-ASD weights, Auto-AVSR, the lip-reading weights, and the VisualVoice weights, and it caches Whisper, wav2vec2, and the speaker model. After that the program runs offline.

## Run

```sh
.venv/bin/python clearwhisper.py video.mp4 --language en
.venv/bin/python clearwhisper.py talk.wav --language en --lips off
.venv/bin/python clearwhisper_ui.py video.mp4
.venv/bin/python -m pytest tests -q
```

A sound-only file opens in the same review window. There is no face to read. A blue and orange landscape follows the sound and turns while the file plays. The ridges cover 0–8 kHz, the same band as the spectrogram.

The language menu offers Detect automatically and the spoken languages listed in `docs/SUPPORTED_LANGUAGES.md`, including Korean, Japanese, Manipuri, the Tibetan dialects, and the Mongolian languages. English lip reading and the fitted confidence file stay English. Spanish, French, Arabic, and Chinese lip reading fills the Lips row and leaves the sound transcript in place. The seven-language FLEURS scores in that note were measured on Linux. The header shows the ECLECTIC DESIGNS mark in front of ClearWhisper, with “by ECLECTIC DESIGNS Inc.” under the name.

The synthetic test tools use macOS `say`.

Whisper on macOS keeps the library's default CPU thread count. That is the setting the measurements below used. The Linux release uses one thread, because a higher count changed the words from run to run on the Linux machine that was checked.

## Build this archive

From a git checkout, on macOS or on Linux:

```sh
.venv/bin/python tools/make_release.py --platform macos
```

The archive is written to `releases/dist/clearwhisper-macos-<commit>.tar.gz`. `BUILD.txt` inside it points at this note. The same command with `--platform linux` or `--platform windows` writes that archive. `--platform all` writes all three. The program in the archives is the same.

## What was measured on this machine

The word-error, timing, confidence, face, lip-reading, fusion, and speaker numbers in the README and in `docs/MEASUREMENTS.md` were measured on this Mac. The footage and weight files behind those numbers are listed in `docs/FOOTAGE.md`.

## Licence

ClearWhisper's own code is free for personal use, private study, and unpaid research. Commercial use needs a paid licence. The terms are in `LICENSE`. Lip-reading weights stay under the research terms of their training data.
