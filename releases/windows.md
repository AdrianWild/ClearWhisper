# ClearWhisper release for Windows

Version 2026.12.25

This is the Windows release of ClearWhisper. The same source also runs on macOS and on Linux. Those notes are in `releases/macos.md` and `releases/linux.md`.

## Machine

- Windows 10 or newer, x86_64
- CPU with AVX2
- Python 3.14
- Git for Windows, so `tools/setup_models.py` can clone the lip-reading code
- The Visual C++ runtime, which CTranslate2 needs on Windows

The pinned wheels do not run on a CPU without AVX2. They also do not cover Windows ARM. CTranslate2 4.9.3 does not support the `int8` mode this program uses on Windows ARM.

This build has not been installed or run on a Windows machine. The word-error and confidence numbers in the README were measured on the Mac.

## What this release contains

The program, the tests, the fitted confidence files, and the notes. It does not contain the virtualenv, the footage, or the downloaded model weights. Those are created on the Windows machine that will run it.

## Install

Install Python 3.14 from python.org, and Git for Windows. Then, in the unpacked folder:

```bat
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tools\setup_models.py
```

`setup_models.py` downloads the face model, the YuNet small-face detector, the Light-ASD weights, Auto-AVSR, the lip-reading weights, the Chinese lip-reading weights, the multilingual lip-reading weights, and the VisualVoice weights, and it caches Whisper, wav2vec2, and the speaker model. It uses `curl` and `git`. After that the program runs offline.

`python_speech_features==0.6` is published only as source, so pip builds that small package during install.

## Run

```bat
.venv\Scripts\python clearwhisper.py video.mp4 --language en
.venv\Scripts\python clearwhisper.py talk.wav --language en --lips off
.venv\Scripts\python clearwhisper_ui.py video.mp4
.venv\Scripts\python -m pytest tests -q
```

A sound-only file opens in the same review window. There is no face to read. A blue and orange landscape follows the sound and turns while the file plays. The ridges cover 0–8 kHz, the same band as the spectrogram.

The review window language menu offers Detect automatically and the spoken languages listed in `docs/SUPPORTED_LANGUAGES.md`, including Korean, Japanese, Manipuri, the Tibetan dialects, and the Mongolian languages. Lip reading runs for English, Spanish, French, Arabic, and Chinese. The header shows the ECLECTIC DESIGNS mark in front of ClearWhisper, with “by ECLECTIC DESIGNS Inc.” under the name.

The synthetic test tools use `espeak-ng` if that command is installed. Those voices differ from macOS `say` and from the Linux check.

On Windows, Whisper uses the library's default CPU thread count. The Linux machine used for that release needed one thread, because a higher count changed the words from run to run. That thread check has not been done on Windows.

## Build this archive

From a git checkout, on Windows, macOS, or Linux:

```bat
.venv\Scripts\python tools\make_release.py --platform windows
```

On macOS or Linux the same command uses `.venv/bin/python`. The archive is written to `releases/dist/clearwhisper-windows-<commit>.tar.gz`. `BUILD.txt` inside it points at this note. `--platform all` writes the macOS, Linux, and Windows archives. Windows 10 and later can unpack the archive with `tar`.

## What was checked

The archive command and the test suite were run on Linux. A Windows install, a model download, and a transcription on Windows have not been run.

## Licence

ClearWhisper's own code is free for personal use, private study, and unpaid research. Commercial use needs a paid licence. The terms are in `LICENSE`. Lip-reading weights stay under the research terms of their training data.
