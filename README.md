# ClearWhisper

Version 2026.12.22

Turns a video or a sound-only file into a transcript plus a separate per-word stream: each word with its start and end time, a calibrated likelihood that it is right, where it came from (sound, lips, or both), and optionally who said it.

- **Sound first.** Whisper (faster-whisper) transcribes the audio. English word times are refined by forced alignment. A noise-aware model turns raw scores into percentages.
- **Lips when the sound fails.** Where the sound is missing or poor, the speaker's mouth is tracked and lip-read (Auto-AVSR), and the two sources are combined word by word.
- **Says how sure it is.** A quality file marks good, poor, no-speech, and no-audio stretches, and flags places where sound and lips confidently disagree.
- **Spoken languages.** English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, North Korean, Japanese, Manipuri, Lhasa, Amdo, Kham, and Shigatse Tibetan, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha and Chakhar Mongolian, Buryat, and Kalmyk. The words come back in the language that was spoken. English lip reading uses the fitted confidence percentages. Chinese lip reading fills the Lips row and leaves the sound transcript in place. The other languages keep the recognizer's own times and its own word probability. Bishnupriya Manipuri and Zangskari are not in the menu: no continuous speech-to-text model for them could be run. The codes, the grouped menu, and the seven-language scores are in Supported languages and Language packs below.

The longer record of the review-window changes, the section lengths, and the thread assessment is `docs/CHANGES.md`. The language list and the language-pack scores stay in this README. Phase measurements: `docs/PLAN.md`. Footage and weights: `docs/FOOTAGE_AND_WEIGHTS.md`. Papers: `docs/PAPERS.md`.

## What the review window looks like

The header order is Open file, Language, then Advanced. A chosen face plays enlarged in the corner on the same side of the picture. The small square at the bottom left is the mouth patch the lip reader gets. The rows under the picture are Combined, Sound, and Lips, with the spectrogram beneath them.

![English close-up. The face mesh is on the speaker, the chosen face is enlarged, and the words sit above the spectrogram.](docs/images/review-closeup.png)

![The same meeting clip playing. The face, the caption, and the playhead move together.](docs/images/review-footage.gif)

A sound-only file has no picture. The landscape turns with the sound while the file plays. Its ridges use the same 0–8 kHz band as the spectrogram.

![Sound-only review window, with the landscape, the recognised words, and a green quality strip](docs/images/review-sound-landscape.png)

![The sound-only landscape turning while the file plays](docs/images/review-sound-landscape.gif)

![A Chinese speaker. The Sound row keeps the words from the sound, and the Lips row shows the Chinese lip reading.](docs/images/review-chinese-lips.png)

The Chinese picture is Wikitongues' "Tao speaking Yunnan Mandarin", used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Tao_speaking_Yunnan_Mandarin_with_Thai_and_Taiwanese_accent.webm. The meeting pictures are AMI meeting IS1006a, CC BY 4.0. The Chinese lip words are often wrong, and the transcript keeps the words from the sound.

![Advanced, with a section length for sound, faces, and lips, and the reference cancellation controls below.](docs/images/review-advanced.png)

## Platforms

The same program is released for macOS, Linux, and Windows. Setup, the command line, the review window, and the tests are the same code. The release notes are `releases/macos.md`, `releases/linux.md`, and `releases/windows.md`.

| | macOS | Linux | Windows |
|---|---|---|---|
| Machine | Apple Silicon, macOS 15 or newer | Ubuntu 24.04 x86_64, CPU with AVX2 | Windows 10 or newer, x86_64, CPU with AVX2 |
| Python | 3.14 | 3.14 | 3.14 |
| Whisper CPU threads | The library default used for the published measurements | One thread. The default thread count, and 2 or 4 threads, changed the words from one run to the next. | The library default. The one-thread check from Linux has not been done on Windows. |
| What was checked | The measured sets in `docs/PLAN.md` | Install, model download, the test suite, one GRID clip, sound-only files, and the seven-language FLEURS check | The release archive and the test suite, on Linux. A Windows install has not been run. |

The word-error and confidence numbers in this README were measured on the Mac. The Linux run confirmed that the same build installs and transcribes.

ClearWhisper's own code is free for personal use, private study, and unpaid research. Any commercial use needs a paid licence from the copyright holder first. The terms are in `LICENSE`.

Create the virtualenv on the machine that will run it. Copying a `.venv` from another machine does not work. `tools/setup_models.py` downloads the face model, the Light-ASD speaker weights, clones Auto-AVSR at commit `182b628`, and fetches the lip-reading weights. The two fitted confidence files, `models/confidence_small.json` and `models/confidence_vsr.json`, are included.

Test clips stay out of git. How to obtain AMI, GRID, and FLEURS is in `docs/DATA_SOURCES.md`.

## Setup (Python 3.14)

The pinned wheels need a CPU with AVX2.

### Linux (x86_64)

Ubuntu 24.04 example. Python 3.14 comes from the deadsnakes archive. `espeak-ng` is only needed for the synthetic test tools.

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

### Windows (x86_64)

Windows 10 or newer. Install Python 3.14 and Git for Windows. CTranslate2 also needs the Visual C++ runtime. This install has not been run on a Windows machine yet.

```bat
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tools\setup_models.py
```

### Apple Silicon, macOS 15 or newer

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/setup_models.py
```

After setup, ClearWhisper runs offline. If a model is missing it stops with exit code 2. `--online` lets it download. Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, and Kalmyk each download their own model on that first `--online` run. To move the program to an air-gapped machine, copy the project folder and the Hugging Face cache: `~/.cache/huggingface` on macOS and Linux, and `%USERPROFILE%\.cache\huggingface` on Windows.

## Usage

On macOS and Linux:

```sh
.venv/bin/python clearwhisper.py video.mp4 --language en
.venv/bin/python clearwhisper.py talk.wav --language en --lips off
.venv/bin/python clearwhisper.py silent.mp4
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

| Option | Meaning |
|---|---|
| `--model small` | Whisper size. Confidence calibration exists for `small`. |
| `--language en` | Skip language detection. Forced alignment is English-only. Lip reading runs for English and Chinese. |
| `--lips auto\|on\|off` | `auto` lip-reads when there is no sound or more than 2 s of poor sound. |
| `--speakers` | Label who said each word and link speakers to on-screen faces. |
| `--separate` | Keep the on-screen face's voice before transcribing. Off by default. |
| `--reference` | Song, playback capture, or same-time HVAC recording to cancel. |
| `--reference-kind music\|noise` | `music` for a song. `noise` for HVAC or central air. |
| `--formats` | Any of `txt,jsonl,quality,vtt,srt,ctm`. Default `txt,jsonl,quality`. |
| `--no-align` | Keep Whisper's own word times. |

Exit codes: 0 ok, 1 bad input, 3 nothing usable.

## Review window

```sh
.venv/bin/python clearwhisper_ui.py video.mp4
```

On Windows: `.venv\Scripts\python clearwhisper_ui.py video.mp4`.

The window is served on 127.0.0.1 only, with a one-time key in the address. Nothing is loaded from the Internet.

- Click a face to choose whose lips to read. Shift-click adds another piece of the same person, or a second face.
- A small face is often missed because the tracker looks at the whole picture shrunk down. **Focus on an area** searches again inside a box around the head and shoulders. Faces under about 50 px wide are flagged.
- Pause and drag the yellow box, or the four dots, to correct the mouth patch. Then press **Read lips**.
- The language menu sits after Open file. It groups the languages, and changing it re-transcribes the open file.
- Click a word to jump there. Scroll to zoom. Space plays or pauses. The speed menu includes 1.25×. That rate is for listening. The recognizer still reads the original recording.
- **Save files** writes the transcript, the word list, and the quality file next to the video.

**Advanced** sets how long each assessment section is: whole file, 15, 30, 60, or 120 seconds, separately for transcribing sound, finding faces, and reading lips. Whole file waits until that assessment finishes. A shorter section shows the first stretch, and the file can be played while the next section continues. **Use these lengths** saves the choice for the next assessment. **Assess this file again** runs the open file with those lengths. The default is whole file. Sound sections overlap by 1.5 seconds so a word on the cut is not lost. Face tracking stays in time order and shows the faces found so far. Lip reading starts after the faces are found.

The same dialog cancels background music or a noise reference when a second file is supplied. The recording that plays stays the original. **Use the original sound** puts the first transcript back.

The top right shows a percentage while sound is transcribed, faces are found, and lips are read. On a video, sound and faces run together. The playable copy appears before those assessments finish.

Sound-only files work the same way without the picture. Cover art in a sound file is ignored. Files a browser cannot play get a temporary playable copy.

## Supported languages

ClearWhisper transcribes the languages below. English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, and Japanese use the Whisper `small` model already in the program. North Korean uses that same Korean setting, because no public North Korean speech model was found. The other added languages download a separate model the first time that language is chosen. That first run needs `--online`. After the model is in `models/lang/`, the same language runs offline. The transcript is the language that was spoken. This version does not translate that transcript into English or into any other language.

| Language | Code | Where to set it |
|---|---|---|
| English | `en` | Menu, or `--language en` |
| Spanish | `es` | Menu, or `--language es` |
| Russian | `ru` | Menu, or `--language ru` |
| Chinese | `zh` | Menu, or `--language zh` |
| French | `fr` | Menu, or `--language fr` |
| Arabic | `ar` | Menu, or `--language ar` |
| Hindi | `hi` | Menu, or `--language hi` |
| South Korean | `ko` | Menu, or `--language ko` |
| North Korean | `kp` | Menu, or `--language kp` |
| Japanese | `ja` | Menu, or `--language ja` |
| Manipuri | `mni` | Menu, or `--language mni` |
| Tibetan, Lhasa | `bo` | Menu, or `--language bo` |
| Tibetan, Amdo | `adx` | Menu, or `--language adx` |
| Tibetan, Kham | `khg` | Menu, or `--language khg` |
| Tibetan, Shigatse | `sgs` | Menu, or `--language sgs` |
| Balti | `bft` | Menu, or `--language bft` |
| Dzongkha | `dzo` | Menu, or `--language dzo` |
| Ladakhi | `lbj` | Menu, or `--language lbj` |
| Sherpa | `xsr` | Menu, or `--language xsr` |
| Mongolian, Khalkha | `mn` | Menu, or `--language mn` |
| Mongolian, Chakhar | `mvf` | Menu, or `--language mvf` |
| Buryat | `bxr` | Menu, or `--language bxr` |
| Kalmyk | `xal` | Menu, or `--language xal` |

The review window menu groups the languages: the ones already on the shipped model, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages. It also has **Detect automatically**. Automatic detection uses the shipped Whisper model, so it will not choose Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Pick those languages in the menu. The command line detects the language when `--language` is left off. Changing the menu re-transcribes the file that is already open. `--language` still sets the menu when the window starts.

Lip reading runs for English and Chinese. Read lips stays off for every other language. Chinese lip words go in the Lips row. The transcript keeps the words from the sound, because the Chinese lip reader is often wrong on ordinary footage. The fitted confidence file was trained on English clips, so a run in another language keeps the recognizer's own word probability and prints a note that the English scores are not used. Word times for those languages stay the recognizer's own times. The English forced aligner does not run.

Manipuri is written in Meitei Mayek. Bishnupriya Manipuri is not offered. The speech paper found for it recognizes 28 isolated words, and there is no continuous model. Zangskari is not offered. The work found for it does not publish a recognizer that this program can run. Kham Tibetan is offered, and the published checkpoint's own test score is weak. Dzongkha, Ladakhi, Sherpa, and Chakhar use the MMS model, which is CC-BY-NC 4.0. Chakhar uses the MMS Mongolian adapter, which writes Cyrillic, because no Chakhar checkpoint could be run. The Buryat model writes the phonetic spelling from its training set. Kalmyk's published model card reports about 50% words wrong. The Dzongkha checkpoint that returned only blank output is not used.

## Language packs

The scores below are the check of those seven languages. Lip reading was off.

The first French check scored French's own first 40 FLEURS sentences: 25.0% words wrong. That table is `docs/french_pack_check.txt`.

The later check scored the same 40 sentence IDs in each language. Those clips are read speech. The check ran on Linux with one CPU thread, and the language was set to the clip language. Words wrong keeps the letters of that language. Chinese is scored by character, after Traditional characters are converted to Simplified, because Whisper often wrote Traditional characters and the FLEURS reference is Simplified. A digit and a spoken number are counted as different words. Summary: `docs/language_pack_check.txt`.

| Language | Score | Clips at or under 10% | What the check showed |
|---|---|---|---|
| English | 5.4% words wrong (46 of 852) | 31 of 40 | Close to the Spanish score on the same sentences. |
| Spanish | 5.5% words wrong (57 of 1030) | 33 of 40 | Most clips stayed close to the reference. |
| Russian | 8.9% words wrong (71 of 801) | 26 of 40 | Names and a few endings were the usual misses. |
| Chinese | 9.0% characters wrong (137 of 1525) | 22 of 40 | Before the Simplified conversion the same clips were 23.4% characters wrong. |
| French | 20.1% words wrong (206 of 1026) | 11 of 40 | Higher than English, Spanish, Russian, and Chinese on these sentences. |
| Arabic | 35.3% words wrong (269 of 762) | 3 of 40 | One clip came back as `اوووووووووو` and missed all 33 words. The middle clip was 33.3%. |
| Hindi | 56.4% words wrong (582 of 1032) | 0 of 40 | No clip was at or under 10%. On the worst clips the output stayed in Devanagari and was not the spoken sentence. |

These percentages are the FLEURS read-speech check. FLEURS is read speech, one speaker, short sentences. Hindi on this model is not ready to sell as a pack. Arabic needs a closer look before it is sold. The other Indian languages were not scored here. FLEURS has no Indian English test split, so Indian English was not scored. Korean, Japanese, and the other added languages were not part of that 40-sentence table.

```sh
.venv/bin/python clearwhisper.py talk.wav --language es --lips off
.venv/bin/python clearwhisper_ui.py talk.wav --language hi
.venv/bin/python clearwhisper.py talk.wav --language ko --lips off
.venv/bin/python clearwhisper.py talk.wav --language mni --lips off
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`. The command for the seven-language check is `tools/eval_language.py --all`. The first French check is `tools/eval_french.py`.

## Background music, noise, and the equalizer

A supplied song, or a same-time HVAC recording, can be cancelled from Advanced or with `--reference`. The reference has to be the signal that was playing. A song that is not in the recording, and an HVAC recording from another run, are left unused.

On one synthetic clip, Linux, Whisper `small`, one thread: the clean reading was 0 of 21 words wrong. An equal-level music mix was 1 of 21, and the cancelled sound was 0 of 21. The HVAC mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. Summary: `docs/reference_cancel_check.txt`.

On six LibriSpeech clips mixed with real noise, a 100 Hz high-pass helped at 0 dB: words wrong went from 5.5% to 4.5%. Noise cancellation raised the word error, so denoising stays off for transcription. Tables: `docs/eq_noise_check.txt` and `docs/eq_noise_check_0db.txt`.

## Threads

Sound transcription and face finding already run together. Frame decode runs ahead on a worker. Mouth crops use up to 4 threads. Whisper on Linux stays on one thread so the words stay stable. Face tracking stays in frame order. Lip reading uses one model, one mouth window at a time. The longer assessment is in `docs/CHANGES.md`.

## Papers

The papers that shipped, the papers left for later, and the papers left out are in `docs/PAPERS.md`. The measured values behind those decisions are in `docs/PLAN.md`.

On these clips, Whisper `small` was about 25% of words wrong on four-person meetings with close mics, and about 39% with a room mic. English alignment raised AMI word starts within 0.1 s from 68% to 90%. Lip reading is a fallback: 66% and 76% of words wrong on GRID, and 139% on AMI. Denoising before transcription made the results worse and stays off.

## Outputs

`video.words.jsonl`, one word per line:

```json
{"word": "birch", "start": 0.52, "end": 0.8, "confidence": 90.7, "confidence_raw": 83.9, "source": "audio", "speaker": "S1", "segment": 0, "aligned": true}
```

- `confidence`: estimated chance (%) the word is right.
- `source`: `audio`, `lips`, or `both`.
- `alternates`: other words proposed for that time. The transcript word stays the one in `word`.
- `video.quality.jsonl`: quality stretches and mismatch records.

## Limits

- Most meeting errors are missed words in overlapping talk.
- Lip reading is far weaker than sound. Lip words carry their own, usually low, confidence.
- The outputs are estimates. They are not forensic evidence.

## Licences and consent

- ClearWhisper's own code is under `LICENSE`. Personal use, private study, and unpaid research are allowed. Business use needs a paid licence from ECLECTIC DESIGNS Inc (https://Eclecticdesigns.ca) before that use starts.
- Third-party code stays under its own terms: faster-whisper (MIT), Auto-AVSR code (Apache-2.0), MediaPipe (Apache-2.0), wav2vec2-base-960h (Apache-2.0), SpeechBrain ECAPA (Apache-2.0).
- Lip-reading weights inherit the terms of their training data, which are largely research-only.
- Lip reading can be used for surveillance. Use it only on video of people who have agreed to it.

## Development

```sh
.venv/bin/python -m pytest tests -q
```

On Windows: `.venv\Scripts\python -m pytest tests -q`.

| Tool | Checks |
|---|---|
| `tools/eval_language.py --all` | The seven-language FLEURS check |
| `tools/eval_eq_noise.py` | Equalizer and noise cancellation |
| `tools/eval_lipreading.py` | Lip-reading accuracy and timing |
| `tools/eval_fusion.py` | Sound, lips, and combined |
| `tools/make_release.py --platform macos\|linux\|windows\|all` | Source archives |

Release archives are built from a git checkout and land in `releases/dist/`. Each archive is named `clearwhisper-<platform>-<commit>.tar.gz`. It does not contain the virtualenv, the footage, or the downloaded weights.
