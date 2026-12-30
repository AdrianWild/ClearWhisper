# ClearWhisper

Version 2026.12.25

<a href="https://grok.com/product/build"><img src="docs/images/grok-build.png" alt="Grok Build" width="220"></a>

Built with Grok Build.

ClearWhisper turns a video with sound, a video with no sound, or a sound-only file into a transcript. It measures the signal-to-noise ratio automatically and uses that measurement when it scores each word. The transcript stays in the language that was spoken. When translation is on, it also writes an English line. Once configured, it is an offline-only tool. Each word keeps its start and end time, a percentage for how likely it is right, the source of the word (sound, lips, or both), and optionally who said it.

No other tool found in this project's paper review writes that transcript. Open lip-reading repositories write words from a mouth. ClearWhisper writes the start time, the end time, a calibrated percentage, and whether the word came from sound, lips, or both. It does that offline, after setup, for a video or a sound-only file. Where the sound is poor, it reads the mouth for that stretch and keeps both readings. The review found no open lip-reading repository that supplies per-word timestamps or a calibrated confidence. Both of those were written here and fitted on this project's clips.

## What it does

- **Sound first.** Whisper (faster-whisper) transcribes the audio. English word times are refined by forced alignment. A noise-aware model turns raw scores into percentages.
- **Lips when the sound fails.** Where the sound is missing or poor, the speaker's mouth is tracked and lip-read (Auto-AVSR), and the two sources are combined word by word.
- **Confidence and quality.** A quality file marks good, poor, no-speech, and no-audio stretches, and flags places where sound and lips confidently disagree.
- **Languages.** English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, North Korean, Japanese, Manipuri, Lhasa, Amdo, Kham, and Shigatse Tibetan, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha and Chakhar Mongolian, Buryat, and Kalmyk. The transcript stays in the language that was spoken. A video and a sound-only file use the same English line, written from the sound transcript. Help in the review window lists which languages get that line, and which languages can be lip-read. Codes, models, and translation are in `docs/SUPPORTED_LANGUAGES.md`. The recorded scores are in `docs/ASSESSMENT_TEMPLATE.md`.

The longer record of the review-window changes, the section lengths, and the thread assessment is `docs/CHANGES.md`. How to read the code: `docs/CODE.md`. The picture of the steps is `docs/PIPELINE.md`. Measurements: `docs/MEASUREMENTS.md`. Footage and weights: `docs/FOOTAGE.md`. Papers: `docs/PAPERS.md`. The rest of the notes are listed in `docs/README.md`.

## What has been assessed

A scored yes means the language or weight was run and the result was recorded. It does not mean the score is good. Lower words wrong is better. The scores themselves are in `docs/ASSESSMENT_TEMPLATE.md`.

| Assessment | Counted | Assessed | Still open or left out |
|---|---|---|---|
| Languages on the assessment sheet | 140 | 93 scored yes | 47 scored no. Arabic and Chinese still need video with sound. The other 45 still need an audio score, including Chakhar. |
| Languages the program ships | 23 | 22 have an audio score | Chakhar has no score. The available clips use traditional Mongolian script, and the MMS Mongolian model writes Cyrillic. |
| Weights on the weight matrix | 43 | 34 scored yes | 9 scored no. Eight are downloaded and not assessed. USR 2.0 Huge self-supervised is an encoder and cannot write words. |
| Papers and releases in the program | 12 | 12 | These are the sources the program uses. |
| Papers read and still usable | 19 | 19 read | None of these 19 is in the program yet. A larger Whisper confidence file and pyannote are also still open. |
| Paper groups checked and left out | 7 | 7 | Denoising, one global confidence curve, face upscaling, lip-to-speech, LLM lip-reading decoders as the default, general transcript cleanup, and typed or handwritten text that is not in the recording. |
| Face-to-text papers read on 29 December 2026 | 22 | 21 assessed | 1 was not assessed from the full text. None of these models has been run on the ClearWhisper clips. |
| Speech papers rated on 30 December 2026 | 62 | 61 rated | 1 high, 8 medium, 52 low, and 1 not rated because the full text was not assessed. None of these models has been run on the ClearWhisper clips. |
| Upscaling papers read on 30 December 2026 | 16 | 16 rated | 0 high, 9 medium, 7 low. None measures lip-reading word error. |
| Sentence-context papers read on 30 December 2026 | 21 | 21 rated | 1 high, 16 medium, 4 low. The high rating is a comparison, not a replacement. |

VSP-LLM freeze sound only is still unscored. Llama-AVSR 3B and Llama-AVSR 8B are downloaded and not scored. The step-by-step reading of a file is in `docs/PIPELINE.md`.

## What the review window looks like

The window uses a Viridis colour scheme: dark blue panels, green controls, and a Viridis spectrogram. Word confidence stays red, yellow, and green. The header order is Open file, Language, Advanced, then Help. A chosen face plays enlarged in a corner of the picture. A face near the middle stays in that corner. The small square at the bottom left is the mouth patch the lip reader gets. The rows under the picture are Combined, Sound, and Lips, with the spectrogram beneath them.

### English video and lip reading

![English close-up. The face mesh is on the speaker, the chosen face is enlarged, and the Lips row follows the spoken words.](docs/images/review-closeup.png)

This still is Wikitongues' "Sam speaking English", recorded at Wikimania 2018, used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sam_speaking_English.webm. Author: Bogreudell. The Sound row and the Lips row both read "is the fact that it contains so much knowledge."

![The same clip playing. The Lips row follows the spoken words while the face, the caption, and the playhead move together.](docs/images/review-footage.gif)

The animation is that same stretch while the file plays. The Lips row stays filled with the lip-read words.

### Spanish video and lip reading

![Spanish close-up playing. The face mesh is on the speaker, and the Lips row follows the spoken words with percentages in the high 80s and 90s.](docs/images/review-spanish-lips.gif)

This animation is Wikitongues' "Andrea speaking Spanish", recorded in New York City in 2017, used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Andrea_speaking_Spanish.webm. Author: Bogreudell. The stretch reads "Y poco a poco fui entendiendo la historia de por qué mis abuelos nos dejaron de hablar en nuestro idioma. Y por qué es importante que los jóvenes..." The Lips row stays filled with those words. Every lip percentage on this stretch is between 89% and 99%. The transcript keeps the words from the sound.

### Arabic video and lip reading

![Arabic close-up playing. The face mesh is on the speaker, and the Lips row stays filled with percentages from 48% to 93%.](docs/images/review-arabic-lips.gif)

This animation is Wikitongues' "Mahmoud speaking Iraqi Arabic", recorded in Cape Town during Wikimania 2018, used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Mahmoud_speaking_Iraqi_Arabic.webm. Author: Bogreudell. The Lips row reads "2003 مرة المشاكل صعبة كثير وكذلك قبل 2003". Every lip percentage on this stretch is between 48% and 93%. The transcript keeps the words from the sound.

### Chinese video and lip reading

![Chinese close-up playing. The face mesh is on the speaker, and the Lips row follows the spoken characters with percentages from 55% to 96%.](docs/images/review-chinese-lips.gif)

This animation is Wikitongues' "Ying speaking Henan Chinese", used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Ying_speaking_Henan_Chinese.webm. Authors: Wikitongues and Ying Li. Translation into English is off. The stretch reads "也有很多不一样的地方". The Lips row stays filled with those characters. Every lip percentage on this stretch is between 55% and 96%. The transcript keeps the words from the sound.

### Sound-only files

A sound-only file has no picture. The landscape turns with the sound while the file plays. Its ridges use the same 0–8 kHz band as the spectrogram. The Faces panel says there is no face to read, and the Lips row stays empty.

![Sound-only review window, with the landscape, the recognised words, and a green quality strip](docs/images/review-sound-landscape.png)

On this clean clip the words read "The birch canoe slid on the smooth planks. Please put the lamp beside the window. We were away a year ago." The quality strip is green, and the percentages sit in the high 80s and 90s.

![The sound-only landscape turning while the file plays](docs/images/review-sound-landscape.gif)

The animation is the same clean clip while the landscape turns.

![Sound-only review window on a poor recording, with an amber quality strip and low word percentages](docs/images/review-sound-poor.png)

On a poor recording the same landscape plays, the quality strip is amber, and the words can be wrong with percentages near zero. This picture reads "No more sheets of it on this line of arms, and being made alive."

### Russian

Translation into English is on. The English line sits under the spoken words. This file has no picture, so the Lips row stays empty. Lip reading is shown on the English, Spanish, Arabic, and Chinese footage above.

![Russian sound-only review. The landscape turns while the spoken words and the English translation play.](docs/images/review-russian.gif)

The sound-only picture is FLEURS `ru_ru` test clip `5930370575953304897.wav`, CC BY 4.0. Whisper `small` wrote: Поверхность луны состоит из камней и пыли. Верхний слой луны называется корой. The English line reads "The surface of the moon is made of rocks and dust. The top layer of the moon is called the crust." Every word percentage on this clip is between 75% and 100%.

### Chinese

Translation into English is on. This file has no picture, so the Lips row stays empty. The Chinese footage animation above shows a stretch where the Lips row stays filled.

![Chinese sound-only review. The landscape turns while the characters and the English translation play.](docs/images/review-chinese.gif)

The sound-only picture is FLEURS `cmn_hans_cn` test clip `11432051235656569325.wav`, CC BY 4.0. Whisper `small` wrote: 但鳥類還是有很多地方和恐龍相似. The English line reads "But the birds are still very much like the dinosaurs." Every character percentage on this clip is between 86% and 99%.

### Arabic

Translation into English is on. This file has no picture, so the Lips row stays empty. The Arabic footage animation above shows a stretch where the Lips row stays filled.

![Arabic sound-only review. The landscape turns while the spoken words and the English translation play.](docs/images/review-arabic.gif)

The sound-only picture is FLEURS `ar_eg` test clip `16518100455543868658.wav`, CC BY 4.0. Whisper `large-v3-turbo` wrote: يجمع الانترنت بين عناصر كل من التواصل الجماهيري والشخصي. The English line reads "The Internet brings together elements of both mass and personal communication." Every word percentage on this clip is between 93% and 100%.

The FLEURS clips are Conneau et al., FLEURS, arXiv:2205.12446, https://huggingface.co/datasets/google/fleurs. The other picture sources are listed in `docs/FOOTAGE.md`.

## Platforms

The same program is released for macOS, Linux, and Windows. Setup, the command line, the review window, and the tests are the same code. The release notes are `releases/macos.md`, `releases/linux.md`, and `releases/windows.md`.

| | macOS | Linux | Windows |
|---|---|---|---|
| Machine | Apple Silicon, macOS 15 or newer | Ubuntu 24.04 x86_64, CPU with AVX2 | Windows 10 or newer, x86_64, CPU with AVX2 |
| Python | 3.14 | 3.14 | 3.14 |
| Whisper CPU threads | The library default used for the published measurements | One thread. The default thread count, and 2 or 4 threads, changed the words from one run to the next. | The library default. The one-thread check from Linux has not been done on Windows. |
| What was checked | The measured sets in `docs/MEASUREMENTS.md` | Install, model download, the test suite, one GRID clip, sound-only files, and the seven-language FLEURS check | The release archive and the test suite, on Linux. A Windows install has not been run. |

The word-error and confidence numbers in this README were measured on the Mac. The Linux run confirmed that the same build installs and transcribes.

ClearWhisper's own code is free for personal use, private study, and unpaid research. Any commercial use needs a paid licence from the copyright holder first. The terms are in `LICENSE`.

Create the virtualenv on the machine that will run it. Copying a `.venv` from another machine does not work. `tools/setup_models.py` downloads the face model, the YuNet small-face detector, the Light-ASD speaker weights, clones Auto-AVSR at commit `182b628`, and fetches the lip-reading weights. The two fitted confidence files, `models/confidence_small.json` and `models/confidence_vsr.json`, are included.

Test clips stay out of git. How to obtain AMI, GRID, and FLEURS is in `docs/FOOTAGE.md`.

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
| `--model small` | Whisper size. `small` is the default. `large-v3-turbo` is for cleaner meeting audio. `large-v3` is for poor room-microphone audio. Confidence calibration exists for `small`. |
| `--lip-reader auto_avsr` | English visual lip reader. `usr2_huge` uses USR 2.0 Huge when those weights are installed. |
| `--av` | Read English lips with an audio-visual reader. `--av` alone uses the default audio-visual reader. `--av usr2_huge` is for clean speech with a clear face. `--av avhubert` is for heavy background babble. Off by default. |
| `--language en` | Skip language detection. Forced alignment is English-only. Lip reading runs for English, Spanish, French, Arabic, and Chinese. |
| `--lips auto\|on\|off` | `auto` lip-reads when there is no sound or more than 2 s of poor sound. |
| `--speakers` | Label who said each word and link speakers to on-screen faces. |
| `--separate` | Keep the on-screen face's voice before transcribing. Off by default. |
| `--reference` | Song, playback capture, or same-time background or atmosphere noise to cancel. |
| `--reference-kind music\|noise` | `music` for a song. `noise` for background or atmosphere noise. |
| `--formats` | Any of `txt,jsonl,quality,vtt,srt,ctm`. Default `txt,jsonl,quality`. |
| `--no-align` | Keep Whisper's own word times. |

Exit codes: 0 ok, 1 bad input, 3 nothing usable.

## Using the review window

```sh
.venv/bin/python clearwhisper_ui.py video.mp4
```

On Windows: `.venv\Scripts\python clearwhisper_ui.py video.mp4`.

The window is served on 127.0.0.1 only, with a one-time key in the address. Nothing is loaded from the Internet. **Help** in the header explains the review window, Advanced, and the command-line options.

- Click a face to choose whose lips to read. Shift-click adds another piece of the same person, or a second face.
- A small face is often missed because the tracker looks at the whole picture shrunk down. **Focus on an area** searches again inside a box around the head and shoulders. Faces under about 50 px wide are flagged.
- Pause and drag the yellow box, or the four dots, to correct the mouth patch. Then press **Read lips**.
- The language menu sits after Open file. It groups the languages, and changing it re-transcribes the open file.
- Click a word to jump there. Scroll to zoom. Space plays or pauses. The speed menu includes 1.25×. That rate is for listening. The recognizer still reads the original recording.
- **Find words** sits under the caption. Enter one word or phrase on each line. A match in the Combined words is tagged, and the percentage stays on the word. Click a match to jump there.
- **Save files** writes the transcript, the word list, and the quality file next to the video. When Find words has a list, Save files also writes the tags.

### Advanced

**Advanced** can choose Whisper `small`, `large-v3-turbo`, or `large-v3`, the English lip reader, whether lips are read together with the sound, and the spectrogram colours. Viridis is the default spectrogram. Inferno, Magma, Cividis, and Green can be chosen instead. That choice redraws the spectrogram and does not assess the file again. Hovering a control, or tapping it once, shows what that choice is for. The default stays `small`, the default visual reader, and lips with sound off. Cache a larger size with `tools/setup_models.py --whisper large-v3` or `--whisper large-v3-turbo`. Fetch the audio-visual weights with `tools/setup_models.py --av`.

**Advanced** sets one assessment length: whole file, 15, 30, 60, or 120 seconds. Whole file waits until the assessment finishes. A shorter length finishes that stretch of sound, English, faces, and lips, shows those results, then continues with the next stretch. The file can be played while later stretches run. The same dialog can turn sound transcription, face finding, lip reading, or translation into English off. Lip reading needs faces, so turning faces off also turns lip reading off. Translation needs the sound transcript, so turning sound off also turns translation off. English is written from the sound words after that stretch is transcribed, and before faces and lips. The transcript stays in the spoken language. With lip reading off, faces are still found, and **Read lips** can read the picked face later. **Use these settings** saves the choice for the next assessment. If a file is still being assessed and the choice changed, that assessment stops and starts again with the new length. **Assess this file again** runs the open file with those settings. The default is whole file, with every step on. Sound stretches overlap by 1.5 seconds so a word on the cut is not lost. Face tracking stays in time order, and a person keeps one identity across stretches.

The same dialog cancels background music or a noise reference when a second file is supplied. The recording that plays stays the original. **Use the original sound** puts the first transcript back.

![Advanced, with assessment length, the step switches, the speech and lip-reader menus, and the reference cancellation controls.](docs/images/review-advanced.png)

The picture is the English close-up with Advanced open. Assessment length is whole file. Sound, faces, lips, and translation into English are on. The speech model is `small`, the lip reader is the default visual reader, and lips with sound are off.

The top right shows a percentage while sound is transcribed, the transcript is translated into English, faces are found, and lips are read. On a video assessed as a whole file, sound and faces run together. A shorter assessment length runs those steps one stretch at a time. The playable copy appears before those assessments finish.

Sound-only files work the same way without the picture. Cover art in a sound file is ignored. Files a browser cannot play get a temporary playable copy.

## Languages

The language codes, the grouped menu, the models, and translation are in `docs/SUPPORTED_LANGUAGES.md`. The recorded scores are in `docs/ASSESSMENT_TEMPLATE.md`.

## Background music, noise, and the equalizer

A supplied song, or a same-time recording of background or atmosphere noise, can be cancelled from Advanced or with `--reference`. The reference has to be the signal that was playing. A song that is not in the recording, and a background-noise recording from another run, are left unused.

On one synthetic clip, Linux, Whisper `small`, one thread: the clean reading was 0 of 21 words wrong. An equal-level music mix was 1 of 21, and the cancelled sound was 0 of 21. The background-noise mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. Summary: `docs/checks/reference_cancel_check.txt`.

On six LibriSpeech clips mixed with real noise, a 100 Hz high-pass helped at 0 dB: words wrong went from 5.5% to 4.5%. Noise cancellation raised the word error, so denoising stays off for transcription. Tables: `docs/checks/eq_noise_check.txt` and `docs/checks/eq_noise_check_0db.txt`.

## Threads

On a whole file, sound transcription and face finding run together. A shorter assessment length runs sound, faces, and lips on one stretch before the next. Frame decode runs ahead on a worker. Mouth crops use up to 4 threads. Whisper on Linux stays on one thread so the words stay stable. Face tracking stays in frame order. Lip reading uses one model, one mouth window at a time. The longer assessment is in `docs/CHANGES.md`.

## Papers

The papers that shipped, the papers left for later, and the papers left out are in `docs/PAPERS.md`. The measured values behind those decisions are in `docs/MEASUREMENTS.md`.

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
