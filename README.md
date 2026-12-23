# ClearWhisper

Version 2026.12.22

Turns a video or a sound-only file into a transcript plus a separate per-word stream: each word with its start and end time, a calibrated likelihood that it is right, where it came from (sound, lips, or both), and optionally who said it.

- **Sound first.** Whisper (faster-whisper) transcribes the audio; word times are refined by forced alignment; a noise-aware model turns raw scores into honest percentages.
- **Lips when the sound fails.** Where the sound is missing or poor, the speaker's mouth is tracked and lip-read (Auto-AVSR), and the two sources are combined word by word.
- **Says how sure it is.** A quality file marks good / poor / no-speech / no-audio stretches, and flags places where sound and lips confidently disagree.
- **Spoken languages.** English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, North Korean, Japanese, Manipuri, Lhasa, Amdo, Kham, and Shigatse Tibetan, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha and Chakhar Mongolian, Buryat, and Kalmyk. The words come back in the language that was spoken. English lip reading uses the fitted confidence percentages. Chinese lip reading fills the Lips row and leaves the sound transcript in place. The other languages keep the recognizer's own times and its own word probability. Bishnupriya Manipuri and Zangskari are not in the menu: no continuous speech-to-text model for them could be run.

Status, measurements and decisions for every phase: `docs/PLAN.md`. Which footage and which weight files those measurements used: `docs/FOOTAGE_AND_WEIGHTS.md`. The design brief: `docs/Lip reading to text research.md`. The same paper list, with citations gathered in one place: `docs/PAPERS.md`.

## What the review window looks like

The yellow ECLECTIC DESIGNS mark sits in front of the name, with “by ECLECTIC DESIGNS Inc.” under it. The language menu is beside Open file. A chosen face plays enlarged in the corner on the same side of the picture. The small square at the bottom left is the mouth patch the lip reader gets. The rows under the picture are Combined, Sound, and Lips, with the spectrogram beneath them. These pictures were taken from the current window.

![English close-up. The language menu says English, the chosen face is enlarged, and the lips have been read.](docs/images/review-closeup.png)

![A Chinese speaker. The language menu says Chinese, the Sound row keeps the words from the sound, and the Lips row shows the Chinese lip reading.](docs/images/review-chinese-lips.png)

The Chinese picture is Wikitongues' "Tao speaking Yunnan Mandarin", used under CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Tao_speaking_Yunnan_Mandarin_with_Thai_and_Taiwanese_accent.webm. The meeting picture is AMI meeting IS1006a, CC BY 4.0. The Chinese lip words are often wrong, and the transcript keeps the words from the sound.

A sound-only file has no picture. The landscape turns with the sound while the file plays. Its ridges use the same 0–8 kHz band as the spectrogram under the words: low frequencies at one side of a ridge, 8 kHz at the other. On a clean spoken clip the words sit under the landscape and the quality strip is green.

![The sound-only landscape turning while a clean spoken file plays](docs/images/review-sound-landscape.gif)

![Sound-only review window, with the landscape, the recognised words, and a green quality strip](docs/images/review-sound-landscape.png)

On a poor sound file the same landscape plays, the quality strip is amber, and the words can be wrong with percentages near zero.

![Sound-only review window on a poor recording, with an amber quality strip and low word percentages](docs/images/review-sound-poor.png)

## A note on ChatGPT Astra

The standing ovation is for a model that read the bibliography.

People drop a meeting into ChatGPT Astra and gasp because the reply mentions tone, overlap, and "the visual stream," as if GPT-6.3 spent the night in the lab. What comes back is the reading list. AV-HuBERT's −5 dB table. Whisper-Flamingo shrugging on clean speech. A sentence about lips helping when the room microphone falls apart. The tables below already have those papers, including the awkward rows a launch post skips. On these clips, lips alone beat the fusion at −5 dB, 70.0% against 86.2%. MetricGAN+ took a 36.8% room-mic error and ran it up to 88.5%. Auto-AVSR's authors report 20.3% on LRS3, and the same model hit 139% on AMI.

The LLM is likely just referencing the data from these papers. The part people are paying a subscription to be impressed by already runs with the network switched off. Same words, same timings, same percentage saying the word is probably wrong, and the video stays on the machine. Astra can keep the applause. The transcript does not need a data center, a usage cap, or a paragraph that sounds like it did the experiment, to recite a paper from 2022.

## What is in this repository

The program, the tests, the research notes, and a release note for macOS, a release note for Linux, and a release note for Windows. The virtualenv, the footage, and the model weights stay on the machine that ran the measurements.

ClearWhisper's own code is free for personal use, private study, and unpaid research. Any commercial use needs a paid licence from the copyright holder first. The terms are in `LICENSE`.

Create the virtualenv on the machine that will run it. Copying a `.venv` from another machine does not work. `tools/setup_models.py` downloads the face model, the Light-ASD speaker weights, clones Auto-AVSR at commit `182b628`, and fetches the lip-reading weights. Whisper, wav2vec2, and the speaker model are cached from Hugging Face on first use. The two fitted confidence files, `models/confidence_small.json` and `models/confidence_vsr.json`, are included.

Test clips stay out of git. AMI is CC BY 4.0 and GRID is research use. How to obtain and import them is in `docs/DATA_SOURCES.md`. Which clips were scored, and which were only for the review window, is in `docs/FOOTAGE_AND_WEIGHTS.md`. Public G20 sessions with a distant microphone, a close-up with poor sound, or a close-up with no speech are listed in `docs/G20_CONFERENCES.md`. World Economic Forum panels and European Central Bank press conferences are in `docs/WEF_ECB.md`.

ClearWhisper runs on Apple Silicon with macOS 15 or newer, on Linux x86_64, and on Windows x86_64. Python 3.14 is the version used on all three. The pinned wheels need a CPU with AVX2. The Mac and the Linux machine were used for the checks below. A Windows install has not been run yet. The Windows notes are in `releases/windows.md`.

## Platforms

The same program is released for macOS, Linux, and Windows. Setup, the command line, the review window, and the tests are the same code. The release notes for each machine are `releases/macos.md`, `releases/linux.md`, and `releases/windows.md`.

| | macOS | Linux | Windows |
|---|---|---|---|
| Machine | Apple Silicon, macOS 15 or newer | Ubuntu 24.04 x86_64, CPU with AVX2 | Windows 10 or newer, x86_64, CPU with AVX2 |
| Python | 3.14 | 3.14 | 3.14 |
| Speech for the synthetic test tools | macOS `say` | `espeak-ng` | `espeak-ng`, if it is installed |
| What was checked | The measured sets in `docs/PLAN.md` and `docs/FOOTAGE_AND_WEIGHTS.md` | Install, model download, the test suite, one GRID clip with lips on, sound-only WAV and MP3 files, and the seven-language FLEURS check | The release archive and the test suite, on Linux. A Windows install has not been run. |
| Whisper CPU threads | The library default. This is the setting the published measurements used. | One thread. On the Linux machine used here, the default thread count changed the words from one run of the same file to the next. | The library default. The one-thread check from Linux has not been done on Windows. |
| Release archive | `tools/make_release.py --platform macos` | `tools/make_release.py --platform linux` | `tools/make_release.py --platform windows` |
| Release notes | `releases/macos.md` | `releases/linux.md` | `releases/windows.md` |

The word-error and confidence numbers in this README were measured on the Mac. The Linux run confirmed that the same build installs and transcribes. It is not a second measurement of those percentages. Synthetic clips made on Linux use different voices from the Mac clips, so those two sets are not scored against each other.

## What was added after the Mac measurements

These pieces are in the program now. They are the same code on macOS, Linux, and Windows.

- **Linux.** The command line, the review window, model setup, and the tests run on Ubuntu 24.04 x86_64 with Python 3.14. Setup is in the Linux section below and in `releases/linux.md`.
- **Windows.** The same program is released for Windows 10 or newer, x86_64, with Python 3.14. Setup is in the Windows section below and in `releases/windows.md`. A Windows install has not been run yet.
- **Sound-only files.** `clearwhisper.py` and the review window open WAV, MP3, and the other sound formats FFmpeg can decode. There is no picture and no lip reading. The quality file still marks `audio_good`, `audio_poor`, `no_speech`, and `no_audio`. A clean spoken clip can come back with the words and a good-sound mark. A poor clip can come back with the wrong words, low percentages, and a poor-sound mark.
- **Review window for a sound file.** Where the picture would be, a blue and orange landscape follows the sound and turns while the file plays. The ridges cover 0–8 kHz, the same band as the spectrogram. The Faces panel says the file has sound only.
- **Spoken languages.** The review window has a language menu beside Open file. The original seven scores are in the Language packs section below. The languages added after that are listed under Supported languages.
- **Release archives.** `tools/make_release.py` writes one source archive for macOS, one for Linux, and one for Windows. The program inside is the same. The archive name and `BUILD.txt` say which machine the archive is for. The command runs on macOS, Linux, or Windows.
- **Background music and a noise reference.** Advanced in the review window, and `--reference` on the command line, cancel a song or a same-time HVAC recording when that second file is supplied. The score is in Background music and a noise reference below.
- **Text that is written, not spoken.** Papers on reading a keyboard and on reading a page written with a pen or pencil were read and left out of this version. Visible printed or handwritten text is the only part worth a later version. Recovering keystrokes from sound, from the hands, or from a laser is not. The write-up is `docs/reports/Text from keyboards and handwritten pages.md`.

## Equalizer and background noise

Six LibriSpeech clips, one speaker each, were mixed with real recordings: street traffic, a public square, a car, a bus, a metro, a kitchen, a washing machine, an office, a station, a cafeteria, a table fan, and an air-conditioner hum. The check ran on Linux with Whisper `small` and one CPU thread. Words wrong is the transcript score. SI-SDR compares the treated audio with the clean speech, and a higher number is closer to that clean clip. Full tables: `docs/eq_noise_check.txt` at 5 dB and `docs/eq_noise_check_0db.txt` at 0 dB.

At 5 dB the noise was in the recording and the words mostly held. Clean speech was 2.3% words wrong. The untouched mixes were 2.6%. A 100 Hz high-pass stayed at 2.6% and raised SI-SDR from 5.00 dB to 11.43 dB. A 4 dB lift from 1 to 4 kHz scored 2.8%. A cut above 6 kHz scored 3.2%. The three together scored 3.0%.

At 0 dB the noise did interfere, and the damage was uneven. The untouched mixes were 5.5% words wrong. The air-conditioner hum was 23.3%, street traffic 8.5%, and the station 5.4%. The car, the metro, the office, the fan, and the public square stayed between 2.3% and 3.1%.

The high-pass was the treatment that helped both scores at 0 dB. Words wrong went from 5.5% to 4.5%, and SI-SDR from 0.00 dB to 7.86 dB. Street traffic went from 8.5% to 3.1%. The hum went from 23.3% to 15.5%. The cafeteria went from 4.7% to 6.2%, and the kitchen from 3.9% to 4.7%. On the fan and the hum, SI-SDR barely moved, because those sounds sit in the speech band. The speech-band lift scored 5.9%. The high cut scored 5.4%. The three together scored 5.2%.

Noise cancellation raised the word error. At 0 dB, noisereduce scored 11.8% and MetricGAN+ scored 13.6%. Keeping 30% of the original left those at 5.7% and 7.5%. MetricGAN+ did raise SI-SDR, from 0.00 dB to 4.44 dB, and the mix to 5.03 dB. On the hum, the noisereduce mix raised SI-SDR from 0.00 dB to 3.30 dB and left the words at 24.0%. A closer waveform and a better transcript are separate results.

The high-pass stays out of the default transcription path. The gain is on these six clips, and two of the noises moved the other way. Denoising stays off for transcription. `cwlib/enhance.py` remains available for listening. The recordings stay out of git. Sources and licences are in `docs/DATA_SOURCES.md`. The command is `tools/eval_eq_noise.py`.

Speech with music playing was not in that check. A later check cancels a known song or a same-time HVAC recording when that second file is supplied. The papers for separating speech from background music when only the mixture is present stay on the still-usable list below.

## Background music and a noise reference

The review window has an **Advanced** button. It stays off until a file with sound is open. Advanced asks whether to cancel background music or a noise reference, then asks for the second file.

- **Background music.** Choose the song, or a recording of what the speaker played.
- **Noise reference.** Choose a recording of the HVAC or central air made at the same time, from a microphone near the vent.

ClearWhisper lines that file up with the recording, estimates the room path, and subtracts the matched sound. The file you play stays the original recording. The spectrogram and the words are read again from the cancelled sound. **Use the original sound** puts the first transcript back.

A reference that does not line up is left unused, and the original sound is kept. A song that is not in the recording does not lock. An HVAC recording from another run can share a hum and still fail the lock, because the check also compares the sharper waveform. A library clip of central air from another hour is not a usable reference.

The command line takes the same second file:

```sh
.venv/bin/python clearwhisper.py talk.wav --language en --lips off --reference song.wav --reference-kind music
.venv/bin/python clearwhisper.py talk.wav --language en --lips off --reference vent.wav --reference-kind noise
.venv/bin/python clearwhisper_ui.py talk.wav --reference song.wav --reference-kind music
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

One synthetic clip was scored on Linux with Whisper `small` and one CPU thread. The clean reading was 0 of 21 words wrong on each of three runs. At equal level, the music mix was 1 of 21 and the cancelled sound was 0 of 21. The HVAC mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. With the music or the HVAC louder than the speech, each mix was 4 of 21 and each cancelled sound was 0 of 21. Summary: `docs/reference_cancel_check.txt`. This is one synthetic clip. It is not a score on a real room recording.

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

The review window menu groups the languages: the ones already on the shipped model, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages. It also has **Detect automatically**. Automatic detection uses the shipped Whisper model, so it will not choose Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Pick those languages in the menu. The command line detects the language when `--language` is left off. Lip reading runs for English and Chinese. Read lips stays off for every other language. Chinese lip words go in the Lips row. The transcript keeps the words from the sound, because the Chinese lip reader is often wrong on ordinary footage. The fitted confidence file was trained on English clips, so a run in another language keeps the recognizer's own word probability and prints a note that the English scores are not used. Word times for those languages stay the recognizer's own times. The English forced aligner does not run.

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

These percentages are the FLEURS read-speech check. The AMI meeting numbers are in Limits, further down. FLEURS is read speech, one speaker, short sentences. Hindi on this model is not ready to sell as a pack. Arabic needs a closer look before it is sold. The other Indian languages were not scored here. FLEURS has no Indian English test split, so Indian English was not scored.

```sh
.venv/bin/python clearwhisper.py talk.wav --language es --lips off
.venv/bin/python clearwhisper_ui.py talk.wav --language hi
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

Use one of the codes in the table above. In the review window the language menu sits beside Open file. Changing it re-transcribes the file that is already open. `--language` still sets the menu when the window starts. The FLEURS files stay in `data/raw/` and stay out of git. Source, licence, and citation are in `docs/DATA_SOURCES.md`. The command is `tools/eval_language.py --all`. The first French check is `tools/eval_french.py`. The seven-language scores above are that FLEURS check. Korean, Japanese, and the other added languages were not part of that 40-sentence table.

## Release archives

Build them from a git checkout, on macOS, Linux, or Windows. The archives land in `releases/dist/`, which stays out of git. On Windows the interpreter is `.venv\Scripts\python`.

On macOS and Linux:

```sh
.venv/bin/python tools/make_release.py --platform macos
.venv/bin/python tools/make_release.py --platform linux
.venv/bin/python tools/make_release.py --platform windows
.venv/bin/python tools/make_release.py --platform all
```

On Windows:

```bat
.venv\Scripts\python tools\make_release.py --platform windows
.venv\Scripts\python tools\make_release.py --platform all
```

Each archive is named `clearwhisper-<platform>-<commit>.tar.gz`. It contains the program, the tests, the notes, and the two fitted confidence files. It does not contain the virtualenv, the footage, or the downloaded weights. Unpack it and follow `BUILD.txt`, which points at `releases/macos.md`, `releases/linux.md`, or `releases/windows.md`. Windows 10 and later can unpack the archive with `tar`.

## Papers

Three tables. **In the program** is running code. **Still usable** was read and left for a later version. **Left out** was checked and should stay out. **Value** is one percentage for that decision. *On these clips* comes from `docs/PLAN.md` or `docs/reports/`. *The paper's number* was published by the authors and is quoted from the notes. Citations in one place: `docs/PAPERS.md`.

### In the program

| Paper | What shipped | Value | Why |
|---|---|---|---|
| Radford et al., Whisper, 2022. [2212.04356](https://arxiv.org/abs/2212.04356) | faster-whisper, size `small` | On these clips: 24.9% of words wrong with close mics (92.5% of the words it printed were right), 38.9% with the room mic (87.4%). | Sound to text. Every measured word-error number uses this size. |
| Bain et al., WhisperX, Interspeech 2023. [2303.00747](https://arxiv.org/abs/2303.00747) | English words re-timed in `cwlib/align.py` | On these clips: AMI word starts within 0.1 s of the reference went from 68% to 90%. The first word of a clip went from 7% to 88%. Word ends went from 67% to 77%. | Whisper pinned the first word of a chunk about 0.4 s early. |
| Baevski et al., wav2vec 2.0, NeurIPS 2020. [2006.11477](https://arxiv.org/abs/2006.11477) | Checkpoint `facebook/wav2vec2-base-960h` | The acoustic model inside the timing result above. English only. | Other languages keep Whisper's own times. |
| Graves et al., CTC, ICML 2006 | The Viterbi step for sound and for lips | The same timing step, also used for lips. On these clips, GRID lip-word starts within 0.1 s were 94% and 89% for the two talkers. | The timing algorithm. The code follows the torchaudio tutorial. |
| Silero VAD, bundled with faster-whisper | Speech regions, and the speech share in the quality gate | On these clips: clean synthetic speech was marked good 95% of the time, and babble at −5 dB was marked poor 95% of the time. In AMI stretches marked good, 94% of close-mic words were right. | Already shipped inside the Whisper package. |
| Ma et al., Auto-AVSR, ICASSP 2023. [2303.14307](https://arxiv.org/abs/2303.14307) | Lip reading when sound is missing or poor for more than about 2 s | The paper's number: 20.3% of words wrong on LRS3. On these clips: 66% and 76% on GRID (33% and 29% of the lip words were right), 139% on AMI (21% of the lip words were right). Calibrated lip confidence error was 0.013 overall. | A fallback. The fitted percentage stays low, so a lip word does not pass for a sure word. |
| Desplanques et al., ECAPA-TDNN, Interspeech 2020. [2005.07143](https://arxiv.org/abs/2005.07143) | Speaker labels via SpeechBrain | On these clips: 91.7% of words got the right speaker, against 66.6% if every word is called one speaker. The speaker count was right on 76% of 21 held-out AMI clips. | No Hugging Face account and no extra model terms. |
| Liao et al., Light-ASD, CVPR 2023 | With `--speakers`, which on-screen face belongs to each voice | The paper's number: 94.1% mAP on AVA-ActiveSpeaker. On these clips, telling talking frames from silent frames: GRID 15 clips, mouth-opening 0.84 AUC and Light-ASD 0.99; AMI close mic 12 clips, 0.56 and 0.82. Report: `docs/asd_check.txt`. | The mouth-opening rule stays as the fallback when the weights are missing. |
| Gao and Grauman, VisualVoice, CVPR 2021. [2101.03149](https://arxiv.org/abs/2101.03149) | `--separate` keeps the on-screen voice before Whisper | On these clips: 8 GRID mixtures, word error 0.62 mixed and 0.35 after separation. 4 AMI room-mic clips, 0.53 and 0.56 against the full meeting transcript. Report: `docs/separation_check.txt`. | Off by default. The weights are CC BY-NC. |
| Platt, 1999, then a 10-feature logistic fitted here | `models/confidence_small.json`, `models/confidence_vsr.json` | On these clips: AMI confidence error fell from 0.066 to 0.017 on close mics and from 0.065 to 0.017 on the room mic. One global curve made −5 dB babble worse, 0.254 to 0.411. The 10-feature model brought that case to 0.075. | One curve is honest on clean speech and dishonest in heavy noise. |
| Hu and Ramanan, Finding Tiny Faces, CVPR 2017, with Cheng et al. and Kumar et al. [1907.13255](https://arxiv.org/abs/1907.13255) | The review window crops a region and leaves the picture at its own size | On these clips: cropping a two-person side view raised tracking from 0% and 5% of frames to 56% and 48%. Enlarging the frame left it near 0–5%. A tracked 28 px face still had 141% word error; the same speaker at about 70 px had 67%. The paper's number: surroundings improved small-face detection by 18.9 points. | Cropping changes how large the face is inside the detector's fixed window. Enlarging the whole frame does not. |
| Carletta et al., AMI, 2005. Cooke et al., GRID, 2006. IEEE Harvard sentences, 1969 | The three test sets | The sets behind the percentages above: 42 AMI clips, 80 GRID clips, and 40 synthetic sentences at known noise levels. | Meetings, front-facing lab sentences, and synthetic speech. Write-up: `docs/FOOTAGE_AND_WEIGHTS.md`. |
| Ichikawa and Nishimura, Interspeech 2005. Pichevar, Wung, Giacobello, and Atkins, 2014. [1405.1379](https://arxiv.org/abs/1405.1379) | Advanced, and `--reference`, cancel a song or a same-time HVAC recording when that second file is supplied | The papers' numbers. Ichikawa and Nishimura, with the car radio or CD as the reference: digit word error with music was 9.8% after spectral subtraction, 2.4% after a conventional echo canceller, and 1.2% with their method. Without music it was 0.8%. On one synthetic clip here, an equal-level music mix was 1 of 21 words wrong and the cancelled sound was 0 of 21. A same-time HVAC mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. Summary: `docs/reference_cancel_check.txt`. | The reference has to be the signal that was playing. A song that is not in the recording, and an HVAC recording from another run, are left unused. |

Per-word lip timestamps and a calibrated lip confidence were written here. No open lip-reading repository that was found supplies both.

### Still usable

Weights for these were not downloaded.

| Paper | What it would add | Value | Why it is not in yet |
|---|---|---|---|
| Shi, Hsu, and Mohamed, noise-robust AV-HuBERT, 2022. [2201.01763](https://arxiv.org/abs/2201.01763). Whisper-Flamingo, 2024. [2406.10082](https://arxiv.org/abs/2406.10082). mWhisper-Flamingo. [2502.01547](https://arxiv.org/abs/2502.01547) | One model that hears and sees | The papers' numbers. Shi et al., as copied into the notes, record the visual stream cutting an averaged audio-only error from 25.8% to 5.8% (the notes do not list the SNRs in that average), and 8.3% at 0 dB babble with 30 hours labelled. Whisper-Flamingo's table shows AV-HuBERT at 62.3% to 13.4% at −5 dB babble, and their own model at 71.1% to 28.0% at −5 dB and 12.3% to 6.3% at 0 dB. On clean LRS3 their audio result is 0.68% and the audio-visual result is 0.76%. mWhisper-Flamingo's per-language noisy table was not copied into the notes. On these clips, stretch fusion went from 78.3% to 62.9% on GRID at 0 dB. At −5 dB, lips alone (70.0%) beat the fusion (86.2%). AMI stayed at 22.6% on close mics and moved from 36.8% to 36.7% on the room mic. | Needs a GPU-class machine. The published models have no timestamps and no calibrated confidence. AV-HuBERT also needs Meta's licence agreement. |
| Ephrat et al., Looking to Listen, SIGGRAPH 2018. [1804.03619](https://arxiv.org/abs/1804.03619) | Pull one voice out of a mixture, then run Whisper | No official weights were released. VisualVoice, which does publish weights, is in the program as `--separate`. | Nothing to run. |
| Fiscus, ROVER, ASRU 1997. IBM stream confidence. Zeiler et al., ICASSP 2016 | Vote word by word between sound and lips | On these clips a first word-by-word mix barely moved −5 dB babble, 110% to 102%. Choosing one source for a whole stretch did more: GRID at 0 dB went from 78.3% to 62.9%. Alternate words are now kept beside the transcript: 40 of 269 wrong words had the right word in those alternates (`docs/nbest_check.txt`). | Voting between the alternates has not been fitted. The stretch choice already shipped. |
| HyPoradise. [2309.15701](https://arxiv.org/abs/2309.15701). LipGER. [2406.04432](https://arxiv.org/abs/2406.04432). Read My Lips. [2611.33117](https://arxiv.org/abs/2611.33117). Naderi et al., 2024. [2407.21414](https://arxiv.org/abs/2407.21414) | Fill a missing word from sentence context | On these clips, 15% of 269 wrong words had the right word in the Whisper or lip alternates (`docs/nbest_check.txt`). A both-sources suggestion fired 3 times in 18 clips, too few to fit a confidence model (`docs/nbest_choice.txt`). The papers' numbers: when the top guess was wrong, the right token sat in the second guess 34% of the time. An in-domain HyPoradise reranker moved WSJ from 4.5% to 4.3% and LRS2 from 10.1% to 9.6%. LipGER took noisy LRS3 from 30.9% to 20.2% with text alone and to 16.1% with lips. | The transcript word stays. A suggestion is stored beside it until a calibrator can be fitted. The sentence corrector itself is not in the program. Write-up: `docs/reports/Sentence context for missing words.md`. |
| Radford et al., larger Whisper (`medium`, `large-v3`) | The same transcriber, a bigger checkpoint | No score. `medium` and `large-v3-turbo` were downloaded and left uncompared. | Each size needs its own confidence file. |
| pyannote diarisation | Speakers who talk over each other | The model's published number: community-1 diarisation error is 17.0% against 18.8% for version 3.1 on AMI headset audio, and 19.9% against 22.7% on the AMI single distant microphone. On these clips the face link still needs a face on screen. One test clip had a face in 8% of frames. | Needs a Hugging Face account and accepted model terms. |
| Li et al., TrOCR, AAAI 2023. [2109.10282](https://arxiv.org/abs/2109.10282). Lee, Chung, and Lee, GNHK, ICDAR 2021. ICDAR 2021 video text. [2107.11919](https://arxiv.org/abs/2107.11919). PP-OCRv5 | Read printed or handwritten text that is visible in the picture | The papers' numbers. TrOCR character error on scanned IAM lines: 2.89% large. GNHK whole-word accuracy on cropped handwritten words: 50.2%. Video text tracking and reading mostly stays below 0.55 F-score. PP-OCRv5 lists 85.25% line accuracy on printed text. | Not in this version. A page in a video frame still has to be found and cut into lines. Faint pencil is harder to see than ink. Write-up: `docs/reports/Text from keyboards and handwritten pages.md`. |
| Woo, Mimura, Yoshii, and Kawahara, 2020. [2008.12048](https://arxiv.org/abs/2008.12048). Bai et al., JRSV, 2024. [2404.11275](https://arxiv.org/abs/2404.11275) | Separate speech from background music when only the mixed microphone track is present | The papers' numbers. Woo et al., Japanese animation speech mixed with music: a clean recognizer scored 73.0% word error, a recognizer trained on the mixtures scored 22.2%, and joint separation plus recognition scored 15.5%. JRSV cut character error by 41% for speech and 57% for singing, against the best cascade system. No score on these clips. | Not run here. The earlier denoising tests raised Whisper's word error, so a music separator needs the same transcript score before it belongs in the program. |

### Left out

| Paper | What was done | Value | Why it stays out |
|---|---|---|---|
| Fu et al., MetricGAN+, Interspeech 2021, and noisereduce | Both were run in front of Whisper, including a mix that kept 30% of the original | On these clips, AMI room-mic word error went from 36.8% to 46.9% with noisereduce and to 88.5% with MetricGAN+. Keeping 30% of the original left those at 37.5% and 50.5%. Babble at 0 dB was the one gain, 23.3% to 20.8% with the mix. The other four groups got worse, including clean synthetic speech, from 2.5% to between 3.5% and 5.3%. A later Linux check on real city, vehicle, fan, and hum noise moved the same way: at 0 dB the untouched mixes were 5.5% words wrong, noisereduce 11.8%, and MetricGAN+ 13.6%. | Denoising stays off for transcription. `cwlib/enhance.py` remains for listening. |
| DeepFilterNet. [2110.05588](https://arxiv.org/abs/2110.05588), [2305.08227](https://arxiv.org/abs/2305.08227). A 2025 study, [2512.17562](https://arxiv.org/abs/2512.17562) | The preferred denoiser would not build on the development Mac | The 2025 study's number: enhancement raised semantic word error in all 40 setups, by 1.1 to 46.6 points. The local runs in the row above moved the same way. | It never produced a transcript here, and the denoisers that did run raised the error. |
| One global confidence curve. [2509.07195](https://arxiv.org/abs/2509.07195). Laptev and Ginsburg. [2212.08703](https://arxiv.org/abs/2212.08703). Adopting Whisper for Confidence Estimation. [2502.13446](https://arxiv.org/abs/2502.13446) | Platt's single curve was tried | On these clips the single curve raised −5 dB babble confidence error from 0.254 to 0.411. Laptev and Ginsburg, and the 2025 Whisper confidence paper, were read only, so they have no score on these clips. | Heavy noise got worse, which is why the 10-feature model shipped. |
| Learned face upscalers, including Real-ESRGAN | The frame was enlarged on an AMI side camera. No learned upscaler was run | On these clips, enlarging left tracking at about 0–5% of frames. In the face-recognition papers, a separate upscaler lowered accuracy: Cheng et al. from 32.1% to 26.0–29.4%, Kumar et al. from 34.7% to 11.8% with SRGAN and to 26.2% with ESRGAN. Training the upscaler together with the recogniser, which was not tried here, went from 32.1% to 36.1%. MambaIRv2's 0.73 dB gain (33.19 against 32.46) is an image-closeness score. | The review window crops. Write-up: `docs/reports/Upscaling faces before lip reading.md`. |
| LipVoicer. [2306.03258](https://arxiv.org/abs/2306.03258) | Read | The paper's number: speech it synthesized transcribed at 33.2% word error on LRS3, against 19.1% for the lip reader it was built on. | Lips go straight to text. |
| VSP-LLM, Llama-AVSR, FLARE, USR. Jain and Harte, From Hype to Insight. [2509.14880](https://arxiv.org/abs/2509.14880) | Read. Weights were not downloaded | The notes' numbers: VSP-LLM moved WildVSR from 51.7% to 51.6%. Llama-AVSR on clean LRS3 is 0.79% audio and 0.77% audio-visual. In-the-wild lip reading in the notes sits around 34–80%. | Too large for the gain on ordinary footage. Auto-AVSR remains the lip reader. |
| A general text-only cleanup of the whole transcript | Read | The papers' numbers. CantoASR text-only correctors raised the error from 15.6% to 27.3% with GPT-4o, 55.8% with Llama, and 59.0% with Gemini. Hindi zero-shot GPT-4o-mini went from 18.02% to 25.14%. A fine-tuned mT5 on the same Hindi set went from 18.02% to 16.17%. | A cleanup of the whole transcript changes words that were already right. The selective correctors in the table above stay open. |
| Agarwal, Farid, Fried, and Agrawala, CVPRW 2020. Boháček and Farid, CVPRW 2024. Adversarial Attacks Against LipNet, IEEE SPW 2020 | A 60-second sound-versus-lips score shipped. The phoneme-viseme detectors did not | On these clips, per-word flags fired 113 times on genuine AMI meetings. The 60-second score flagged 5% of genuine clips and caught 70% of close-mic swaps and 65% of room-mic swaps. | A determined attack can still fool the transcript. |
| Zhang et al., keystroke sound, ACSAC 2019. Yang et al., video keystrokes, USENIX Security 2023. Du et al., WordRecorder, 2018. Schrapel and Stadler, Pentelligence, CHI 2018. Kamkar, Keytap3, DEF CON 32. Wang et al., GAZEploit, CCS 2024 | Recover typed or written words when the text is not in the recording | The papers' numbers. Close keyboard sound: 7.41% character error for a known typist. A camera on the hands at about 0.8 m: 6.0% word error. A smartwatch on the writing wrist: 81% word accuracy for a trained writer. | The meeting cameras here are on faces, and the sound is speech. A special pen, a wrist microphone, a laser, or a VR avatar is a different recording. |

## Setup (Python 3.14)

The pinned wheels need a CPU with AVX2. Create the virtualenv on the machine that will run ClearWhisper.

### Linux (x86_64)

Ubuntu 24.04 example. The default Ubuntu packages stop at Python 3.12, so Python 3.14 comes from the deadsnakes archive. Also install FFmpeg and the libraries OpenCV and MediaPipe load at runtime. `espeak-ng` is only needed for `tools/make_synthetic_testset.py` and `tools/make_noisy_grid.py`.

```sh
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.14 python3.14-venv ffmpeg espeak-ng libegl1 libgl1 libglib2.0-0 libsndfile1
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/setup_models.py        # face model, Light-ASD, and lip-reading model (~1 GB); --no-lips to skip
```

On Linux the synthetic test-set tools call `espeak-ng` (or `espeak` if that is what is installed). Voice names and the audio they produce differ from macOS `say`, so those clips are for Linux runs, not for matching Mac transcripts.

### Windows (x86_64)

Windows 10 or newer. Install Python 3.14 and Git for Windows. CTranslate2 also needs the Visual C++ runtime. `espeak-ng` is only needed for the synthetic test tools. This install has not been run on a Windows machine yet.

```bat
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tools\setup_models.py
```

### Apple Silicon, macOS 15 or newer

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/setup_models.py        # face model, Light-ASD, and lip-reading model (~1 GB); --no-lips to skip
```

`setup_models.py` also caches Whisper, the alignment model and the voiceprint model. After that ClearWhisper needs **no Internet access**: it runs offline by default (tested with all network access blocked; same output, same speed). To move it to an air-gapped machine, copy the project folder (with `.venv` and `models/`) and the Hugging Face cache. That cache is `~/.cache/huggingface` on macOS and Linux, and `%USERPROFILE%\.cache\huggingface` on Windows. If a model is missing it stops with exit code 2 and says so; `--online` lets it download instead. Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, and Kalmyk each download their own model on that first `--online` run.

## Usage

On macOS and Linux:

```sh
.venv/bin/python clearwhisper.py video.mp4 --language en
.venv/bin/python clearwhisper.py video.mp4 --language en --speakers --formats txt,jsonl,quality,vtt,srt,ctm
.venv/bin/python clearwhisper.py talk.wav --language en --lips off
.venv/bin/python clearwhisper.py silent.mp4                 # no sound track: lip reading only
```

On Windows:

```bat
.venv\Scripts\python clearwhisper.py video.mp4 --language en
.venv\Scripts\python clearwhisper.py video.mp4 --language en --speakers --formats txt,jsonl,quality,vtt,srt,ctm
.venv\Scripts\python clearwhisper.py talk.wav --language en --lips off
.venv\Scripts\python clearwhisper.py silent.mp4
```

Options:

| Option | Meaning |
|---|---|
| `--model small` | Whisper size (tiny / base / small / medium / large-v3). Confidence calibration exists for `small`; other sizes fall back to raw scores until refitted. |
| `--language en` | Skip language detection. Forced alignment is English-only. Lip reading runs for English and Chinese. Other languages keep Whisper's own word times and Whisper's own word probability. |
| `--lips auto\|on\|off` | `auto` (default): lip-read when there is no sound or > 2 s of poor sound. `on`: always (enables mismatch checks). |
| `--speakers` | Label who said each word (S1, S2, …) and link speakers to on-screen faces. The face link uses Light-ASD when its weights are present. |
| `--separate` | Keep the on-screen face's voice and reduce other sound before transcribing. Off by default. |
| `--reference` | Song, playback capture, or same-time HVAC recording to cancel out of the sound. |
| `--reference-kind music\|noise` | `music` for a song or playback capture. `noise` for HVAC or central air. |
| `--formats` | Any of `txt,jsonl,quality,vtt,srt,ctm` (default `txt,jsonl,quality`). |
| `--no-align` | Keep Whisper's own word times. |

Exit codes: 0 ok, 1 bad input, 3 nothing usable (no sound track and no readable face).

## Review window

On macOS and Linux:

```sh
.venv/bin/python clearwhisper_ui.py video.mp4        # or no file: use Open file… in the window
```

On Windows:

```bat
.venv\Scripts\python clearwhisper_ui.py video.mp4
```

Opens in your browser (served on 127.0.0.1 only, with a one-time key in the address; nothing is loaded from the Internet).

The pictures and the landscape animation are at the top of this page.

- **Picture**: the video with the face mesh drawn on every tracked face. Click a face (or its entry in the Faces list) to choose whose lips to read; shift-click adds another piece of the same person when the tracker split them, or a second face. Each chosen face plays enlarged in the corner on the same side of the picture: a face on the left is shown at the top left, a face on the right at the top right, and both corners are used when two chosen faces sit on opposite sides. `+ Add a face by hand` is for a face the tracker missed.
- **Small or distant faces**: the tracker looks at the whole picture shrunk to a small size, so a face that is a small part of the frame is often missed. Press `Focus on an area` and drag a box around the head and shoulders: faces are searched for again inside that box (on a two-person meeting shot this took one face from found in 0% of frames to 56%). Faces under about 50 px wide are flagged, because lip reading rarely works at that size however well the face is tracked. Enlarging the picture does not help; see `docs/reports/Upscaling faces before lip reading.md`.
- **Correcting the mouth patch**: pause and drag the yellow box, or the four dots (eyes, nose, mouth). The small square at the bottom left shows exactly what the lip reader gets for that frame. A correction carries linearly to the next one and fades out one second beyond the outermost ones. Then press **Read lips**.
- **Words above the spectrogram**: three rows (Combined, Sound, Lips), each word a box from its start to its end time with its percentage, coloured red to green by how likely it is right. The bar on a Combined word shows where it came from (sound, lips, both agree). Click a word to jump there; scroll to zoom, shift-scroll or sideways-scroll to pan.
- **Quality** strip: green good sound, amber poor sound, grey no speech; a red outline marks stretches where sound and lips disagree.
- **Save files** writes `video.txt`, `video.words.jsonl` and `video.quality.jsonl` next to the video (it asks before replacing files it didn't write).

Sound-only files work the same way without the picture: WAV, MP3, M4A/AAC, FLAC, OGG, Opus, AIFF, CAF, Apple Lossless and anything else the bundled FFmpeg can decode (both here and in `clearwhisper.py`). Cover art embedded in a sound file is ignored. The Faces panel says the file has sound only, and Read lips stays unused. Where the picture would be, a glowing blue and orange landscape follows the sound and turns while the file plays. The ridges use the same 0–8 kHz band as the spectrogram. The quality strip still marks good sound green, poor sound amber, and silence grey. The language menu beside Open file chooses the spoken language, or automatic detection. The open menu groups the languages so the list is shorter to scan. Changing it re-transcribes the open file. **Advanced** cancels background music or a noise reference when you supply that second file. The name in the header is ClearWhisper, with the ECLECTIC DESIGNS mark in front of it and “by ECLECTIC DESIGNS Inc.” underneath.

Keys: Space play/pause, ←/→ one frame, shift+←/→ one second. Files a browser can't play (e.g. `.mpg`, `.mkv`) get a temporary playable copy. Analysis is not live: sound is transcribed and faces are found when the file opens, and lips are re-read when you press the button. The top right shows a percentage while the sound is transcribed, while faces are found, and while lips are read. On a video those first two run together.

## Outputs

`video.words.jsonl`, one word per line:

```json
{"word": "birch", "start": 0.52, "end": 0.8, "confidence": 90.7, "confidence_raw": 83.9, "source": "audio", "speaker": "S1", "segment": 0, "aligned": true}
{"word": "please", "start": 1.62, "end": 2.01, "confidence": 71.2, "confidence_audio": 38.5, "confidence_lips": 53.4, "source": "both"}
```

- `confidence`: estimated chance (%) the word is right. Calibrated on labelled clips; see `docs/PLAN.md` for how honest it is in each condition.
- `source`: `audio`, `lips` or `both` (both sources heard/saw the same word).
- `alternates`: other words Whisper or the lip reader proposed for that time, when there were any. The transcript word is the one in `word`.
- `suggested`: a word both the sound and the lips proposed, written only when the transcript word is below 70% confidence. The transcript word is left as it was. On 18 clips this fired 3 times (`docs/nbest_choice.txt`).
- `video.quality.jsonl`: `{"type": "quality", "label": "audio_good" | "audio_poor" | "no_speech" | "no_audio", ...}` stretches, plus `{"type": "mismatch", "audio": ..., "lips": ...}` records.
- `video.vtt` has per-word `<timestamp>` tags; `video.ctm` is NIST CTM with a confidence column.

## Limits (measured, see docs/PLAN.md)

- Sound: ~25% of words wrong on four-person meetings with close mics, ~39% with a room mic (Whisper `small`); most errors are missed words in overlapping talk.
- Lip reading is far weaker than sound and is only a fallback. Words from lips carry their own (usually low) confidence.
- Noise removal before transcription made results worse in our tests and is off.
- Not forensic evidence: the outputs are estimates, and published research shows recognisers can be fooled on purpose.

## Licences and consent

- ClearWhisper's own code is under `LICENSE`. Personal use, private study, and research that is not sold and not done for a paying client are allowed. Use in a business, use inside a company, selling it, or offering it as a paid service needs a paid licence from ECLECTIC DESIGNS Inc (https://Eclecticdesigns.ca) before that use starts. The program does not phone home to check. The limit is the licence.
- A payment covers this code only. Third-party code stays under its own terms: faster-whisper (MIT), Auto-AVSR code (Apache-2.0, `third_party/auto_avsr`), MediaPipe (Apache-2.0), wav2vec2-base-960h (Apache-2.0), SpeechBrain ECAPA (Apache-2.0).
- **Lip-reading weights** inherit the terms of their training data (LRS2, LRS3, VoxCeleb2, AVSpeech), which are largely research-only. Paying for ClearWhisper does not clear those terms.
- Test data: AMI Meeting Corpus (CC BY 4.0), GRID (research use), and FLEURS (CC BY 4.0). See `docs/DATA_SOURCES.md`.
- Lip reading can be used for surveillance. Use it only on video of people who have agreed to it.

## Development

On macOS and Linux:

```sh
.venv/bin/python -m pytest tests -q          # fast tests, no models needed
```

On Windows:

```bat
.venv\Scripts\python -m pytest tests -q
```

Evaluation tools (each writes a report to `docs/`):

| Tool | Checks |
|---|---|
| `tools/fit_confidence.py` | fits and tests the sound confidence model |
| `tools/eval_timing.py --align` | word timing against reference times |
| `tools/eval_quality.py` | quality gate on clips of known quality |
| `tools/eval_enhancement.py` | noise removal on/off |
| `tools/eval_eq_noise.py` | equalizer and noise cancellation on real background noise |
| `tools/eval_french.py` | French words wrong on FLEURS test clips |
| `tools/eval_language.py --all` | English, French, Arabic, Chinese, Russian, Spanish, and Hindi on the same FLEURS sentences |
| `tools/eval_faces.py` | face tracking coverage, mouth-movement vs. talking |
| `tools/eval_lipreading.py` | lip-reading accuracy, timing, and fits the lip confidence model |
| `tools/eval_fusion.py` | sound vs. lips vs. combined |
| `tools/eval_speakers.py` | speaker labels per word |
| `tools/eval_nbest.py` | how often the right word is already in the alternate list |
| `tools/make_release.py --platform macos\|linux\|windows\|all` | source archives for macOS, Linux, and Windows |

Test data importers: `tools/import_ami.py`, `tools/import_grid.py`, `tools/make_synthetic_testset.py`, `tools/make_noisy_grid.py`, `tools/make_test_videos.py`.
