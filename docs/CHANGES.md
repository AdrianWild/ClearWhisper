# Changes after the first review window

This note records the review-window and language work added after the Mac measurements. The short description is in the README. Scores that were measured stay in the files named below.

## Review window

The header order is **Open file**, **Language**, then **Advanced**. The enlarged face stays in one corner. A face near the middle of the picture used to flip that view from the left corner to the right corner as the tracked centre crossed the halfway line. The language menu is grouped: Detect automatically, English, the languages already on the shipped model, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages.

The play button follows the video. After a file is paused and another file is opened, the button returns to play.

Playback speed includes 1.25×. The recognizer still reads the original recording. The faster rate is only for listening and watching.

While a file opens, the top right shows a percentage for transcribing sound, translating into English, finding faces, and reading lips. On a video assessed as a whole file, sound and faces run together. The playable copy is published before those assessments finish, so the file can be played while the rest continues.

## Assessment sections

**Advanced** sets one assessment length: whole file, 15 seconds, 30 seconds, 60 seconds, or 120 seconds.

- **Whole file** keeps the earlier behavior. Sound and faces run together, then lips are read.
- A shorter length assesses the footage in stretches of that length. Each stretch is transcribed, translated into English when that step is on, searched for faces, and lip-read before the next stretch starts. The first stretch appears sooner. The whole file takes longer, because sound and faces no longer run together.
- Sound stretches overlap by 1.5 seconds. A word is kept in the stretch that contains the middle of the word, so the cut does not keep two copies.
- Face tracking stays in time order and continues across stretches, so a person keeps one identity.
- Lip reading uses the faces found so far. If a later stretch changes the default face, the earlier lip words are read again for the new face.

**Advanced** can also turn sound transcription, face finding, lip reading, or translation into English off. Lip reading needs faces. Turning faces off also turns lip reading off. Translation needs the sound transcript. Turning sound off also turns translation off. English is written from the sound words of the current stretch, before faces and lips. The transcript stays in the spoken language. A language whose script the translator cannot read stays untranslated, and the window says why. Sound can run without faces, and faces can run without sound. With lip reading off, the faces are still found, and **Read lips** can read the picked face later. Matching a voice to a face runs only when both the sound words and the faces are present.

**Use these settings** saves the choice for the next assessment. The button stays available while a file is being assessed. If the choice changed during that assessment, the current run stops and the file is assessed again with the new length. **Assess this file again** runs the open file with the saved settings. The default remains whole file, with every step on, so a time frame can be tried and compared.

**Advanced** can also choose the speech model, the visual lip reader, and the reader that uses lips together with the sound. Hovering a weight menu shows the job that choice is for, and the line under the menus repeats it. The default speech model stays Whisper `small`. `large-v3-turbo` is for cleaner meeting audio. `large-v3` is for poor room-microphone audio. A size other than `small` uses that model's own word probability, because the fitted confidence file was trained on `small`. The default lip reader stays the shipped visual reader. USR 2.0 Huge can be chosen for a clearer face. Lips with sound stays off unless a reader is chosen: the default audio-visual reader, USR 2.0 Huge for clean speech with a clear face, or AV-HuBERT Large for heavy background babble. Those readers need the sound and the lip step. Chinese stays on the Chinese reader. If the chosen weights or the sound are missing, the default reader is used and the window says why. Word scores from these extra readers are the decoder probability. The fitted lip scores stay with the default visual reader.

## Threads

This Linux machine has 4 CPU cores. The review window already uses more than one thread where the result stays the same:

| Stage | What runs together | Why it stays that way |
|---|---|---|
| Opening a video as a whole file | Sound transcription and face finding | The two assessments do not need each other's result until lip reading. A shorter assessment length runs them one stretch at a time. |
| Face finding and mouth cropping | Frame decode on a worker, with the next frames queued | Decode can run ahead of the tracker. |
| Mouth cropping | Up to 4 crop threads | Each mouth patch is independent once the face points are known. |
| Review server | One thread per request | The page can poll while an assessment runs. |

These stages stay on one thread:

| Stage | Why another thread is not used |
|---|---|
| Whisper on Linux | One CPU thread. The library default, and 2 or 4 threads, changed the words from one run of the same file to the next. macOS keeps the library default used for the published measurements. |
| Face tracking | Each frame is linked to the face found on the frame before it. The tracker runs in video mode, so the frames stay in order. |
| Lip reading | One lip model reads one mouth window at a time. Cropping is already parallel. A second copy of the model would use more memory. |
| English alignment and alternate words | Both run after Whisper, on the same model. |
| Specialist languages | The sound is already cut into 20-second pieces, read one after another. |

A second Whisper model could read two sound sections at once. That would use more memory, and the words at a join could differ from a whole-file reading. It is not turned on. The long stages are transcription, face finding, and lip reading.

Later speed work, with the same words and the same frames:

- The review window decodes a video once and keeps the 25 fps frames when that copy fits in 4 GB. Face finding, mouth cropping, a playable copy, and the mouth preview read that copy.
- The command line finds faces once. `--separate`, lip reading, and `--speakers` reuse that pass.
- The review window joins pieces of the same face, groups the words by voice, and labels the face that is talking while that voice is heard. A face that was not talking stays in the list.
- Lip reading uses only the frames where the face was seen. The overlay still bridges a short gap. A face narrower than 32 px is not lip-read. When the whole picture finds no face, or only a face narrower than 50 px, the tracker crops around a YuNet detection and reads the landmarks there. The command line lip-reads the face linked to the main voice, the same choice the review window makes.
- The spectrogram is drawn while the playable copy is made, or while sound and faces are assessed.
- The quality speech scan is kept for a second look at the same waveform. Whisper still runs its own speech detector, with 400 ms of padding. The quality labels use no padding, so those two scans stay separate.
- English alignment still runs wav2vec2 on each Whisper segment. One pass over the whole file was measured on the 16-second meeting clip: word edges moved by 0.04 s on average and by 0.14 s at most. The segment windows stay, so the published times stay the same.

## Languages

English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, and Japanese use the Whisper `small` model already in the program. North Korean uses the Korean setting. No public North Korean speech model was found.

Manipuri, Lhasa, Amdo, Kham, and Shigatse Tibetan, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha and Chakhar Mongolian, Buryat, and Kalmyk download a separate model the first time that language is chosen. That first run needs `--online`. After the model is in `models/lang/`, the language runs offline.

The transcript stays in the language that was spoken. When translation is on, an English line is written from that transcript. Lip reading runs for English and Chinese. Chinese lip words go in the Lips row. The transcript keeps the words from the sound.

Automatic detection uses the shipped Whisper model, so it will not choose Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Pick those languages in the menu.

Bishnupriya Manipuri is not offered. The speech paper found for it recognizes 28 isolated words, and there is no continuous model. Zangskari is not offered. The work found for it does not publish a recognizer this program can run. Kham Tibetan is offered, and the published checkpoint's own test score is weak. Dzongkha, Ladakhi, Sherpa, and Chakhar use the MMS model, which is CC-BY-NC 4.0. Chakhar uses the MMS Mongolian adapter, which writes Cyrillic. The Buryat model writes the phonetic spelling from its training set. Kalmyk's published model card reports about 50% words wrong.

The language list, the grouped menu, the model notes, and the seven-language FLEURS scores are in `docs/SUPPORTED_LANGUAGES.md`. The raw summary is `docs/checks/language_pack_check.txt`. Korean, Japanese, and the other added languages were not part of that 40-sentence table. The score table is not repeated in the README.

## Background music and a noise reference

**Advanced**, and `--reference` on the command line, cancel a song or a same-time recording of background or atmosphere noise when that second file is supplied.

- Background music: the song, or a recording of what the speaker played.
- Noise reference: background or atmosphere noise recorded at the same time.

ClearWhisper lines the second file up with the recording, estimates the room path, and subtracts the matched sound. The file that plays stays the original recording. The spectrogram and the words are read again from the cancelled sound. A reference that does not line up is left unused.

One synthetic clip was scored on Linux with Whisper `small` and one CPU thread. The clean reading was 0 of 21 words wrong on each of three runs. At equal level, the music mix was 1 of 21 and the cancelled sound was 0 of 21. The background-noise mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. With the music or the background noise louder than the speech, each mix was 4 of 21 and each cancelled sound was 0 of 21. Summary: `docs/checks/reference_cancel_check.txt`. This is one synthetic clip.

A song that is not in the recording does not lock. A background-noise recording from another run can share a hum and still fail the lock. Separating speech from music when only the mixed track is present was not added. Those papers are listed in the README under still usable.

## Other notes kept from the longer README

Windows setup is in the README and in `releases/windows.md`. A Windows install has not been run yet. On Windows the interpreter is `.venv\Scripts\python`.

The equalizer and background-noise check is in `docs/checks/eq_noise_check.txt` and `docs/checks/eq_noise_check_0db.txt`. The high-pass stays out of the default transcription path. Denoising stays off for transcription.

Paper decisions, including the papers left for later and the papers left out, are in `docs/PAPERS.md` and `docs/PLAN.md`.

The pictures in the README were taken from the current review window. Each picture sits with the caption and the source credit for that clip. The English pictures use a stretch where the Lips row matches the spoken words. The footage animation is `docs/images/review-footage.gif`. The sound-only pictures are `docs/images/review-sound-landscape.png`, `docs/images/review-sound-landscape.gif`, and `docs/images/review-sound-poor.png`. The Advanced picture is `docs/images/review-advanced.png`.

The Russian, Chinese, and Arabic sound-only animations are `docs/images/review-russian.gif`, `docs/images/review-chinese.gif`, and `docs/images/review-arabic.gif`. Those three pictures use FLEURS test sentences. Translation into English is off, so the window shows the spoken words. Russian and Chinese used Whisper `small`. Arabic used Whisper `large-v3-turbo`.

The README also shows footage in those three languages: `docs/images/review-russian-footage.gif`, `docs/images/review-chinese-footage.gif`, and `docs/images/review-arabic-footage.gif`. Each picture has the speaker's face, the face mesh, and the spoken words. Translation into English is off. These three pictures used Whisper `large-v3`. The Russian clip is Amir Aharoni, CC BY-SA 4.0. The Chinese clip is He Yujuan, China News Service, CC BY 3.0. The Arabic clip is Mahmoud Al-Rawi, CC BY-SA 4.0. The sources are in `docs/DATA_SOURCES.md`. On the Chinese clip the Sound row matches the burned-in captions, and the Lips row is a separate lip reading whose words differ from the sound. Lip reading is English and Chinese only, so the Russian and Arabic mouths were not read.

The map for reading the code is `docs/CODE.md`. The runtime files now name the steps, the loops, and the short review-page keys in the files themselves.
