# Changes after the first review window

This note records the review-window work added after the Mac measurements. The short description is in the README. Language codes and models are in `docs/SUPPORTED_LANGUAGES.md`. Scores are in `docs/ASSESSMENT_TEMPLATE.md`. How a score is recorded is in `docs/MEASUREMENTS.md`.

## Review window

**Find words** sits under the caption. The reviewer enters one word or phrase on each line. A match in the Combined words is tagged, the percentage stays on the word, and a click on a match jumps to that time. **Save files** writes the tags with the transcript when a list is in use.

The header order is **Open file**, **Language**, **Advanced**, then **Help**. **Help** explains the review window, the languages, the Advanced choices, and the command-line options for `clearwhisper.py` and `clearwhisper_ui.py`. The enlarged face stays in one corner.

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

The review window uses a Viridis colour scheme. The header, picture area, caption, side panel, dialogs, and sound landscape use dark blue panels and green controls. Word confidence stays red, yellow, and green.

**Advanced** can also choose the spectrogram colours. Viridis is the default. Inferno, Magma, Cividis, and Green can be chosen instead. The choice redraws the spectrogram, stays in this browser, and does not assess the file again.

**Advanced** can also choose the speech model, the visual lip reader, and the reader that uses lips together with the sound. The default speech model stays Whisper `small`. `large-v3-turbo` is for cleaner meeting audio. `large-v3` is for poor room-microphone audio. A size other than `small` uses that model's own word probability, because the fitted confidence file was trained on `small`. The default lip reader stays the shipped visual reader. USR 2.0 Huge can be chosen for a clearer face. Lips with sound stays off unless a reader is chosen: the default audio-visual reader, USR 2.0 Huge for clean speech with a clear face, or AV-HuBERT Large for heavy background babble. Those readers need the sound and the lip step. Chinese stays on the Chinese reader. If the chosen weights or the sound are missing, the default reader is used and the window says why. Word scores from these extra readers are the decoder probability. The fitted lip scores stay with the default visual reader.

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

A second Whisper model could read two sound sections at once. That would use more memory, and the words at a join could differ from a whole-file reading. It is not turned on.

Later speed work, with the same words and the same frames:

- The review window and the command line decode a video once and write the 25 fps frames to disk when that copy fits in 4 GB. Later steps read the frames from that file.
- The command line finds faces once. `--separate`, lip reading, and `--speakers` reuse that pass.
- Light-ASD scores each window length once.
- Reference cancellation computes the waveform correlation once, then reads both the best lag and the repeat lags from that result.
- Lip reading uses only the frames where the face was seen. A face narrower than 32 px is not lip-read. When the whole picture finds no face, or only a face narrower than 50 px, the tracker crops around a YuNet detection and reads the landmarks there.
- The spectrogram is drawn while the playable copy is made, or while sound and faces are assessed.
- English alignment still runs wav2vec2 on each Whisper segment, so the published times stay the same.

## Background music and a noise reference

**Advanced**, and `--reference` on the command line, cancel a song or a same-time recording of background or atmosphere noise when that second file is supplied. ClearWhisper lines the second file up with the recording, estimates the room path, and subtracts the matched sound. The file that plays stays the original recording. A reference that does not line up is left unused.

The check is `docs/checks/reference_cancel_check.txt`. This is one synthetic clip. A song that is not in the recording does not lock. Separating speech from music when only the mixed track is present was not added.

## Other notes

Windows setup is in the README and in `releases/windows.md`. A Windows install has not been run yet. On Windows the interpreter is `.venv\Scripts\python`.

The equalizer and background-noise check is in `docs/checks/eq_noise_check.txt` and `docs/checks/eq_noise_check_0db.txt`. The high-pass stays out of the default transcription path. Denoising stays off for transcription.

The pictures in the README were taken from the current review window. Each picture sits with the caption and the source credit for that clip.
