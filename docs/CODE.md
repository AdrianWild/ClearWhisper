# How to read the code

This note is the map. The picture of the same steps is `PIPELINE.md`. The files themselves carry the step comments. Functions, loops, and variables are named for what they hold. The check tools and the tests use the same naming.

## Opening a file

1. `clearwhisper.py` is the command line. `clearwhisper_ui.py` is the review window.
2. `cwlib/pipeline.py` `audio_path` turns sound into words, confidence, and quality stretches.
3. `cwlib/asr.py` loads 16 kHz sound and runs Whisper. On Linux, Whisper stays on one CPU thread so the words stay the same from one run to the next.
4. `cwlib/specialist.py` reads the languages that use a separate model. A Whisper fine-tune reads with temperature 0, and it may write up to the rest of the 448-token window.
5. `cwlib/align.py` refines English word times. `cwlib/nbest.py` keeps the other Whisper hypotheses as alternates.
6. `cwlib/quality.py` labels each stretch good, poor, no speech, or no sound.

## Picture

1. `cwlib/face.py` decodes frames at 25 fps, finds faces, links them into tracks, and crops the mouth. `cwlib/frames.py` writes that decode to disk when it fits in 4 GB, so later steps can read the same frames without holding every frame in memory.
2. Face tracking stays in frame order. Each frame is linked to the face found on the frame before it. When the whole-picture search finds no face, or only a face narrower than 50 px, YuNet finds the face and MediaPipe reads the landmarks inside a crop around it.
3. Lip reading uses only the frames where the face was seen. A face narrower than 32 px is left unread. The command line and the review window both lip-read the face linked to the main voice when that link can be made.
4. `cwlib/vsr.py` reads English lips. `cwlib/usr2.py` reads English lips with USR 2.0 Huge when Advanced chooses it. `cwlib/avsr.py`, and the USR 2.0 or AV-HuBERT audio-visual readers, read English lips together with the sound when Advanced chooses one. `cwlib/vsr_multi.py` reads Spanish, French, Arabic, and Chinese lips in a separate process. `cwlib/vsr_zh.py` is the Chinese fallback when those multilingual weights are missing.
5. `cwlib/fusion.py` chooses sound or lips for each quality stretch. `cwlib/choose.py` may suggest a word both sources proposed.

## Review window

`cwlib/session.py` holds one opened file. The page in `ui/index.html` polls `/api/state`.

- On a whole file, sound and faces run together when a video opens. The spectrogram is drawn on its own thread during that work.
- A shorter assessment length finishes sound, English, faces, and lips on one stretch before the next stretch. The face tracker stays open across stretches.
- Translation runs after the sound words of the current stretch are kept, and before faces and lips use those words. The native transcript stays. English is a second line. Advanced can turn translation off. Translation needs the sound transcript.
- `cwlib/translate.py` translates a matching transcript into English with NLLB. A language whose script does not match that translator is left untranslated.
- Advanced can turn sound transcription, face finding, or lip reading off. Lip reading needs faces. Voice matching runs only when both sound words and faces are present.
- Advanced can choose the speech model, the visual lip reader, and the audio-visual reader. Hovering a control, or tapping it once, shows what that choice is for. The default stays Whisper small, the default visual reader, and lips with sound off.
- **Help** in the header explains the review window, Advanced, and the command-line options.
- The first video decode writes `frames.rgb` when the copy fits in 4 GB. Later steps read those frames from the file. A chunked assessment can read frames already written, before the copy is finished. The command line uses the same disk copy.
- Sound stretches overlap by 1.5 seconds. A word is kept in the stretch that contains the middle of the word.
- The page word records use short keys: `w` word, `s` start, `e` end, `c` confidence percent, `src` source.
- `cwlib/find_words.py` tags Combined words that match the Find words list. Save writes those tags to `<name>.tags.json`.

## Other files

- `cwlib/languages.py` is the language menu and the model each language uses.
- `cwlib/reference.py` cancels a supplied song or a same-time recording of background or atmosphere noise. The waveform correlation is computed once for the lag search.
- `cwlib/light_asd.py` scores whether a face is talking. A repeated window length is scored once and reused.
- `cwlib/outputs.py` writes the transcript files.
- `cwlib/sections.py` holds the shared assessment length, which steps are on, and splits a file into stretches of that length.
- `cwlib/weights.py` holds the speech model, the lip reader, the audio-visual reader, and the job description for each choice.
- `cwlib/translate.py` writes the English line from the sound transcript.
