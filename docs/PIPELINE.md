# How a file moves through ClearWhisper

The first choice is what the file contains. Cover art inside a sound file is not a picture. The command line reads the whole file. The review window can read the whole file, or one stretch at a time.

```
  open file
      |
      +-- load sound at 16 kHz mono, when a sound track exists
      |
      +-- review window only
      |     draw the spectrogram while the rest continues
      |     make a playable copy when the browser cannot play the file
      |     keep the 25 fps frames on disk when that copy fits in 4 GB
      |
      +-- optional sound prep, before the words are read
      |     separate the on-screen voice     2.55 s of sound, 64 frames
      |     cancel music or a noise reference
      |       see the cancel path below
      |
      +------------------+------------------+
      |                                     |
   SOUND                                 PICTURE
   Silero VAD, 400 ms pad                resample to 25 fps
   speech model                          MediaPipe faces
   word times                            YuNet if the face is under 50 px
   English: wav2vec2 align               follow each face
   confidence                            smooth the mouth points, 12 frames
   quality, 1 second windows             crop 96x96, then 88x88 for the reader
   English: other Whisper readings       read lips in windows of about 10 s
      |                                     |
      +-- English translation               |
      |   NLLB, from the sound words        |
      |   after the sound words are kept    |
      |   before faces and lips use them    |
      |                                     |
      +------------------+------------------+
                         |
                         v
              link a voice to a face, when both exist
                         |
                         v
              combine sound and lips
              flag a confident disagreement
                         |
                         v
              review window and saved files
              Find words tags the Combined text
```

## Order in the review window

On a whole file, face finding runs while the sound is transcribed. The spectrogram is drawn on its own thread during that work. When the sound words are kept, the English line is written. Then a voice is linked to a face, and the lips are read.

```
  whole file
      sound  ------------------+
      faces  ------------------+--> English line --> link voice --> lips --> combine

  stretch of 15, 30, 60, or 120 seconds
      sound --> English line --> faces --> lips
      then the next stretch
      the face tracker stays open across stretches
```

Sound stretches overlap by 1.5 seconds, so a word on the cut is heard in full. A word is kept in the stretch that contains the middle of the word. The first detected language is reused for the later stretches.

The command line reads the whole file. Separation and reference cancellation run first when they are asked for. Translation runs after the sound words and before lips. Speaker labels run after the words are combined.

## Music and noise cancel

Cancel runs only when a second file is supplied. That file is the song or playback capture, or a same-time recording of the background or atmosphere noise. A song that is not in the recording, and a noise recording from another run, do not lock. The original sound is kept. General denoising is not part of this path. On the measured clips it raised the word error.

The command line cancels the reference before the first transcription, after separation when separation was also asked for. The review window opens the original sound first. Cancel is chosen later in Advanced. The recording that plays stays the original. After a successful cancel, the spectrogram is drawn again, the sound is transcribed again, and the English line is written again from those sound words. **Use the original sound** puts the first sound back and reads it again.

```
  reference file
  music, or noise
        |
        v
  load both at 16 kHz
        |
        +-- recording under 0.5 s, or reference under 0.25 s
        |     keep the original sound
        |
        v
  kind not given?
        |
        +-- level and spectrum stay steady: noise
        +-- otherwise: music
        |
        v
  find the lag
        |
        +-- waveform correlation, every lag
        +-- music also tries the loudness envelope
        |     then searches 160 samples around that lag
        +-- a repeating song keeps the lag that fits
        |     the whole recording
        |
        v
  lock strong enough?
        |
        +-- waveform under 0.30, or
        |   pre-emphasized waveform under 0.15
        |     keep the original sound
        |
        v
  place the reference on the recording
        |
        +-- recording at least 20 s, and reference at least 8 s
        |     compare the lag in the first and last 4 s
        |     keep a clock drift from 20 to 2000 ppm
        |
        v
  estimate the room path and subtract
  32 ms windows, 8 ms apart
        |
        +-- cancelled sound more than 5% louder
        |     keep the original sound
        |
        v
  read the words from the cancelled sound
```

Noise has no musical envelope, so the noise lag comes from the waveform only. Music tries both the waveform and the envelope. The kind can be set with `--reference-kind music` or `--reference-kind noise`, or with the two choices in Advanced. When the kind is left unset, a steady level and a steady spectrum are treated as noise.

## English translator

The translator is NLLB-200 distilled 600M. It reads the sound transcript. The spoken words stay. English is a second line. Lip reading, voice matching, and confidence keep the spoken language.

Translation runs only when sound transcription is on and the stretch has sound words. Advanced can turn it off. A video with no sound has no sound transcript, so no English line is written. A sound-only file and a video use the same English line.

The sound words are grouped into phrases the same way the review caption groups them: a pause longer than 0.8 seconds, or 12 words.

```
  sound words kept
        |
        +-- translation off, or English already: no English line
        |
        +-- language the translator can read
        |     Spanish, Russian, Chinese, French, Arabic, Hindi,
        |     Korean, North Korean, Japanese,
        |     Lhasa, Amdo, Kham, Shigatse,
        |     Dzongkha, Khalkha, Chakhar
        |     write the English line
        |
        +-- language left in its own script
              Manipuri, Balti, Ladakhi, Sherpa, Buryat, Kalmyk
              the window says why
```

Chinese is translated as Simplified Chinese. Amdo, Kham, and Shigatse use the Standard Tibetan translator. Chakhar uses the Mongolian translator. North Korean uses the Korean translator.

## Time used by each preprocessing step

| Step | Time |
|---|---|
| Sound decode | 16 kHz mono. One sample is 1/16000 second. |
| Whisper speech detector | Silence is skipped. Each speech stretch keeps 400 ms of padding. |
| Quality speech detector | No padding. A silence shorter than 300 ms stays inside the speech stretch. |
| Quality labels | One window is 1 second. A window is speech when at least 30% of it is speech. Good needs mean word confidence of at least 75%. |
| Confidence loudness | 25 ms frames, 10 ms apart. |
| English alignment | wav2vec2, one frame every 20 ms. Each aligned word is widened by 0.04 s at the start and 0.04 s at the end, and not past its neighbours. |
| Other Whisper readings | English only. Up to 5 readings of each Whisper segment. |
| Assessment stretch | Whole file, or 15, 30, 60, or 120 seconds. Sound overlap is 1.5 seconds. |
| Spectrogram | 10 ms hop on a short file. A long file doubles the hop until the picture fits the column limit. |
| Picture decode | 25 frames a second. One frame is 0.04 s. |
| Frame copy | Kept on disk when the copy fits in 4 GB. Otherwise the file is decoded again. |
| Mouth smoothing | 12 frames, about 0.5 s. |
| Mouth crop | 96x96 grey. The lip reader uses the centre 88x88. |
| Small face | Under 50 px wide, the face is searched again inside a crop. Under 32 px wide, the face is not lip-read. The window flags a face under about 50 px. |
| Face gap | A chosen face may disappear for 25 frames, 1 second, and the stretch continues. A stretch shorter than 10 frames, 0.4 s, is not lip-read. |
| Lip window | About 250 frames, 10 seconds. The cut moves to the quietest mouth within 50 frames. A window shorter than 10 frames is not read. |
| Lip word time | The word starts 0.10 s before its first mark and ends 0.25 s after its last mark, and not past the next word. |
| Voice separation | 2.55 s of sound and 64 picture frames at a time. |
| Reference length | The recording must be at least 0.5 s. The reference must be at least 0.25 s. |
| Reference kind | 25 ms windows, 10 ms apart. The spectrum check uses the first 6 seconds. |
| Music envelope | 25 ms windows, 10 ms apart. The nearby lag search covers 160 samples, 10 ms. |
| Reference lock | Waveform correlation at least 0.30, and pre-emphasized correlation at least 0.15. |
| Clock drift | Checked when the recording is at least 20 s and the reference is at least 8 s. Each end uses 4 s. Drift is kept from 20 to 2000 parts per million. |
| Reference subtract | 512-sample windows, 32 ms, 128 samples apart, 8 ms. |
| Cancel rejected | The original sound is kept when the lock fails, or when the cancelled sound is more than 5% louder. |
| Talking-face score | Light-ASD scores windows of 1 to 6 seconds. |
| Same word, sound and lips | Word starts within 0.6 s count as the same word. |
| Disagreement check | 5 second windows. A span of up to 60 seconds is flagged when at least 8 windows were scored and the mean agreement is under 5%. |
| Word suggestion | Offered when the word is under 70% and sound and lips agree on one other word within 0.6 s. The transcript word stays. |
| Translation phrase | A pause longer than 0.8 s, or 12 words. |

## Which weights load

The file type decides which weights are used. The speech model is the same for a sound-only file and for the sound of a video. A picture is what brings in the face weights and the lip weights.

```
  SOUND ONLY                         VIDEO WITH SOUND
  ----------                         ----------------
  speech weights                     speech weights
    (see speech choice)                (same speech choice)
  confidence_small.json              face weights
    only for English on                MediaPipe landmarker
    Whisper small                      YuNet, for a small face
  NLLB, when translation runs        Light-ASD, when a voice
  no face weights                      is linked to a face
  no lip weights                     lip weights, if lips run
  no audio-visual reader               (see lip choice)
                                     confidence_vsr.json
                                       only for the default
                                       English visual reader
                                     NLLB, when translation runs

  VIDEO WITH NO SOUND
  -------------------
  no speech weights
  face weights, as above
  visual lip weights
  no audio-visual reader
    that reader needs sound
  no English translation
    translation needs the sound words
```

Optional choices load one more weight, and only when they are asked for. `--separate` needs a picture, sound, and the VisualVoice weights. `--speakers` loads the ECAPA voiceprint. A reference recording is cancelled without a speech model of its own.

## Speech choice

This runs when the file has sound.

```
  language chosen?
        |
        +-- no: Whisper small, language detected
        |
        +-- yes
              |
              +-- language has its own model
              |     Hindi        Vaani Whisper
              |     Manipuri     MeiteiLon
              |     Lhasa, Amdo, Kham, Shigatse
              |                  that dialect's Whisper
              |     Balti        BaltiVoice Whisper
              |     Khalkha      Whisper small fine-tune
              |     Dzongkha, Ladakhi, Sherpa, Chakhar
              |                  MMS adapter
              |     Buryat, Kalmyk
              |                  Wav2Vec2
              |
              +-- language stays on the shipped Whisper
                    English, Spanish, Russian, Chinese,
                    French, Korean, Japanese
                      |
                      +-- size left at small: Whisper small
                      +-- Advanced or --model: that size

                    Arabic
                      |
                      +-- size left at small: large-v3-turbo
                      +-- a larger size was chosen: that size
```

Detect automatically uses Whisper small, including when the detected language is Arabic. North Korean uses the Korean recognizer. English word times are aligned with wav2vec2 when that aligner is installed. Other languages keep the recognizer's own times. A Whisper size other than small keeps that model's own word probability, because the fitted confidence file was trained on small. A Whisper fine-tune is read at temperature 0.

## Lip choice

This runs only when the file has a real picture, faces are found, and lip reading is on. The review window reads lips for a language that can be lip-read. The command line, with `--lips auto`, reads lips when there is no sound or more than 2 seconds of poor sound. A face narrower than 32 pixels is left unread.

```
  language
      |
      +-- Spanish, French, Arabic, Chinese
      |     ViSpeR multilingual reader, if installed
      |     Chinese, if those weights are missing:
      |       CNVSRC Chinese reader
      |     otherwise lips stay unread
      |     these lip words stay in the Lips row
      |     the transcript keeps the sound words
      |
      +-- English, or a silent picture with no language yet
      |     audio-visual reader chosen,
      |     and the clip has sound,
      |     and those weights are installed?
      |           |
      |           yes --> that audio-visual reader
      |                   Auto-AVSR, USR 2.0 Huge,
      |                   or AV-HuBERT
      |                   word scores stay the decoder's
      |           |
      |           no --> visual reader
      |                   USR 2.0 Huge, if chosen
      |                   and installed
      |                   otherwise Auto-AVSR visual
      |                   fitted lip percentages apply
      |                   only to Auto-AVSR visual
      |
      +-- any other language
            lips stay off
```

If an audio-visual reader was chosen and the clip has no sound, the visual reader is used and the window says why. If the chosen weights are missing, the default visual reader is used and the window says why.

## After the words

English keeps the sound words on a good stretch. On a poor or silent stretch, English keeps the lip words when they are the stronger reading. A word both sources produced at about the same time is marked as both. A stretch where sound and lips confidently disagree is flagged. Find words tags a match in the Combined text. Save writes the transcript, the word times, the quality file, the English line, and the tags.

The code map for these steps is `CODE.md`. The weight files are listed in `FOOTAGE.md`.
