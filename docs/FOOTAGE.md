# Footage and weights

What was used to build and measure ClearWhisper, the licence of each set, and where the weight files live. The clips and the weight files stay out of the git repository. Language scores are in `docs/ASSESSMENT_TEMPLATE.md`. Public conference recordings that resemble the test conditions are in `docs/CONFERENCES.md`.

ClearWhisper's own code is licensed in `LICENSE`: non-commercial use is allowed, and commercial use needs a paid licence from the copyright holder. The dataset and weight terms below are separate. A paid licence for the code does not change them.

Raw downloads are in `data/raw/` and are not to be redistributed with the code. Imported test clips are in `data/real/` and `data/grid/`.

## Why public corpora

The plan started from hand-transcribed video of the kind ClearWhisper would be used on. Public corpora were used instead, because they already have human transcripts and word times, and because the same clips can be shared as a method (`tools/import_ami.py`, `tools/import_grid.py`) without putting the recordings in git.

Three jobs were split across different footage on purpose.

- Meetings, for how wrong the words are when people overlap, talk quietly, and sit off camera.
- Front-facing lab sentences, for word timing and for lip reading when the mouth is large and square to the camera.
- Synthetic speech at a known noise level, for the confidence model. Real meetings do not come with a labelled signal-to-noise ratio.

## AMI meetings, the measured set

- Meetings used: ES2004a, IS1009a, TS3003a (Mix-Headset and Array1-01 audio, Closeup1–4 video, manual annotations v1.6.2).
- Source: https://groups.inf.ed.ac.uk/ami/download/
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0), covering the corpus and its annotations: https://groups.inf.ed.ac.uk/ami/corpus/license.shtml. Credit is required if clips or results derived from them are shared.
- Participants consented to recording for research: https://groups.inf.ed.ac.uk/ami/corpus/ethicsandconsent.shtml
- Citation: Carletta, J. et al. (2005). The AMI Meeting Corpus: A Pre-Announcement. Machine Learning for Multimodal Interaction (MLMI 2005).
- Import: `tools/import_ami.py`. References leave out fillers (um, uh, hmm…) and cut-off words.

`tools/import_ami.py` cuts each meeting at pauses into about one minute, and for each minute takes the close-up of whoever talks most. AMI's word times are themselves a forced alignment of the human transcript, so a timing error of a few tens of milliseconds can belong to the reference.

What is in `data/real/`:

| Folder | Clips | What it is |
|---|---|---|
| `clean/` | 42 | Same picture, Mix-Headset (close microphones mixed). ES2004a 14, IS1009a 10, TS3003a 18. |
| `poor_audio/` | 42 | The same 42 minutes with Array1-01, the distant room microphone. |
| `no_audio/` | 4 | Picture only, and only where one person says at least 85% of the words. ES2004a_01, ES2004a_02, ES2004a_06, IS1009a_02. |

Each clip has a `.txt` reference and a `.ref_words.json` of word times relative to the clip.

This set is the accuracy baseline. On Whisper `small`, close microphones are about 24.9% of words wrong and 92.5% of the words that were written are right. The room microphone is about 38.9% wrong and 87.4% of written words right. Most of the misses are overlapping talk and quiet backchannels. The noise-aware confidence model, the quality gate, the alignment check, fusion, and the speaker check were all scored on these clips.

## AMI clips removed from the score

Thirteen no-audio minutes were cut at first. Nine of them are meeting TS3003a, where the chosen speaker is at the whiteboard and off camera, so the face tracker finds nobody. Those nine (`TS3003a_01` through `TS3003a_08`, and `TS3003a_15`) were moved to `data/excluded/no_audio/` and are not in the lip-reading score. Two of the four clips that remain in `data/real/no_audio/` still have the speaker on camera for at least half the frames. Lip-reading numbers for AMI therefore use meeting clips played as picture only, 20 clips where a face is visible at least half the time, rather than the silent folder alone.

## AMI clips for the review window

`data/candidates/` is a second cut of AMI, chosen by what is in the picture. `tools/make_candidates.py` follows one camera instead of whoever talks most. These clips are for trying the review window. They are not part of the measured reports.

Same licence and the same two soundtracks. Each label has `clean/`, `poor_audio/`, and `no_audio/`. Three stretches per camera, about a minute, where that person (or, for a wide camera, the room) talks most.

| Folder | Cameras | Clips per condition |
|---|---|---|
| `male_mustache` | IS1006a Closeup3 | 3 |
| `male_stubble_curly_hair` | IS1006a Closeup4 | 3 |
| `male_grey_mustache_beard` | IS1002b Closeup4 | 3 |
| `male_beard_glasses` | ES2012a Closeup4 | 3 |
| `male_clean_shaven` | ES2012a Closeup1, IS1006a Closeup2, IS1002b Closeup2 | 9 |
| `conference_two_people` | IS1006a L, IS1006a R, IS1002b R | 9 |

The side cameras are 352×288. The upscaling note used `conference_two_people/no_audio/IS1006a_R_05.mp4` (faces about 28–35 px) and `male_stubble_curly_hair/no_audio/IS1006a_Closeup4_05.mp4` (face about 70 px). Cropping a region around the head raised how often the face was found. Enlarging the frame did not. That is why the review window has "Focus on an area" and flags faces under about 50 px.

Raw video for these extra meetings is in `data/raw/ami/` as well: ES2012a (Closeup1, Closeup4), IS1002b (Closeup2, Closeup4, R), IS1006a (Closeup2–4, L, R). Meetings: IS1006a, IS1002b, ES2012a, each with Mix-Headset and Array1-01 audio.

## GRID

- Talkers used: s1, s4 (normal-quality video, word alignments); 40 random clips each.
- Source: https://spandh.dcs.shef.ac.uk/gridcorpus/
- Terms: "freely available for research use" (official site). No other licence was found on the site, so check before using it outside research.
- Citation: Cooke, M., Barker, J., Cunningham, S., Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. JASA 120(5), 2421–2424.
- Import: `tools/import_grid.py`.

Front-facing talkers read a fixed sentence pattern ("bin blue at F 2 now"). `tools/import_grid.py` draws 40 clips per talker with seed 0, into `data/grid/s1` and `data/grid/s4` (80 clips). Each clip keeps the original `.mpg`, a `.txt`, and `.ref_words.json`.

GRID is lab speech with a tiny vocabulary, so it is kept out of `data/real/`. It is the set where word timing can be checked against a real alignment (middle words were already 92% within 0.1 s before wav2vec2 retiming), where the mouth crop can be checked by eye (100% face coverage, centred mouths), and where the lip reader has a fair chance: 66% and 76% of words wrong for the two talkers, against 139% on AMI. The 0.04 s widening of aligned words, and the lip-reader's 0.10 s lead and 0.25 s tail, were tuned here.

## GRID with babble

`tools/make_noisy_grid.py` takes those 80 clips and mixes TTS babble into the sound at 0 dB and at −5 dB. The measured babble set was made with macOS `say`. On Linux the same tool uses `espeak-ng`, and those clips are a separate set. The picture is unchanged. Output: `data/grid_noisy/babble_+0dB` and `data/grid_noisy/babble_-5dB`, 40 clips in each (20 from each talker).

This is the only set where the lips are clear and the sound is known to be bad. Fusion helps at 0 dB (78% of words wrong from sound, 70% from lips, 63% combined). At −5 dB, lips alone (70%) beat the combined output (86%), because the quality gate still trusts some sound stretches. AMI fusion does not move the meeting numbers, which is the honest result when the mouths are small and a headset sometimes covers them.

## Equalizer and background-noise check

These downloads stay in `data/raw/` and are not in git. `tools/eval_eq_noise.py` mixes the speech with the noise and writes `docs/checks/eq_noise_check.txt` and `docs/checks/eq_noise_check_0db.txt`.

### LibriSpeech test-clean

- Use: six read-speech clips, one from each of six speakers, as the clean reference.
- Source: https://www.openslr.org/12/ (`test-clean.tar.gz`).
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0).
- Citation: Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). Librispeech: An ASR corpus based on public domain audio books. ICASSP 2015.

### DEMAND noise

- Recordings used, 16 kHz, channel 1: STRAFFIC, SPSQUARE, TCAR, TBUS, TMETRO, DKITCHEN, DWASHING, OOFFICE, PSTATION, PCAFETER.
- Source: https://zenodo.org/records/1227121
- Licence: the Zenodo record text says Creative Commons Attribution-ShareAlike 3.0 Unported. Credit Thiemann, Ito, and Vincent, and note that the mixes are derived from those recordings.
- Citation: Thiemann, J., Ito, N., Vincent, E. (2013). DEMAND: a collection of multi-channel recordings of acoustic noise in diverse environments. DOI 10.5281/zenodo.1227121.

### Fan and hum

- Table fan: "Sounds made by a fan.wav" by Doggo19292, Wikimedia Commons, CC BY-SA 3.0 and GFDL 1.2. https://commons.wikimedia.org/wiki/File:Sounds_made_by_a_fan.wav. The check uses the stretch after the fan is switched to high.
- Air-conditioner hum: "Air conditioner hum (Gravity Sound).wav" by Gravity Sound, Wikimedia Commons, CC BY 4.0. https://commons.wikimedia.org/wiki/File:Air_conditioner_hum_(Gravity_Sound).wav

## FLEURS test speech

- Use: read-speech clips for the language checks. `tools/eval_french.py` scored French's own first 40 sentences and wrote `docs/checks/french_pack_check.txt`. `tools/eval_language.py --all` scored 40 sentence IDs that English, French, Arabic, Chinese, Russian, Spanish, and Hindi all have, and wrote `docs/checks/language_pack_check.txt`. `tools/eval_country_language.py` scores the later country languages on the first 40 sentence IDs in each language's own FLEURS test file, and keeps only those 40 recordings. The check is read speech. It is not a meeting and not a noisy street.
- Source: https://huggingface.co/datasets/google/fleurs, test split.
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0). Credit is required if clips or results derived from them are shared.
- Citation: Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C., Bapna, A. (2022). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. arXiv:2205.12446.
- Chinese scoring converts Traditional characters to Simplified with `opencc-python-reimplemented`. That package is for the check. It is not required to transcribe.

The recorded scores are in `docs/ASSESSMENT_TEMPLATE.md`. The FLEURS files stay in `data/raw/` and stay out of git.

French download, from the project folder:

```sh
mkdir -p data/raw/fleurs_fr/audio
curl -L -o data/raw/fleurs_fr/test.tsv https://huggingface.co/datasets/google/fleurs/resolve/main/data/fr_fr/test.tsv
curl -L -o data/raw/fleurs_fr/test.tar.gz https://huggingface.co/datasets/google/fleurs/resolve/main/data/fr_fr/audio/test.tar.gz
tar -xzf data/raw/fleurs_fr/test.tar.gz -C data/raw/fleurs_fr/audio
```

The same commands work for another language. Replace `fr_fr` and `fleurs_fr` with that language's folder, for example `hi_in` and `fleurs_hi_in`. The archive unpacks to `test/`, so the wavs land in `audio/test/`.

## Clips in the review-window pictures

These stay in `data/raw/` and are not in git. The pictures made from them are in `docs/images/`.

- English close-up: Wikitongues, "Sam speaking English", recorded in Cape Town during Wikimania 2018. Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sam_speaking_English.webm. Author: Bogreudell. The local file is `data/raw/english_speaker/sam-wikimania.mp4`, a 3.5 second stretch. The pictures are `docs/images/review-closeup.png`, `docs/images/review-footage.gif`, and `docs/images/review-advanced.png`. On this stretch the Lips row matches the Sound row.
- Spanish close-up: Wikitongues, "Andrea speaking Spanish", recorded in New York City in 2017. Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Andrea_speaking_Spanish.webm. Author: Bogreudell. The local file is `data/raw/lip_videos/spanish.webm`. The picture is `docs/images/review-spanish-lips.gif`, a 7.1 second stretch. On this stretch the Lips row matches the spoken words, and every lip percentage is between 89% and 99%.
- Arabic close-up: Wikitongues, "Mahmoud speaking Iraqi Arabic", recorded in Cape Town during Wikimania 2018. Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Mahmoud_speaking_Iraqi_Arabic.webm. Author: Bogreudell. The local file is `data/raw/arabic_speaker/mahmoud-wikimania.webm`. The picture is `docs/images/review-arabic-lips.gif`, a 7.1 second stretch. On this stretch the Lips row reads "2003 مرة المشاكل صعبة كثير وكذلك قبل 2003", and every lip percentage is between 48% and 93%.
- Chinese close-up: Wikitongues, "Ying speaking Henan Chinese". Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Ying_speaking_Henan_Chinese.webm. Authors: Wikitongues and Ying Li. The local file is `data/raw/chinese_speaker/ying-henan-20s.mp4`. The picture is `docs/images/review-chinese-lips.gif`, a 1.9 second stretch. On this stretch the Lips row reads "也有很多不一样的地方", and every lip percentage is between 55% and 96%. Translation into English was off.
- English sound-only pictures: `docs/images/review-sound-landscape.png` and `docs/images/review-sound-landscape.gif` use the clean spoken clip whose words are "The birch canoe slid on the smooth planks. Please put the lamp beside the window. We were away a year ago." `docs/images/review-sound-poor.png` uses a poor recording whose words read "No more sheets of it on this line of arms, and being made alive."
- Chinese lip reading was also checked on other clips in `data/raw/chinese_speaker/`. On those clips the lip words differed from the sound. Chinese lip words are often wrong, and the transcript keeps the words from the sound.
- Russian sound-only animation: FLEURS `ru_ru` test clip `5930370575953304897.wav`, CC BY 4.0. The local file is `data/raw/fleurs_ru_ru/audio/test/5930370575953304897.wav`. The picture is `docs/images/review-russian.gif`. Whisper `small` wrote the words. Translation into English was on. The English line reads "The surface of the moon is made of rocks and dust. The top layer of the moon is called the crust." Every word percentage is between 75% and 100%.
- Chinese sound-only animation: FLEURS `cmn_hans_cn` test clip `11432051235656569325.wav`, CC BY 4.0. The local file is `data/raw/fleurs_cmn_hans_cn/audio/test/11432051235656569325.wav`. The picture is `docs/images/review-chinese.gif`. Whisper `small` wrote the characters. Translation into English was on. The English line reads "But the birds are still very much like the dinosaurs." Every character percentage is between 86% and 99%.
- Arabic sound-only animation: FLEURS `ar_eg` test clip `16518100455543868658.wav`, CC BY 4.0. The local file is `data/raw/fleurs_ar_eg/audio/test/16518100455543868658.wav`. The picture is `docs/images/review-arabic.gif`. Whisper `large-v3-turbo` wrote the words. Translation into English was on. The English line reads "The Internet brings together elements of both mass and personal communication." Every word percentage is between 93% and 100%.
- The Russian footage animation is not in the README. The Russian source is Wikitongues, "Amir speaking Russian and Hebrew", CC BY-SA 4.0, `data/raw/russian_speaker/amir-footage.mp4`. Russian lip reading is still off. The earlier Chinese footage source is China News Service, He Yujuan, CC BY 3.0, `data/raw/chinese_speaker/heyujuan-footage.mp4`. On that clip the lip words differed from the sound. The README footage animations are the English, Spanish, Arabic, and Chinese stretches where the Lips row stays filled and above the red cutoff.

## Synthetic

- `data/synthetic/`: text-to-speech of Harvard sentences (IEEE 1969, public domain) with babble noise. Made by `tools/make_synthetic_testset.py` (`say` on macOS, `espeak-ng` on Linux).
- `data/smoke/`: a few synthetic clips wrapped in mp4/mov/mkv to test file handling. Made by `tools/make_test_videos.py`.

`tools/make_synthetic_testset.py` speaks 40 Harvard sentences. The measured set used macOS `say`. Target voices rotate through Samantha, Daniel, Karen, Moira, Rishi, and Tessa. Babble is four of Fred, Reed, Shelley, Albert, Flo, and Eddy, mixed at +10, +5, 0, and −5 dB, plus a clean copy. On Linux the tool uses `espeak-ng` voices instead. Those Linux clips were not the set the confidence model was fitted on. 200 files, in `data/synthetic/<condition>/s000.wav` through `s039.wav`, each with a `.txt`. Number words were avoided so a digit-versus-word spelling would not be scored as an error.

These voices are cleaner and more regular than a meeting. Treat the synthetic error as a lower bound on how badly a raw Whisper probability misbehaves, and fit the real calibration on AMI together with this set. The noise-aware model was fitted on half of AMI + synthetic + GRID (5,887 words) and tested on the other half (6,482 words). One global curve made the −5 dB condition worse (confidence error 0.254 to 0.411). The 10-feature model brought that condition to 0.075.

`data/smoke/` is a handful of those clean sentences wrapped as `h264_aac.mp4`, `pcm.mov`, `aac_44k_stereo.mkv`, plus a silent `no_audio.mp4`, to check that the file readers work.

## Models

| Model | Used for | Licence / terms | Source |
|---|---|---|---|
| Whisper `small` via faster-whisper (CTranslate2 conversion) | sound → text | MIT | huggingface.co/Systran/faster-whisper-small |
| Whisper `large-v3-turbo` via faster-whisper | Arabic sound → text, when the speech model is left at the default | MIT | huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo |
| ARTPARK-IISc/whisper-small-vaani-hindi | Hindi sound → text | Apache-2.0 | huggingface.co/ARTPARK-IISc/whisper-small-vaani-hindi |
| Chingkheinganba/meiteilon-stt | Manipuri sound → Meitei Mayek text | Apache-2.0 | huggingface.co/Chingkheinganba/meiteilon-stt |
| hf-audio/omniasr-ctc-1b-v2 processor files | audio preparation for the Manipuri model | Apache-2.0 | huggingface.co/hf-audio/omniasr-ctc-1b-v2 |
| billingsmoore Tibetan Whisper small checkpoints | Lhasa, Amdo, Kham, and Shigatse sound → text | Apache-2.0 | huggingface.co/collections/billingsmoore/tibetan-asr |
| mohdali1/whisper-small-balti | Balti sound → text | Apache-2.0 | huggingface.co/mohdali1/whisper-small-balti |
| facebook/mms-1b-all | Dzongkha, Ladakhi, Sherpa, and Chakhar sound → text | CC-BY-NC 4.0 | huggingface.co/facebook/mms-1b-all |
| facebook/nllb-200-distilled-600M | sound transcript → English | CC-BY-NC 4.0 | huggingface.co/facebook/nllb-200-distilled-600M |
| Blgn94/whisper-small-mn-v2 | Khalkha Mongolian sound → text | Apache-2.0 | huggingface.co/Blgn94/whisper-small-mn-v2 |
| kibaraki/wav2vec2-large-xlsr-53-shinekhen-buryat | Buryat sound → text | See the model card | huggingface.co/kibaraki/wav2vec2-large-xlsr-53-shinekhen-buryat |
| tugstugi/wav2vec2-large-xlsr-53-kalmyk | Kalmyk sound → text | See the model card | huggingface.co/tugstugi/wav2vec2-large-xlsr-53-kalmyk |
| facebook/wav2vec2-base-960h | forced alignment of word times | Apache-2.0 | huggingface.co/facebook/wav2vec2-base-960h |
| Silero VAD (bundled with faster-whisper) | speech detection | MIT | github.com/snakers4/silero-vad |
| MediaPipe Face Landmarker | face tracking, mouth points | Apache-2.0 | storage.googleapis.com/mediapipe-models |
| Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base.pth` | lip reading | Code Apache-2.0; weights inherit training-data terms (LRS2 and LRS3: BBC/TED, research-only; VoxCeleb2; AVSpeech) | github.com/mpc001/auto_avsr; downloaded from huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base, MD5 49f770f2… matches the README's published prefix 49f77 |
| Auto-AVSR audio-visual `model.safetensors` | optional English audio-visual reading | Same training-data terms as the visual weights | huggingface.co/nguyenvulebinh/auto_avsr_av_trlrwlrs2lrs3vox2avsp_base, MD5 prefix 69b75. Fetched only with `tools/setup_models.py --av`. |
| USR 2.0 Huge `huge_high_resource_lrs2lrs3vox2avsp.pth` | optional English lip reading, and lips with sound | Code and weights follow the USR 2.0 release. Training data is LRS2, LRS3, VoxCeleb2, and AVSpeech. | github.com/ahaliassos/usr2. `tools/setup_models.py --usr2` clones the code. The checkpoint is placed at `models/usr2/`. |
| AV-HuBERT Large `large_noise_pt_noise_ft_433h.pt` | optional lips with sound for heavy babble | Code MIT. Weights follow the AV-HuBERT release and its training-data terms. | github.com/facebookresearch/av_hubert. `tools/setup_models.py --avhubert` clones the code. The checkpoint is placed at `models/avhubert/`. |
| CNVSRC 2023 multi-speaker baseline `model_avg_last5_cncvs_cnvsrc-multi.pth` | Chinese lip-reading fallback | Code and weights: non-commercial, comparative or benchmarking use. Published multi-speaker score: 58.37% characters wrong. | github.com/DataoceanAI/CNVSRC2023Baseline, commit `91f85db`; weights from huggingface.co/DataoceanAI/CNVSRC2023Baseline |
| ViSpeR visual base `visper_vsr_base.pth` | Spanish, French, Arabic, and Chinese lip reading | Code and weights: CC BY-NC. Published visual scores: Spanish 39.4% words wrong, French 29.8%, Arabic 47.8%, Chinese 51.3% characters wrong. | github.com/YasserdahouML/visper, commit `772fe46`; weights from huggingface.co/tiiuae/visper |
| SpeechBrain spkrec-ecapa-voxceleb | voiceprints for speaker labels | Apache-2.0 (trained on VoxCeleb) | huggingface.co/speechbrain/spkrec-ecapa-voxceleb |
| SpeechBrain metricgan-plus-voicebank | noise-removal experiment only | Apache-2.0 | huggingface.co/speechbrain/metricgan-plus-voicebank |

Fitted by this project: `models/confidence_small.json` (sound confidence) and `models/confidence_vsr.json` (lip confidence), from AMI, GRID and synthetic clips.

The Auto-AVSR citation: Ma, P., Haliassos, A., Fernandez-Lopez, A., Chen, H., Petridis, S., Pantic, M. (2023). Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels. ICASSP 2023.

## Weights that run in the program

`tools/setup_models.py` is how a new machine gets these. The git repository keeps only the two fitted confidence files.

| Weight | File or cache | What it does here |
|---|---|---|
| Whisper `small`, CTranslate2 conversion | Hugging Face `Systran/faster-whisper-small`, cached on first use | Sound to text. The size every measured number uses. MIT. |
| wav2vec2 base, 960 hours | `facebook/wav2vec2-base-960h` | English forced alignment after Whisper. Apache-2.0. |
| Silero voice-activity detector | Inside the faster-whisper package | Speech regions inside Whisper, and the speech share in the quality gate. MIT. |
| MediaPipe Face Landmarker | `models/mediapipe/face_landmarker.task` (3.6 MB, float16) | Up to four faces, 478 points, the four points Auto-AVSR wants (eyes, nose, mouth). Apache-2.0. |
| YuNet face detector | `models/yunet/face_detection_yunet_2023mar.onnx` (228 KB) | Finds a small face so the landmarker can read it inside a crop. MIT. SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. |
| Auto-AVSR mean face | `models/auto_avsr/20words_mean_face.npy` | The average face the mouth crop is warped onto. Copied from the Auto-AVSR checkout at commit `182b628`. |
| Auto-AVSR visual base | `models/auto_avsr/vsr_trlrs2lrs3vox2avsp_base.pth` (955 MB) | Lip reading. 25 fps, 96×96 grey mouth, 40 ms CTC frames. Authors report 20.3% word error on LRS3. MD5 on this copy starts `49f770f2`. |
| CNVSRC 2023 multi-speaker baseline | `models/cnvsrc/model_avg_last5_cncvs_cnvsrc-multi.pth` (963 MB) | Chinese lip-reading fallback. Published multi-speaker score: 58.37% characters wrong. Non-commercial. Code is `third_party/cnvsrc` at commit `91f85db`. SHA-256 `2bb457b96935efb8505c2386e64f61f1f55293d70de311a61fd35210a5ecfd85`. |
| ViSpeR visual base | `models/visper/visper_vsr_base.pth` (1.1 GB) | Spanish, French, Arabic, and Chinese lip reading. CC BY-NC. Code is `third_party/visper` at commit `772fe46`. SHA-256 `d6b45e0a9988ae3e747496dd0f24c7b3f5e019358e743df8e66579a38e755608`. |
| ECAPA-TDNN voiceprint | `speechbrain/spkrec-ecapa-voxceleb` | Speaker labels. Apache-2.0 code, trained on VoxCeleb. Threshold 0.8 was tuned on half the AMI clips and scored 91.7% of words on the other 21 clips. |
| Light-ASD | `models/light_asd/pretrain_AVA_CVPR.model` (4.0 MB) | Which face is speaking, used to link a speaker to a face. MIT. SHA-256 `d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317`. On 27 clips the talking/silent AUC was 0.91, against 0.72 for mouth-opening spread. Report: `docs/checks/asd_check.txt`. |
| VisualVoice | `models/visualvoice/` (facial, lipreading, unet; about 254 MB) | `--separate`. CC BY-NC. Code is `third_party/VisualVoice` at commit `e57e126`. Report: `docs/checks/separation_check.txt`. |

The lip-reading file was taken from `huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base` because the official Google Drive copy refused an automated download. The code that runs it is the Auto-AVSR checkout (`third_party/auto_avsr`, Apache-2.0), which `setup_models.py` clones at `182b628`. The weights inherit the terms of LRS2, LRS3, VoxCeleb2, and AVSpeech. Those sets are largely research-only. Commercial use has to be settled first.

Whisper, wav2vec2, and ECAPA land in the Hugging Face cache (`~/.cache/huggingface`) and, for ECAPA, as links under `models/hf/spkrec-ecapa-voxceleb`. Copy `models/` and that cache together when moving the project. The two confidence files do not need a download.

## Weights fitted on this footage

These two files are in git. They are logistic regressions, not speech models.

`models/confidence_small.json` turns Whisper's raw probability into the percentage written on each sound word. Ten features: the word's logit, the weaker neighbour, the segment's average log-probability, no-speech score, and compression, log duration, the word's level above the noise floor, the clip's signal-to-noise ratio, the product of logit and that ratio, and the character count. A gradient-boosted model ranked words a little better and was less honest on the small groups, so the logistic model is the one that shipped. Held-out confidence error on the AMI clips is about 0.017.

`models/confidence_vsr.json` does the same for a lip-read word. Features are the decoder logits, the CTC posterior on the word's frames, token and character counts, how much of the window had a face, mouth motion, and the window's mean decoder score. On AMI picture-only clips the raw lip probabilities were wildly high (confidence error 0.42) and the fitted model brought that to about 0.019, which is why lip words come out with low percentages and do not look like sound words.

Both were fitted on one half of the clips and judged on the other half. Fitting a new Whisper size means a new `models/confidence_<size>.json` from `tools/fit_confidence.py` on the same footage.

## Weights used once, and left out of the path

`speechbrain/metricgan-plus-voicebank` (Fu et al., MetricGAN+, Interspeech 2021) was run as a denoiser in front of Whisper, including a mix of 30% of the original audio. `noisereduce` was run the same way. On the AMI room microphone, word error went from 36.8% with the raw audio to 46.9% (noisereduce) and 88.5% (MetricGAN+). The only gain was MetricGAN+ mixed back with the original, on 40 short synthetic clips at 0 dB. A later Linux check mixed six LibriSpeech clips with DEMAND noise, a table fan, and an air-conditioner hum (`docs/checks/eq_noise_check_0db.txt`). At 0 dB the untouched mixes were 5.5% words wrong, noisereduce 11.8%, and MetricGAN+ 13.6%. A 100 Hz high-pass scored 4.5%. Denoising stays off for transcription. The high-pass stays out of the default path. `cwlib/enhance.py` remains for audio someone wants to listen to. The MetricGAN+ links under `models/hf/metricgan-plus-voicebank` are that experiment, not a runtime dependency.

DeepFilterNet was the denoiser the research notes preferred. It did not build on the development Mac (Python 3.14, an old NumPy pin), so it was never run on this footage.

## Weights named in the plan and not on the default path

- Whisper `large-v3` and `large-v3-turbo` can be chosen in Advanced, or with `--model`. `small` stays the default. On the later CUDA assessment, `large-v3-turbo` was the best of these sizes on clean meeting audio and clean GRID, and `large-v3` was the best on the poor room microphone. There is no fitted confidence file for either size, so those words keep the model's own probability. `medium` is not offered in Advanced.
- pyannote speaker diarisation. It was the original Phase 7 plan. It needs a Hugging Face account and accepted model terms. ECAPA clustering was used instead. pyannote would be the upgrade for two people talking at once. It does not replace the face link.
- The Auto-AVSR audio-visual checkpoint can be chosen in Advanced. It stays off by default. Its word scores are the decoder probability. The fitted lip scores stay with the visual reader.
- USR 2.0 Huge can be chosen as the visual lip reader, or as the audio-visual reader for clean speech with a clear face. On the CUDA assessment it was the best lip reader on clean GRID. Its word scores are the decoder probability.
- AV-HuBERT Large can be chosen as the audio-visual reader for heavy background babble. It also needs fairseq. If that runtime is missing, the window says so and uses the chosen visual reader.
- Whisper-Flamingo, mWhisper-Flamingo, Looking to Listen, ROVER, and the sentence-gap correctors. They were read. None of their weights are on the Advanced path. Looking to Listen has no official weights.

## What is on disk, and what git carries

On the machine that holds the project tree, `data/` is about 3 GB: raw AMI and GRID downloads 2.5 GB, candidates 189 MB, `data/real` 167 MB, GRID 37 MB, synthetic 20 MB, noisy GRID 18 MB, excluded 11 MB, face-debug video 2.4 MB, smoke clips 260 KB. `models/auto_avsr` is 955 MB and `models/mediapipe` is 3.6 MB.

Git carries the program, the tests, the notes, and `models/confidence_small.json` and `models/confidence_vsr.json`. `.gitignore` leaves out `data/`, `models/*` except those two JSON files, `third_party/`, and `.venv/`. AMI and FLEURS require credit if clips or results derived from them are shared. GRID is research use. The lip-reading weights are research-only training data. That is why none of those files were pushed.
