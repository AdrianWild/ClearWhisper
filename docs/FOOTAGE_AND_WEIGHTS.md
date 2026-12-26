# Footage and weights

What was actually used to build and measure ClearWhisper, why each set was allowed to decide something, and where the weight files live. Licences and download links are in `docs/DATA_SOURCES.md`. The clips and the weight files stay out of the git repository.

The measured numbers in `docs/PLAN.md` come from these sets. The review-window candidates were looked at by eye and were kept out of those reports. Public G20 sessions that resemble the distant, poor, and silent conditions are listed in `docs/notes/G20_CONFERENCES.md`. World Economic Forum panels and European Central Bank press conferences are in `docs/notes/WEF_ECB.md`. Those recordings are not part of the measured set, and the files are not in this repository.

## Why public corpora

The plan started from hand-transcribed video of the kind ClearWhisper would be used on. Public corpora were used instead, because they already have human transcripts and word times, and because the same clips can be shared as a method (`tools/import_ami.py`, `tools/import_grid.py`) without putting the recordings in git.

Three jobs were split across different footage on purpose.

- Meetings, for how wrong the words are when people overlap, talk quietly, and sit off camera.
- Front-facing lab sentences, for word timing and for lip reading when the mouth is large and square to the camera.
- Synthetic speech at a known noise level, for the confidence model. Real meetings do not come with a labelled signal-to-noise ratio.

## AMI meetings, the measured set

Source: the AMI Meeting Corpus, Carletta et al., MLMI 2005. Manual annotations v1.6.2. CC BY 4.0. Meetings downloaded into `data/raw/ami/`: ES2004a, IS1009a, TS3003a, each with Mix-Headset audio, the Array1-01 room microphone, and Closeup1–4 video.

`tools/import_ami.py` cuts each meeting at pauses into about one minute, and for each minute takes the close-up of whoever talks most. Fillers (um, uh, hmm, and the rest of that list in the importer) and cut-off words are dropped from the reference, because Whisper drops them and they would otherwise count as errors. AMI's word times are themselves a forced alignment of the human transcript, so a timing error of a few tens of milliseconds can belong to the reference.

What is in `data/real/` now:

| Folder | Clips | What it is |
|---|---|---|
| `clean/` | 42 | Same picture, Mix-Headset (close microphones mixed). ES2004a 14, IS1009a 10, TS3003a 18. |
| `poor_audio/` | 42 | The same 42 minutes with Array1-01, the distant room microphone. |
| `no_audio/` | 4 | Picture only, and only where one person says at least 85% of the words. ES2004a_01, ES2004a_02, ES2004a_06, IS1009a_02. |

Each clip has a `.txt` reference and a `.ref_words.json` of word times relative to the clip.

This set is the accuracy baseline. On Whisper `small`, close microphones are about 24.9% of words wrong and 92.5% of the words that were written are right. The room microphone is about 38.9% wrong and 87.4% of written words right. Most of the misses are overlapping talk and quiet backchannels. The noise-aware confidence model, the quality gate, the alignment check, fusion, and the speaker check were all scored on these clips. See `docs/PLAN.md`.

## AMI clips removed from the score

Thirteen no-audio minutes were cut at first. Nine of them are meeting TS3003a, where the chosen speaker is at the whiteboard and off camera, so the face tracker finds nobody. Those nine (`TS3003a_01` through `TS3003a_08`, and `TS3003a_15`) were moved to `data/excluded/no_audio/` and are not in the lip-reading score. Two of the four clips that remain in `data/real/no_audio/` still have the speaker on camera for at least half the frames. Lip-reading numbers for AMI therefore use meeting clips played as picture only, 20 clips where a face is visible at least half the time, rather than the silent folder alone.

## AMI clips for the review window

`data/candidates/` is a second cut of AMI, chosen by what is in the picture. `tools/make_candidates.py` follows one camera instead of whoever talks most. These clips are for trying the review window. They are not part of the reports in `docs/`.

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

Raw video for these extra meetings is in `data/raw/ami/` as well: ES2012a (Closeup1, Closeup4), IS1002b (Closeup2, Closeup4, R), IS1006a (Closeup2–4, L, R).

## GRID

Cooke, Barker, Cunningham, and Shao, JASA 2006. Front-facing talkers reading a fixed sentence pattern ("bin blue at F 2 now"), with word alignments at 25 kHz sample units. The official site says the corpus is freely available for research use. Talkers s1 and s4, normal-quality video. `tools/import_grid.py` draws 40 clips per talker with seed 0, into `data/grid/s1` and `data/grid/s4` (80 clips). Each clip keeps the original `.mpg`, a `.txt`, and `.ref_words.json`.

GRID is lab speech with a tiny vocabulary, so it is kept out of `data/real/`. It is the set where word timing can be checked against a real alignment (middle words were already 92% within 0.1 s before wav2vec2 retiming), where the mouth crop can be checked by eye (100% face coverage, centred mouths), and where the lip reader has a fair chance: 66% and 76% of words wrong for the two talkers, against 139% on AMI. The 0.04 s widening of aligned words, and the lip-reader's 0.10 s lead and 0.25 s tail, were tuned here.

## GRID with babble

`tools/make_noisy_grid.py` takes those 80 clips and mixes TTS babble into the sound at 0 dB and at −5 dB. The measured babble set was made with macOS `say`. On Linux the same tool uses `espeak-ng`, and those clips are a separate set. The picture is unchanged. Output: `data/grid_noisy/babble_+0dB` and `data/grid_noisy/babble_-5dB`, 40 clips in each (20 from each talker).

This is the only set where the lips are clear and the sound is known to be bad. Fusion helps at 0 dB (78% of words wrong from sound, 70% from lips, 63% combined). At −5 dB, lips alone (70%) beat the combined output (86%), because the quality gate still trusts some sound stretches. AMI fusion does not move the meeting numbers, which is the honest result when the mouths are small and a headset sometimes covers them.

## Synthetic Harvard sentences

`tools/make_synthetic_testset.py` speaks 40 Harvard sentences (IEEE 1969, public domain). The measured set used macOS `say`. Target voices rotate through Samantha, Daniel, Karen, Moira, Rishi, and Tessa. Babble is four of Fred, Reed, Shelley, Albert, Flo, and Eddy, mixed at +10, +5, 0, and −5 dB, plus a clean copy. On Linux the tool uses `espeak-ng` voices instead. Those Linux clips were not the set the confidence model was fitted on. 200 files, in `data/synthetic/<condition>/s000.wav` through `s039.wav`, each with a `.txt`. Number words were avoided so a digit-versus-word spelling would not be scored as an error.

These voices are cleaner and more regular than a meeting. The script says so: treat the synthetic error as a lower bound on how badly a raw Whisper probability misbehaves, and fit the real calibration on AMI together with this set. The noise-aware model was fitted on half of AMI + synthetic + GRID (5,887 words) and tested on the other half (6,482 words). One global curve made the −5 dB condition worse (confidence error 0.254 to 0.411). The 10-feature model brought that condition to 0.075.

`data/smoke/` is a handful of those clean sentences wrapped as `h264_aac.mp4`, `pcm.mov`, `aac_44k_stereo.mkv`, plus a silent `no_audio.mp4`, to check that the file readers work. Made by `tools/make_test_videos.py`.

## Weights that run in the program

`tools/setup_models.py` is how a new machine gets these. The git repository keeps only the two fitted confidence files.

| Weight | File or cache | What it does here |
|---|---|---|
| Whisper `small`, CTranslate2 conversion | Hugging Face `Systran/faster-whisper-small`, cached on first use | Sound to text. The size every measured number uses. MIT. |
| wav2vec2 base, 960 hours | `facebook/wav2vec2-base-960h` | English forced alignment after Whisper. Apache-2.0. |
| Silero voice-activity detector | Inside the faster-whisper package | Speech regions inside Whisper, and the speech share in the quality gate. MIT. |
| MediaPipe Face Landmarker | `models/mediapipe/face_landmarker.task` (3.6 MB, float16) | Up to four faces, 478 points, the four points Auto-AVSR wants (eyes, nose, mouth). Apache-2.0. |
| YuNet face detector | `models/yunet/face_detection_yunet_2023mar.onnx` (228 KB) | Finds a small face so the landmarker can read it inside a crop. MIT. SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. |
| Auto-AVSR mean face | `models/auto_avsr/20words_mean_face.npy` | The average face the mouth crop is warped onto. Copied from the Auto-AVSR checkout at commit `182b628`, not a network trained here. |
| Auto-AVSR visual base | `models/auto_avsr/vsr_trlrs2lrs3vox2avsp_base.pth` (955 MB) | Lip reading. 25 fps, 96×96 grey mouth, 40 ms CTC frames. Authors report 20.3% word error on LRS3. MD5 on this copy starts `49f770f2`, which matches the prefix `49f77` published in the Auto-AVSR README. |
| CNVSRC 2023 multi-speaker baseline | `models/cnvsrc/model_avg_last5_cncvs_cnvsrc-multi.pth` (963 MB) | Chinese lip reading. Published multi-speaker score: 58.37% characters wrong. Non-commercial. Code is `third_party/cnvsrc` at commit `91f85db`. SHA-256 `2bb457b96935efb8505c2386e64f61f1f55293d70de311a61fd35210a5ecfd85`. |
| ECAPA-TDNN voiceprint | `speechbrain/spkrec-ecapa-voxceleb` | Speaker labels. Apache-2.0 code, trained on VoxCeleb. Threshold 0.8 was tuned on half the AMI clips and scored 91.7% of words on the other 21 clips. |
| Light-ASD | `models/light_asd/pretrain_AVA_CVPR.model` (4.0 MB) | Which face is speaking, used to link a speaker to a face. MIT. SHA-256 `d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317`. On 27 clips the talking/silent AUC was 0.91, against 0.72 for mouth-opening spread. Report: `docs/checks/asd_check.txt`. |
| VisualVoice | `models/visualvoice/` (facial, lipreading, unet; about 254 MB) | `--separate`. CC BY-NC. Code is `third_party/VisualVoice` at commit `e57e126`. Report: `docs/checks/separation_check.txt`. |

The lip-reading file was taken from `huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base` because the official Google Drive copy refused an automated download. The code that runs it is the Auto-AVSR checkout (`third_party/auto_avsr`, Apache-2.0), which `setup_models.py` clones at `182b628`. The weights inherit the terms of LRS2, LRS3, VoxCeleb2, and AVSpeech. Those sets are largely research-only. The phase note records that the file was used for measurement while ClearWhisper was not being sold, and that commercial use has to be settled first.

Whisper, wav2vec2, and ECAPA land in the Hugging Face cache (`~/.cache/huggingface`) and, for ECAPA, as links under `models/hf/spkrec-ecapa-voxceleb`. On the machine where the measurements were run, that cache belonged to the account `/Users/user`. Copy `models/` and that cache together when moving the project. The two confidence files do not need a download.

## Weights fitted on this footage

These two files are in git. They are logistic regressions, not speech models.

`models/confidence_small.json` turns Whisper's raw probability into the percentage written on each sound word. Ten features: the word's logit, the weaker neighbour, the segment's average log-probability, no-speech score, and compression, log duration, the word's level above the noise floor, the clip's signal-to-noise ratio, the product of logit and that ratio, and the character count. A gradient-boosted model ranked words a little better and was less honest on the small groups, so the logistic model is the one that shipped. Held-out confidence error on the AMI clips is about 0.017.

`models/confidence_vsr.json` does the same for a lip-read word. Features are the decoder logits, the CTC posterior on the word's frames, token and character counts, how much of the window had a face, mouth motion, and the window's mean decoder score. On AMI picture-only clips the raw lip probabilities were wildly high (confidence error 0.42) and the fitted model brought that to about 0.019, which is why lip words come out with low percentages and do not look like sound words.

Both were fitted on one half of the clips and judged on the other half. Fitting a new Whisper size means a new `models/confidence_<size>.json` from `tools/fit_confidence.py` on the same footage.

## Weights used once, and left out of the path

`speechbrain/metricgan-plus-voicebank` (Fu et al., MetricGAN+, Interspeech 2021) was run as a denoiser in front of Whisper, including a mix of 30% of the original audio. `noisereduce` was run the same way. On the AMI room microphone, word error went from 36.8% with the raw audio to 46.9% (noisereduce) and 88.5% (MetricGAN+). The only gain was MetricGAN+ mixed back with the original, on 40 short synthetic clips at 0 dB. A later Linux check mixed six LibriSpeech clips with DEMAND noise, a table fan, and an air-conditioner hum (`docs/checks/eq_noise_check_0db.txt`). At 0 dB the untouched mixes were 5.5% words wrong, noisereduce 11.8%, and MetricGAN+ 13.6%. A 100 Hz high-pass scored 4.5%. Denoising stays off for transcription. The high-pass stays out of the default path. `cwlib/enhance.py` remains for audio someone wants to listen to. The MetricGAN+ links under `models/hf/metricgan-plus-voicebank` are that experiment, not a runtime dependency. The LibriSpeech, DEMAND, fan, and hum files stay in `data/raw/`.

DeepFilterNet was the denoiser the research notes preferred. It did not build on the development Mac (Python 3.14, an old NumPy pin), so it was never run on this footage.

## Weights named in the plan and not downloaded

- Whisper `large-v3` and `large-v3-turbo` can be chosen in Advanced, or with `--model`. `small` stays the default. On the later CUDA assessment, `large-v3-turbo` was the best of these sizes on clean meeting audio and clean GRID, and `large-v3` was the best on the poor room microphone. There is no fitted confidence file for either size, so those words keep the model's own probability. `medium` is not offered in Advanced.
- pyannote speaker diarisation. It was the original Phase 7 plan. It needs a Hugging Face account and accepted model terms. ECAPA clustering was used instead. pyannote would be the upgrade for two people talking at once. It does not replace the face link.
- The Auto-AVSR audio-visual checkpoint can be chosen in Advanced. It stays off by default. Its word scores are the decoder probability. The fitted lip scores stay with the visual reader.
- USR 2.0 Huge can be chosen as the visual lip reader, or as the audio-visual reader for clean speech with a clear face. The checkpoint is `models/usr2/huge_high_resource_lrs2lrs3vox2avsp.pth`, and the code is cloned by `tools/setup_models.py --usr2`. On the CUDA assessment it was the best lip reader on clean GRID. Its word scores are the decoder probability.
- AV-HuBERT Large `large_noise_pt_noise_ft_433h.pt` can be chosen as the audio-visual reader for heavy background babble. The checkpoint is `models/avhubert/large_noise_pt_noise_ft_433h.pt`, and the code is cloned by `tools/setup_models.py --avhubert`. It also needs fairseq. If that runtime is missing, the window says so and uses the chosen visual reader.
- Whisper-Flamingo, mWhisper-Flamingo, Looking to Listen, ROVER, and the sentence-gap correctors in the README. They were read. None of their weights are on the Advanced path. Looking to Listen has no official weights.

## What is on disk, and what git carries

On the machine that holds the project tree, `data/` is about 3 GB: raw AMI and GRID downloads 2.5 GB, candidates 189 MB, `data/real` 167 MB, GRID 37 MB, synthetic 20 MB, noisy GRID 18 MB, excluded 11 MB, face-debug video 2.4 MB, smoke clips 260 KB. `models/auto_avsr` is 955 MB and `models/mediapipe` is 3.6 MB. A later Linux check added the FLEURS French test download in `data/raw/fleurs_fr/`, about 764 MB with the archive and the unpacked wavs. That check scored 40 read-speech clips with Whisper `small` and language French. Words wrong were 25.0%. The report is `docs/checks/french_pack_check.txt`. The English confidence file was not used on those clips. A further check downloaded the FLEURS test splits for English, Arabic, Chinese, Russian, Spanish, and Hindi, and scored the same 40 sentence IDs in each language. Words wrong were English 5.4%, Spanish 5.5%, Russian 8.9%, French 20.1%, Arabic 35.3%, and Hindi 56.4%. Chinese was 9.0% characters wrong after Traditional characters were converted to Simplified. The summary is `docs/checks/language_pack_check.txt`.

Git carries the program, the tests, the notes, and `models/confidence_small.json` and `models/confidence_vsr.json`. `.gitignore` leaves out `data/`, `models/*` except those two JSON files, `third_party/`, and `.venv/`. AMI and FLEURS require credit if clips or results derived from them are shared. GRID is research use. The lip-reading weights are research-only training data. That is why none of those files were pushed.
