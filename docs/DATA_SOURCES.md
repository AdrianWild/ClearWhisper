# Test data sources

ClearWhisper's own code is licensed in `LICENSE`: non-commercial use is allowed, and commercial use needs a paid licence from the copyright holder. The dataset and weight terms below are separate. A paid licence for the code does not change them.

Raw downloads are in `data/raw/` (not to be redistributed with the code). Imported test clips are in `data/real/` and `data/grid/`. Which clips were scored, which were only for the review window, and what each weight file was for: `docs/FOOTAGE_AND_WEIGHTS.md`.

## AMI Meeting Corpus

- Meetings used: ES2004a, IS1009a, TS3003a (Mix-Headset and Array1-01 audio, Closeup1–4 video, manual annotations v1.6.2).
- Source: https://groups.inf.ed.ac.uk/ami/download/
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0), covering the corpus and its annotations: https://groups.inf.ed.ac.uk/ami/corpus/license.shtml. Credit is required if clips or results derived from them are shared.
- Participants consented to recording for research: https://groups.inf.ed.ac.uk/ami/corpus/ethicsandconsent.shtml
- Citation: Carletta, J. et al. (2005). The AMI Meeting Corpus: A Pre-Announcement. Machine Learning for Multimodal Interaction (MLMI 2005).
- Import: `tools/import_ami.py`. References leave out fillers (um, uh, hmm…) and cut-off words.

## Hand-picked candidates (`data/candidates/`)

Extra AMI clips chosen by what is in the picture, for trying things in the review window. Not part of the measured test sets in `data/real/`, so the reports in `docs/` are unaffected.

- Meetings: IS1006a (Closeup2–4, L, R), IS1002b (Closeup2, Closeup4, R), ES2012a (Closeup1, Closeup4), each with Mix-Headset and Array1-01 audio. Same source, licence (CC BY 4.0) and citation as above.
- Folders: `male_mustache`, `male_grey_mustache_beard`, `male_beard_glasses`, `male_stubble_curly_hair`, `male_clean_shaven`, `conference_two_people` (side cameras showing two people at the table). Each has `clean/`, `poor_audio/` (distant room mic) and `no_audio/` versions of the same clips, with reference transcripts.
- Made by `tools/make_candidates.py <meeting> --camera <camera> --label <folder>`; three clips per camera, the stretches where that person (or, for a wide camera, the room) talks most.

## GRID audiovisual sentence corpus

- Talkers used: s1, s4 (normal-quality video, word alignments); 40 random clips each.
- Source: https://spandh.dcs.shef.ac.uk/gridcorpus/
- Terms: "freely available for research use" (official site). No other licence was found on the site, so check before using it outside research.
- Citation: Cooke, M., Barker, J., Cunningham, S., Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. JASA 120(5), 2421–2424.
- Import: `tools/import_grid.py`.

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

- Use: read-speech clips for the language checks. `tools/eval_french.py` scored French's own first 40 sentences and wrote `docs/checks/french_pack_check.txt`. `tools/eval_language.py --all` scored 40 sentence IDs that English, French, Arabic, Chinese, Russian, Spanish, and Hindi all have, and wrote `docs/checks/language_pack_check.txt`. The check is read speech. It is not a meeting and not a noisy street.
- Source: https://huggingface.co/datasets/google/fleurs, test split. Language folders: `en_us`, `fr_fr`, `ar_eg`, `cmn_hans_cn`, `ru_ru`, `es_419`, `hi_in`. Each folder has `test.tsv` and `audio/test.tar.gz`.
- Local copy, not in git: French is in `data/raw/fleurs_fr/`. The other languages are in `data/raw/fleurs_<folder>/`.
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0). Credit is required if clips or results derived from them are shared.
- Citation: Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C., Bapna, A. (2022). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. arXiv:2205.12446.
- Chinese scoring converts Traditional characters to Simplified with `opencc-python-reimplemented`. That package is for the check. It is not required to transcribe.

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
- English sound-only pictures: `docs/images/review-sound-landscape.png` and `docs/images/review-sound-landscape.gif` use the clean spoken clip whose words are "The birch canoe slid on the smooth planks. Please put the lamp beside the window. We were away a year ago." `docs/images/review-sound-poor.png` uses a poor recording whose words read "No more sheets of it on this line of arms, and being made alive."
- Chinese lip reading was checked on Wikitongues clips in `data/raw/chinese_speaker/`. Those lip words differed from the sound. The README pictures show the English stretch where the Lips row matches. Chinese lip words are often wrong, and the transcript keeps the words from the sound.
- Russian sound-only animation: FLEURS `ru_ru` test clip `10669014641440041936.wav`, CC BY 4.0. The local file is `data/raw/fleurs_ru_ru/audio/test/10669014641440041936.wav`. The picture is `docs/images/review-russian.gif`. Whisper `small` wrote the words. Translation into English was off.
- Chinese sound-only animation: FLEURS `cmn_hans_cn` test clip `12920606526708767779.wav`, CC BY 4.0. The local file is `data/raw/fleurs_cmn_hans_cn/audio/test/12920606526708767779.wav`. The picture is `docs/images/review-chinese.gif`. Whisper `small` wrote the characters. Translation into English was off.
- Arabic sound-only animation: FLEURS `ar_eg` test clip `13811922940508003061.wav`, CC BY 4.0. The local file is `data/raw/fleurs_ar_eg/audio/test/13811922940508003061.wav`. The picture is `docs/images/review-arabic.gif`. Whisper `large-v3-turbo` wrote the words. Translation into English was off.
- Russian footage animation: Wikitongues, "Amir speaking Russian and Hebrew", recorded in Cape Town during Wikimania 2018. Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Amir_speaking_Russian_and_Hebrew.webm. Author: Bogreudell. The local source is `data/raw/russian_speaker/amir-wikimania.webm`. The picture uses `data/raw/russian_speaker/amir-footage.mp4`, a 13.4 second stretch. The picture is `docs/images/review-russian-footage.gif`. Whisper `large-v3` wrote the words. Translation into English was off. Lip reading is English and Chinese only, so this mouth was not read.
- Chinese footage animation: China News Service, He Yujuan (何瑜娟) speaking Standard Mandarin, 30 March 2019. Wikimedia Commons, CC BY 3.0. https://commons.wikimedia.org/wiki/File:何瑜娟dressed_in_Gyalrong_costume.webm. The local source is `data/raw/chinese_speaker/heyujuan-cns.webm`. The picture uses `data/raw/chinese_speaker/heyujuan-footage.mp4`, an 11.2 second stretch from 84.3 s. The picture is `docs/images/review-chinese-footage.gif`. Whisper `large-v3` wrote the characters, and they match the burned-in captions. Translation into English was off. The Lips row is the Chinese lip reading. Those lip words differ from the sound, and the transcript keeps the sound words.
- Arabic footage animation: Wikitongues, "Mahmoud speaking Iraqi Arabic", recorded in Cape Town during Wikimania 2018. Wikimedia Commons, CC BY-SA 4.0. https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Mahmoud_speaking_Iraqi_Arabic.webm. Author: Bogreudell. The local source is `data/raw/arabic_speaker/mahmoud-wikimania.webm`. The picture uses `data/raw/arabic_speaker/mahmoud-footage.mp4`, a 12.2 second stretch. The picture is `docs/images/review-arabic-footage.gif`. Whisper `large-v3` wrote the words. Translation into English was off. Lip reading is English and Chinese only, so this mouth was not read.

## Synthetic

- `data/synthetic/`: text-to-speech of Harvard sentences (IEEE 1969, public domain) with babble noise. Made by `tools/make_synthetic_testset.py` (`say` on macOS, `espeak-ng` on Linux).
- `data/smoke/`: a few synthetic clips wrapped in mp4/mov/mkv to test file handling. Made by `tools/make_test_videos.py`.

## Models

| Model | Used for | Licence / terms | Source |
|---|---|---|---|
| Whisper `small` via faster-whisper (CTranslate2 conversion) | sound → text | MIT | huggingface.co/Systran/faster-whisper-small |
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
| Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base.pth` | lip reading | Code Apache-2.0; **weights inherit training-data terms** (LRS2 & LRS3: BBC/TED, research-only; VoxCeleb2; AVSpeech) | github.com/mpc001/auto_avsr (Google Drive); downloaded from huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base, MD5 49f770f2… matches the README's published prefix 49f77 |
| Auto-AVSR audio-visual `model.safetensors` | optional English audio-visual reading | Same training-data terms as the visual weights | huggingface.co/nguyenvulebinh/auto_avsr_av_trlrwlrs2lrs3vox2avsp_base, MD5 prefix 69b75. Fetched only with `tools/setup_models.py --av`. The official release names the checkpoint `avsr_trlrwlrs2lrs3vox2avsp_base.pth`. |
| USR 2.0 Huge `huge_high_resource_lrs2lrs3vox2avsp.pth` | optional English lip reading, and lips with sound | Code and weights follow the USR 2.0 release. Training data is LRS2, LRS3, VoxCeleb2, and AVSpeech. | github.com/ahaliassos/usr2. `tools/setup_models.py --usr2` clones the code. The checkpoint is placed at `models/usr2/`. |
| AV-HuBERT Large `large_noise_pt_noise_ft_433h.pt` | optional lips with sound for heavy babble | Code MIT. Weights follow the AV-HuBERT release and its training-data terms. | github.com/facebookresearch/av_hubert. `tools/setup_models.py --avhubert` clones the code. The checkpoint is placed at `models/avhubert/`. |
| CNVSRC 2023 multi-speaker baseline `model_avg_last5_cncvs_cnvsrc-multi.pth` | Chinese lip reading | Code and weights: non-commercial, comparative or benchmarking use. Published multi-speaker score: 58.37% characters wrong. | github.com/DataoceanAI/CNVSRC2023Baseline, commit `91f85db`; weights from huggingface.co/DataoceanAI/CNVSRC2023Baseline |
| SpeechBrain spkrec-ecapa-voxceleb | voiceprints for speaker labels | Apache-2.0 (trained on VoxCeleb) | huggingface.co/speechbrain/spkrec-ecapa-voxceleb |
| SpeechBrain metricgan-plus-voicebank | noise-removal experiment only | Apache-2.0 | huggingface.co/speechbrain/metricgan-plus-voicebank |

Fitted by this project: `models/confidence_small.json` (sound confidence) and `models/confidence_vsr.json` (lip confidence), from AMI, GRID and synthetic clips.

The Auto-AVSR citation: Ma, P., Haliassos, A., Fernandez-Lopez, A., Chen, H., Petridis, S., Pantic, M. (2023). Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels. ICASSP 2023.

## Noisy GRID (Phase 6 test material)

`data/grid_noisy/`: 40 GRID clips (20 per talker) with TTS babble mixed into the sound at 0 dB and −5 dB, original video kept. Made by `tools/make_noisy_grid.py`.
