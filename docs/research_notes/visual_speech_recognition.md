# Visual-only Speech Recognition (VSR / Automated Lip Reading): State of the Art as of late 2026

Scope note: these numbers come from a time-limited pass of about 17 searches and fetches, done in December 2026. Where only an abstract or a secondary source was available, the finding says so. WER = word error rate (lower is better). "Labeled hours" means transcribed video. Most modern systems also pretrain on unlabeled VoxCeleb2 and AVSpeech video, and some use pseudo-labels from ASR such as Whisper.

## 1. Best current VSR WERs on LRS3 and LRS2, and on in-the-wild video: which models hold them?

### Takeaway
On LRS3, the lowest visual-only WERs reported are:
- About 12.8%, from Google's LP Conformer (2023/ICASSP'24), trained on about 100k hours of private YouTube data.
- 13.2% on LRS3 and 11.7% on LRS2, from FLARE (NeurIPS 2026, preprint October 2026).

Among models trained only on public data, the leaders are:
- USR 2.0 Huge (ICLR 2026): 17.6%.
- Auto-AVSR (ICASSP 2023): 19.1%.
- LLM-decoder systems (VSP-LLM, Llama-AVSR, the diffusion-LLM decoder): 19–25% with 433 h labeled.

Accuracy collapses on harder in-the-wild data. On WildVSR, the best reported results are:
- FLARE: 34.3%.
- USR 2.0 + diffusion LLM: 39.9%.
- Llama-2-13B VSR (TCD): 47.0%.
- Older public models: 73–82% under greedy decoding.

### Cited Findings
**History and early benchmarks (older results)**
- LipNet (Assael et al., Oxford/DeepMind, 2016) was the first end-to-end sentence-level lipreader. It reported 93.4% word accuracy on GRID in v1 and 95.2% in a later version (overlapped-speaker split). GRID is a tiny-vocabulary, fixed-grammar corpus. — [LipNet arXiv 1611.01599](https://arxiv.org/abs/1611.01599v1); [ar5iv v2](https://ar5iv.labs.arxiv.org/html/1611.01599)
- In a historical comparison table, Afouras et al. (TPAMI 2018, "Deep AV speech recognition" on LRS2/LRS3) scored 58.9% WER on LRS3 with 1,519 h labeled. Makino et al. (ASRU 2019, RNN-T) scored 33.6% with 31,000 h of YouTube data. Prajwal et al. (CVPR 2022, sub-word attention) scored 30.7% with 2,676 h. — [Yeo et al. 2026, Table 1, arXiv 2605.28456](https://arxiv.org/html/2605.28456)
- Shillingford et al. (DeepMind, "Large-Scale Visual Speech Recognition", LSVSR, 2018) got 40.9% WER. In the same paper, LipNet and WAS (Watch, Attend and Spell) variants scored 89.8% and 76.8% WER, and professional lipreaders scored 86.4% or 92.9% WER depending on the context they were given. — [arXiv 1807.05162 / ar5iv](https://ar5iv.labs.arxiv.org/html/1807.05162)
- Watch, Listen, Attend and Spell (Chung, Senior, Vinyals, Zisserman, CVPR 2017) introduced the LRS (BBC) dataset, which led to LRS2. LRS3 (TED/TEDx, about 433 h of labeled training video) is the standard English benchmark today. I did not fetch the WLAS paper directly in this pass (see Gaps).

**Large-scale supervised (private data)**
- Serdyuk et al. (Interspeech 2022, ViT front-end) scored 17.0% on LRS3 with 90,000 h of labeled YouTube data. — [arXiv 2605.28456 Table 1](https://arxiv.org/html/2605.28456)
- Chang et al., "Conformers are All You Need for Visual Speech Recognition" (Google, arXiv 2302.10915, ICASSP 2024), scored 12.8% WER on LRS3. It uses a simple linear-projection front-end with a large Conformer and about 100k labeled hours. The authors say a complex visual front-end is unnecessary and that the model "rivals the performance of audio-only models from just four years ago." — [arXiv 2302.10915](https://arxiv.org/abs/2302.10915v2); hours from [arXiv 2605.28456 Table 1](https://arxiv.org/html/2605.28456)

**Public-data systems**
- Auto-AVSR (Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, Pantic, ICASSP 2023) used pseudo-labels from public ASR on VoxCeleb2 and AVSpeech, for 3,448 h in total. It scored 19.1% VSR WER on LRS3 and 0.9% AV-ASR WER. It also found that WER keeps dropping as pseudo-labeled data grows, even though the labels are noisy. — [arXiv 2303.14307](https://arxiv.org/abs/2303.14307); [mpc001 repo](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- The mpc001 multilingual VSR repo reports 26.1% visual-only WER on LRS2, from the older 2022 "VSR for multiple languages" model. A LRS2 figure of 14.6% for Auto-AVSR-type models appears on the SOTA2 aggregator, but I could not verify its setup. — [mpc001 repo](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages); [SOTA2 (unverified)](https://www.sota2.com/research/task/visual-speech-recognition)

**Self-supervised pretraining (433 h labeled LRS3 plus 1,759 h unlabeled LRS3+VoxCeleb2, "Large" models), from the USR 2.0 Table 2**

| Model | LRS3 VSR WER |
|---|---|
| AV-HuBERT (Shi et al., ICLR 2022) | 28.6% |
| VATLM | 28.4% |
| RAVEn (Haliassos et al., ICLR 2023) | 28.2% |
| AV-data2vec | 28.5% |
| Lip2Vec | 26.0% |
| BRAVEn (ICASSP 2024) | 26.6% |
| u-HuBERT | 29.1% |
| USR (NeurIPS 2024) | 22.3% |
| USR 2.0 Large | 21.5% |
| USR 2.0 Huge | 17.6% |

USR 2.0 Huge was trained with LRS2+LRS3 labels plus English VoxCeleb2 and AVSpeech unlabeled. — [arXiv 2602.19316 (USR 2.0, ICLR 2026)](https://arxiv.org/html/2602.19316)

- Low-resource results from the same table (30 h labeled, Large): USR 2.0 23.7%, BRAVEn 30.8%, AV-HuBERT 32.5%. — [arXiv 2602.19316](https://arxiv.org/html/2602.19316)
- USR 2.0 ("Pay Attention to CTC", Haliassos, Mira, Petridis; NatWest AI Research / Imperial) is a single unified model. It reports 17.6% VSR, 0.9% ASR and 0.8% AVSR WER on LRS3. Its main idea is to feed greedy CTC outputs into the decoder as teacher forcing, which halves training time. It also reports that CTC decoding is about 40× faster than autoregressive decoding and more robust to domain shift and long sequences. — [arXiv 2602.19316](https://arxiv.org/abs/2602.19316); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10007058)

**LLM-based VSR (433 h labeled LRS3, AV-HuBERT-Large encoder unless noted)**

| Model | LRS3 VSR WER |
|---|---|
| VSP-LLM (Yeo et al., EMNLP 2024; Llama-2-7B + LoRA) | 25.4% |
| Cappellazzo et al. ICASSP 2025 (Llama-AVSR) | 25.3% |
| Cappellazzo et al. ICASSP 2026 | 24.9% |
| Yuan et al. ICCV 2025 (uses video-level metadata) | 22.0% |
| Diffusion-LLM decoder (Dream-7B), AV-HuBERT encoder | 21.9% |
| Diffusion-LLM decoder (Dream-7B), USR 2.0 Huge encoder (3,305 h unlabeled) | 19.4% |

The diffusion-LLM rows are from Yeo, Kim, Rha, Ro, "Diffusion Large Language Models for Visual Speech Recognition", EMNLP 2026. — [arXiv 2605.28456](https://arxiv.org/html/2605.28456)
- A secondary source puts Llama-AVSR's VSR at 26.9% with an 8B decoder. Llama-AVSR's headline results are audio and audio-visual (ASR 0.79–0.81% and AVSR 0.77% WER on LRS3), not VSR. — [Llama-AVSR arXiv 2409.12319](https://arxiv.org/html/2409.12319v2); [arXiv 2509.14880](https://arxiv.org/html/2509.14880v1)
- "From Hype to Insight" (Trinity College Dublin, arXiv 2509.14880) found that a Llama-2-13B VSR model trained on LRS2+LRS3 scored 24.7% on LRS3 and 47.0% on WildVSR. The authors conclude that LLM gains come "primarily from lexical rather than semantic processing", meaning the LLM acts mostly as a strong language model and is not "understanding" lips. — [arXiv 2509.14880](https://arxiv.org/html/2509.14880v1)
- VALLR (Thomas et al., ICCV 2025) predicts phonemes and then reconstructs words with an LLM. It reports 18.7% WER on LRS3 with only 30 h of labeled video. — [arXiv 2503.21408](https://arxiv.org/pdf/2503.21408); [ICCV 2025 listing](https://mlanthology.org/iccv/2025/thomas2025iccv-vallr/)
- A phoneme-level point-visual fusion model with an NLLB-1.3B language model reports 16.0% WER on LRS2 and 20.3% on LRS3 (arXiv 2507.18863). I saw only the search snippet. — [arXiv 2507.18863](https://arxiv.org/html/2507.18863)
- FLARE (Zhang et al., iFlytek/USTC-affiliated authors, NeurIPS 2026, arXiv 2610.19559, October 2026) uses cross-modal distillation and joint face-plus-lip modeling. It reports 11.7% on LRS2, 13.2% on LRS3 and 34.3% on WildVSR. These appear to be the lowest reported numbers on LRS2 and WildVSR, and the lowest on LRS3 after Google's private-data 12.8%. I did not verify FLARE's training-data hours (abstract only). — [arXiv 2610.19559](https://arxiv.org/abs/2610.19559)
- Other 2025–26 claims:
  - GLip (arXiv 2509.16031): 28.1% on LRS2 and 30.1% on LRS3 with 223 h labeled.
  - Viseme-driven dual-stream model (Neural Networks 2026): 23.3% on LRS2 and 28.9% on LRS3 with about 818 h.
  — [GLip](https://arxiv.org/pdf/2509.16031); [ScienceDirect](https://sciencedirect.com/science/article/abs/pii/S0893608026000286)

**In the wild**
- WildVSR (Djilali et al., arXiv 2311.14063, "Do VSR Models Generalize Beyond LRS3?") is a new test set built following the LRS3 creation process. The authors found "significant drops" for every public VSR model, and attribute this to harder in-the-wild lip sequences and to overfitting on the one-hour LRS3 test set. — [arXiv 2311.14063](https://arxiv.org/abs/2311.14063)
- USR 2.0 Table 3 gives WildVSR WER under greedy decoding: AV-HuBERT 82.4%, BRAVEn 81.2%, USR 80.0%, USR 2.0 73.7%. — [arXiv 2602.19316](https://arxiv.org/html/2602.19316). This conflicts with the diffusion-LLM paper, which reports 39.9% WildVSR WER for its USR 2.0 + Dream-7B system ([arXiv 2605.28456](https://arxiv.org/html/2605.28456)). The 73.7% row is probably a smaller or low-resource configuration, but I did not confirm this.
- Candor-LR (Jain, Papadopoulos, Lin, Harte; IEEE SLT 2026) has 713.5 h train and 60.1 h test, drawn from 1,656 natural dyadic videoconferences. In this conversational, spontaneous, overlapping-speech setting, audio-only accuracy drops sharply compared with LRS3, and visual cues give "much larger gains" than they do on LRS3. The visual-only WERs were not in the abstract. — [arXiv 2609.10394](https://arxiv.org/abs/2609.10394)

### Inferences
- Rough 2026 picture for LRS3:
  - About 12–14%: frontier, private data or new methods such as FLARE.
  - About 17–20%: best public open-recipe systems (USR 2.0, Auto-AVSR, diffusion-LLM).
  - About 25–30%: the common open-weights tier (AV-HuBERT, VSP-LLM, mpc001).
- Real-world video should be expected to run roughly 2× the LRS3 WER or worse (WildVSR 34–80%). Conversational or webcam data is likely worse still.
- LLM decoders give modest gains, mainly through language-model priors. Encoder scale and the amount of pseudo-labeled data matter more.

### Gaps
- I did not fetch the WLAS paper (CVPR 2017) or its professional lipreader comparison on LRS directly.
- FLARE's training-data hours and its code and weights availability were not verified.
- I found no consolidated Papers with Code leaderboard; that site was retired in 2025. SOTA2 exists but I could not parse it reliably.
- The cause of the conflicting WildVSR numbers for USR 2.0 (73.7% vs 39.9%) is unresolved.

## 2. Open-source models, pretrained weights, licenses, languages, hardware

### Takeaway
The main open options are:
- mpc001's Auto-AVSR and multilingual VSR repos (best ready-to-run English VSR at 19.1–20.3% LRS3 WER, plus Mandarin, Spanish, Portuguese and French models).
- Meta's AV-HuBERT.
- VSP-LLM (an AV-HuBERT encoder plus Llama-2-7B).
- ViSpeR (French, Spanish, Arabic and Chinese).

Licensing is the main obstacle. The mpc001 VSR repo code is non-commercial. Auto-AVSR code is Apache-2.0, but its weights inherit dataset terms. AV-HuBERT ships under a custom Meta license agreement. LRS2/LRS3 themselves are research-only.

### Cited Findings
- **Visual_Speech_Recognition_for_Multiple_Languages (mpc001)**
  - Ships the Auto-AVSR LRS3 VSR model (19.1% WER), plus ASR (1.0%) and AV (0.9%) models.
  - Multilingual visual-only models:

| Dataset | Language | Error rate |
|---|---|---|
| LRS2 | English | 26.1% WER |
| LRS3 (multilingual model) | English | 32.3% WER |
| CMLR | Mandarin | 8.0% CER |
| CMU-MOSEAS | Spanish | 44.5% WER |
| CMU-MOSEAS | Portuguese | 51.4% WER |
| CMU-MOSEAS | French | 58.6% WER |
| GRID | English | 1.2% WER |
| TCD-TIMIT | English | 16.9% WER |

  - Also ships language models and precomputed landmarks.
  - The code is licensed for non-commercial use only, "comparative or benchmarking use".
  - Model files are about 186 MB to 1.5 GB. It defaults to `cuda:0` but runs on CPU with `gpu_idx=-1`, and needs ffmpeg and Python 3.8.
  - The README's intro and table disagree on which LRS3 number is which modality.
  — [GitHub](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- **auto_avsr (mpc001)**
  - Training code is Apache 2.0, but "pre-trained models may carry their own licenses or terms, derived from their training datasets."
  - VSR model zoo on LRS3:

| Model | Training hours | LRS3 VSR WER |
|---|---|---|
| vsr_trlrs3_base | 438 h | 36.0% |
| vsr_trlrs3vox2_base | 1,759 h | 24.6% |
| vsr_trlrs2lrs3vox2avsp_base | 3,291 h | 20.3% |

  - Each base model has 250M parameters.
  - The default training setup is 4 nodes × 8 GPUs, 75 epochs; `max-frames` (default 1600) should be raised as far as GPU memory allows.
  — [GitHub](https://github.com/mpc001/auto_avsr)
- **AV-HuBERT (facebookresearch/av_hubert)**
  - Released under the "AV-HuBERT License Agreement"; you have no rights to use it without agreeing to its terms.
  - Checkpoints are listed on the project page, and the model is English-only (LRS3/VoxCeleb2).
  - Its LRS3 VSR WER is 28.6% for the Large model with 433 h labeled.
  — [GitHub](https://github.com/facebookresearch/av_hubert); WER from [arXiv 2602.19316](https://arxiv.org/html/2602.19316)
- **VSP-LLM (Sally-SH/VSP-LLM, KAIST IVL lab)**
  - Built on the AV-HuBERT codebase.
  - Needs the AV-HuBERT Large checkpoint plus Llama-2-7B (`Llama-2-7b-hf`, which carries Meta's Llama 2 license).
  - The VSP-LLM checkpoint is on Google Drive. The repo has a LICENSE file, but the fetch did not name the license type.
  - Also does visual speech translation.
  - LRS3 VSR WER is 25.4% with 433 h.
  — [GitHub](https://github.com/Sally-SH/VSP-LLM); [arXiv 2402.15151](https://arxiv.org/pdf/2402.15151)
- **Llama-AVSR (Cappellazzo et al.)**: only the projectors and LoRA are trained; the encoders and LLM are frozen. — [arXiv 2409.12319](https://arxiv.org/html/2409.12319v2)
- **ViSpeR (TII, 2024)**: multilingual VSR datasets and models: French 872 h, Spanish 794 h, Arabic 1,200 h, Chinese 787 h. Visual-only results: French 29.8% WER, Spanish 39.4% WER, Arabic 47.8% WER, Chinese 51.3% CER, English (LRS3+WildVSR) 49.1% WER. The authors say "datasets and models are released to the community"; the license is not stated in the paper. — [arXiv 2406.00038](https://arxiv.org/html/2406.00038v1)
- **MuAViC (Meta, 2023)**: about 1,200 h of audio-visual TED data in 9 languages, the largest open multilingual AVSR benchmark at the time. The follow-ups mWhisper-Flamingo (2025, AV-HuBERT lip features fused into Whisper) and MoHAVE (2025) are mainly audio-visual, not visual-only. — [arXiv 2303.00628](https://arxiv.org/pdf/2303.00628); [mWhisper-Flamingo arXiv 2502.01547](https://arxiv.org/html/2502.01547v3)

### Inferences
- For commercial use, no clearly permissive end-to-end VSR model was found. A commercial path would probably mean retraining the Apache-2.0 auto_avsr recipe on data you are licensed to use.
- Inference is light compared with training. Encoders of about 250M parameters run on one consumer GPU, and CPU is supported. VSP-LLM and Llama-AVSR need a 7–8B LLM, so plan for about 16 GB+ of VRAM at fp16. This is my estimate; none of the sources state it.

### Gaps
- Official GPU memory and latency figures were not found in any repo.
- The exact license texts for AV-HuBERT, VSP-LLM, USR 2.0 and ViSpeR were not read.
- USR 2.0 and FLARE weight availability was not confirmed.

## 3. Required preprocessing (face detection, landmarks, mouth ROI, 25 fps) and tools

### Takeaway
The standard pipeline (Auto-AVSR/mpc001, also used by VSP-LLM) is:
1. Face detection with RetinaFace (default) or MediaPipe.
2. Facial landmarks.
3. Alignment of each frame to a mean reference face.
4. Mouth-ROI crop.
5. Splitting into segments of at most 16 s.

AV-HuBERT's original pipeline used dlib landmarks (not verified in this pass). Models work on 25 fps video, and AV-HuBERT features are 25 Hz.

### Cited Findings
- Auto-AVSR preparation follows three steps: (1) face detection with `retinaface` (default) or `mediapipe`; (2) alignment of each frame to a "mean face" to normalize rotation and scale; (3) mouth crop. If precomputed landmarks are supplied (for LRS2/LRS3/VoxCeleb2), the detector is skipped. Videos are segmented with `seg-duration` (default 16 s). For VoxCeleb2, transcripts are generated with Whisper (`asr_infer.py`). — [auto_avsr/preparation](https://github.com/mpc001/auto_avsr/tree/main/preparation)
- The mpc001 multilingual repo uses RetinaFace by default for VSR, with `detector=mediapipe` as an option, and runs `crop_mouth.py` to extract the ROI. Its benchmark evaluation needs the precomputed landmarks. — [GitHub](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- AV-HuBERT and VSP-LLM labels and features run at 25 Hz, matching the 25 fps video convention. VSP-LLM tells users to preprocess with the Auto-AVSR pipeline and then build AV-HuBERT manifests. — [VSP-LLM GitHub](https://github.com/Sally-SH/VSP-LLM); [AV-HuBERT GitHub](https://github.com/facebookresearch/av_hubert)

### Inferences
- In practice, resample input to 25 fps, detect and track a single face, align it, and crop a fixed-size grayscale mouth ROI. The commonly cited sizes are 96×96, then 88×88 center or random crop; this is from memory and not verified this pass. Then cut the video into segments of 16 s or less.
- Multi-speaker video needs face tracking plus active-speaker selection before VSR. None of the reviewed pipelines does this.

### Gaps
- Exact crop size, grayscale conversion and fps resampling could not be confirmed from the fetched README pages. Check `preprocess_lrs2lrs3.py` and `transforms.py`.
- AV-HuBERT's dlib usage was not confirmed from the fetched page.

## 4. Failure modes and theoretical accuracy ceilings (visemes and homophenes, pose, resolution, occlusion, multiple speakers, languages, humans)

### Takeaway
VSR is fundamentally ambiguous. Many phonemes map to the same viseme (for example p/b/m), and many words look identical on the lips (homophenes). The gap between VSR (about 13–20% WER on LRS3) and ASR (about 1%) therefore persists, and language-model context does most of the disambiguation.

Human lipreaders are far worse than machines on these benchmarks: about 48–52% accuracy on GRID, and 86–93% WER for professionals on LSVSR. Models degrade sharply with:
- extreme yaw (60–90°)
- lip-only crops under head pose
- lower resolution
- domain shift (WildVSR)
- non-English languages (30–60% WER)

### Cited Findings
**Human lipreaders**
- Hearing-impaired lipreaders scored 52.3% accuracy on GRID, while LipNet was 1.69× more accurate. — [LipNet arXiv 1611.01599](https://arxiv.org/abs/1611.01599v2)
- Oxford's press summary put it as 93% for LipNet versus 52% for human experts. — [Oxford](https://www.ox.ac.uk/node/514115)
- LSVSR (DeepMind 2018) cites competent human lipreaders at 47.7% on GRID. On LSVSR, professional lipreaders scored 86.4% or 92.9% WER depending on the context given, against 40.9% for the model. — [arXiv 1807.05162](https://ar5iv.labs.arxiv.org/html/1807.05162)

**Pose and profile views**
- Classic IBM work found AV-ASR is possible from profile views, but the visual benefit is smaller than with frontal video. Human identification of visual speech also gets harder as the angle moves from frontal to profile. — [IBM "Lipreading using profile versus frontal views"](https://research.ibm.com/publications/lipreading-using-profile-versus-frontal-views)
- A 2026 study ("Assessing True Generalisability of AV Speech Recognisers") binned test data by yaw. AV-HuBERT and Whisper-Flamingo perform worse at 60–90° yaw, likely because extreme profile hides lip movement; Llama-AVSR was the exception. — [arXiv 2606.07259](https://arxiv.org/pdf/2606.07259) (search snippet)
- FLARE (NeurIPS 2026) found that with lip-only input, larger head pose is associated with significantly higher WER on LRS2 and LRS3. Face-only and joint face-lip inputs showed no significant pose effect. It tested resolution downsampling to 0.75×, 0.5× and 0.25× and reports better robustness from joint face-lip modeling; the abstract gives no per-level numbers. — [arXiv 2610.19559](https://arxiv.org/abs/2610.19559)

**Occlusion**
- GLip argues that under pose variation or occlusion, local non-occluded regions carry more discriminative cues, and builds a global-local framework around this. — [arXiv 2509.16031](https://arxiv.org/html/2509.16031v2)

**Domain shift and long inputs**
- WildVSR causes large drops for all public models. — [arXiv 2311.14063](https://arxiv.org/abs/2311.14063)
- CTC decoding is more robust to domain shift and long sequences than attention decoding. — [arXiv 2602.19316](https://arxiv.org/abs/2602.19316)
- For the diffusion-LLM system, WER doubles from 19.4% on LRS3 to 39.9% on WildVSR, and output-length prediction accuracy drops from about 44% to about 19%. — [arXiv 2605.28456](https://arxiv.org/html/2605.28456)

**Non-English languages**
- CMU-MOSEAS: Spanish 44.5%, Portuguese 51.4%, French 58.6% WER. — [mpc001](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- ViSpeR: French 29.8%, Spanish 39.4%, Arabic 47.8% WER; Chinese 51.3% CER. — [ViSpeR](https://arxiv.org/html/2406.00038v1)
- CMLR Mandarin: 8% CER, a much easier read-news domain. — [mpc001](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)

**Mismatched or constrained data**
- Llama-AVSR scored 84.14% AV WER on GRID, against 21.47% for Auto-AVSR (from a benchmark found in search). This suggests that LLM-based systems with strong English priors break on unusual grammars. — [search result, arXiv 2509.14880 / AVSRBench 2609.10366](https://arxiv.org/pdf/2609.10366) (snippet; source attribution uncertain)

**Conversational and multi-speaker speech**
- Candor-LR highlights overlapping speech, turn-taking and spontaneous vocabulary as open challenges. — [arXiv 2609.10394](https://arxiv.org/abs/2609.10394)

**Ethics**
- The 2026 diffusion-VSR paper warns about privacy risks from inferring speech from silent video. It advises against high-stakes deployment without validation and human oversight, and notes that demographic robustness is untested. — [arXiv 2605.28456](https://arxiv.org/html/2605.28456)

### Inferences
- No paper found gives a formal "theoretical ceiling". Empirically, even 100k-hour training stalls at about 12–13% WER on curated TED video. The residual errors are dominated by homophenes and rare words that language-model context cannot resolve.
- For arbitrary real-world video (side views, low-resolution webcams, small faces, multiple people), 35–80% WER is realistic with current open models. That is usable for keyword spotting or topic gist, not for reliable verbatim transcription.

### Gaps
- No quantitative curves for WER versus pixel resolution, frame rate (for example 15 vs 25 vs 30 fps), or occlusion percentage were retrieved.
- No formal viseme-confusion ceiling estimate was retrieved. Viseme/homophene facts are well established, but no specific citation was fetched this pass.
- No multi-speaker VSR benchmark numbers were found.

## 5. 2025–2026 advances (summary list)

### Takeaway
The main 2025–26 trends are:
1. Unified audio/visual/AV models with efficient pseudo-labeling (USR 2.0, ICLR 2026, 17.6% on LRS3).
2. LLM decoders, both autoregressive (Llama-AVSR, VSP-LLM successors) and diffusion (Dream-7B, EMNLP 2026, 19.4%).
3. Phoneme-centric plus LLM pipelines that are data-efficient (VALLR, ICCV 2025, 18.7% with 30 h labeled).
4. Joint face-lip representations for robustness (FLARE, NeurIPS 2026: 13.2% LRS3, 11.7% LRS2, 34.3% WildVSR).
5. Harder benchmarks: WildVSR, Candor-LR (SLT 2026), AVSRBench (2026), and yaw-binned generalization tests.

### Cited Findings
- USR 2.0 — [arXiv 2602.19316](https://arxiv.org/abs/2602.19316)
- Diffusion-LLM VSR — [arXiv 2605.28456](https://arxiv.org/abs/2605.28456)
- VALLR — [arXiv 2503.21408](https://arxiv.org/pdf/2503.21408)
- FLARE — [arXiv 2610.19559](https://arxiv.org/abs/2610.19559)
- Candor-LR — [arXiv 2609.10394](https://arxiv.org/abs/2609.10394)
- AVSRBench — [arXiv 2609.10366](https://arxiv.org/pdf/2609.10366)
- Generalisability / yaw study — [arXiv 2606.07259](https://arxiv.org/pdf/2606.07259)
- "From Hype to Insight" on LLMs in VSR — [arXiv 2509.14880](https://arxiv.org/html/2509.14880v1)
- MMS-LLaMA (efficient LLM-AVSR, 0.72% AV WER on LRS3; audio-visual, not VSR) — [arXiv 2503.11315](https://arxiv.org/pdf/2503.11315)

### Inferences
- The field is converging on: a large self-supervised or unified encoder, trained on thousands of hours of Whisper-pseudo-labeled video, decoded with CTC/attention or an LLM. Face-level rather than lip-only input is emerging for robustness.

### Gaps
- Whether FLARE, USR 2.0 or the diffusion-VSR models have released weights, and under which licenses, was not confirmed.
