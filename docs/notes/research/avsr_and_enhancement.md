# AVSR and Speech Enhancement for Video with Noisy, Poor, or Absent Audio (as of Dec 2026)

Scope note: About 16 search and fetch calls. Primary sources are arXiv papers, GitHub READMEs and Hugging Face model cards. Where only search snippets were available (not full-text fetches), that is noted. Cross-paper numbers use different noise files and setups, so treat comparisons as approximate.

## Q1. AVSR: how much does the visual stream reduce WER vs audio-only across SNRs? Fusion and missing-modality handling

### Takeaway
At low SNR, adding lip video cuts WER sharply: typically 50–80% relative at 0 dB babble and about 60% or more at -5 dB. In clean audio, adding video gains almost nothing, because modern audio-only ASR is already at about 1% WER on LRS3. Self-supervised AV encoders (AV-HuBERT, CMA) are strongest at or below 0 dB. Whisper-based AV models (Whisper-Flamingo) win above 0 dB and on clean speech.

### Cited Findings
- **Whisper-Flamingo** (Interspeech 2024; arXiv 2406.10082) injects AV-HuBERT visual features into Whisper's decoder through **gated cross-attention**, following Flamingo. LRS3 headline results: ASR 0.68% WER, AVSR 0.76% WER (clean). — [arXiv abs](https://arxiv.org/abs/2406.10082)
- **LRS3 babble-noise WER (%)**, large models, beam size 1 (Whisper-Flamingo Table A2). — [arXiv HTML](https://arxiv.org/html/2406.10082)

  | Model | Modality | Clean | -5 dB | 0 dB | 5 dB |
  |---|---|---|---|---|---|
  | Whisper zero-shot | A | 2.3 | 90.2 | 23.3 | 5.5 |
  | Whisper fine-tuned | A | 1.0 | 71.1 | 12.3 | 2.8 |
  | AV-HuBERT | A | 1.6 | 62.3 | 15.7 | 5.1 |
  | AV-HuBERT | AV | 1.4 | 13.4 | 5.0 | 2.6 |
  | CMA | AV | 1.5 | 11.9 | 4.4 | 2.4 |
  | Whisper-Flamingo | AV | 1.0 | 28.0 | 6.3 | 2.0 |

  - What the table shows: for AV-HuBERT, video cuts WER from 62.3 to 13.4 at -5 dB (about 78% relative) and from 15.7 to 5.0 at 0 dB (about 68%). For Whisper, the fine-tuned audio-only model goes from 71.1 to 28.0 with Whisper-Flamingo AV at -5 dB, and from 12.3 to 6.3 at 0 dB.
  - With beam size 15, Whisper-Flamingo scores 5.6% at 0 dB. The paper notes that noise files differ across methods, so cross-method comparisons are approximate. — [arXiv HTML](https://arxiv.org/html/2406.10082)
- **Noise-robust AV-HuBERT** (Shi, Hsu, Mohamed, Interspeech 2022). In babble, the visual stream cuts audio-only WER by more than 75% (25.8% vs 5.8%, averaged; the source snippet does not say which SNRs the average covers). It reaches 8.3% WER at 0 dB babble with only 30 h of labelled data, against 42.5% and 25.5% for earlier supervised systems. For other noise types it gives more than 70% relative WER reduction over audio-only. Caveat: training babble came from MUSAN and test babble from LRS3. — [arXiv 2201.01763](https://arxiv.org/abs/2201.01763); [Interspeech PDF](https://www.isca-archive.org/interspeech_2022/shi22_interspeech.pdf) (from search snippets)
- **Llama-AVSR** (ICASSP 2025; arXiv 2409.12319). Pre-trained audio and video encoders produce tokens that are fed to a **frozen LLM** (e.g., Llama3.1-8B). Only the modality-specific projectors and LoRA modules are trained. The paper studies modality-aware token compression rates. LRS3: ASR 0.79%, AVSR 0.77% WER. Noisy-condition numbers were not in the abstract. — [arXiv](https://arxiv.org/abs/2409.12319)
- **mWhisper-Flamingo** (IEEE SPL 2025; arXiv 2502.01547) replaces the English AV-HuBERT with a multilingual one. It adds **decoder modality dropout**: training on paired AV inputs plus audio-only and visual-only inputs, which makes the model robust to a missing modality. It is state of the art on MuAViC (9 languages). AV beats audio-only Whisper on all languages in 0 dB babble, and across 6 noise types and 5 noise levels. Code and models: github.com/roudimit/whisper-flamingo. — [arXiv HTML](https://arxiv.org/html/2502.01547v3)
- **Auto-AVSR** (mpc001/auto_avsr) model zoo on LRS3: VSR 20.3% WER (trained on 3,291 h: LRS2+LRS3+VoxCeleb2+AVSpeech), 24.6%, 36.0% for smaller training sets. ASR 1.0% (1,759 h). The AVSR checkpoint has been released, but the README lists no AV WER. Code is Apache-2.0; the README says checkpoints "may have their own licenses" derived from their datasets. There is a `decode-snr-target` option for noise testing. — [GitHub](https://github.com/mpc001/auto_avsr)
- Other 2024–2025 AVSR work surfaced, not read in full: MoHAVE (mixture of hierarchical AV experts; [arXiv 2502.10447](https://arxiv.org/pdf/2502.10447)), multilingual hybrid CTC/RNN-T Fast Conformer AVSR evaluated from 12.5 dB to -7.5 dB ([arXiv 2405.12983](https://arxiv.org/pdf/2405.12983)), AV generative error correction ([arXiv 2501.04038](https://arxiv.org/pdf/2501.04038)).

### Inferences
- The visual stream is worth adding when SNR is at or below about 5 dB, or when there is competing babble. At 0 dB, expect roughly halving or better of WER; at -5 dB, a 2–5x reduction. In clean audio, Whisper alone (about 1–2% WER) is as good, so a pipeline could gate the visual branch on an SNR or VAD-confidence estimate.
- Fusion trend: early/mid fusion of SSL features (AV-HuBERT concatenates audio and video frames into a joint transformer) is most robust at very low SNR. Cross-attention adapters into Whisper (Flamingo-style gated xattn) keep Whisper's clean/multilingual strength. LLM-based fusion (Llama-AVSR) concatenates projected tokens into a frozen LLM.
- Missing modality is handled mainly through modality dropout in training (mWhisper-Flamingo). Whisper-Flamingo's gates also mean that zeroing the cross-attention returns the original Whisper.

### Gaps
- Llama-AVSR and Auto-AVSR noisy-SNR AV vs A tables were not retrieved. mWhisper-Flamingo per-language noisy WER is in its Table II and was not extracted.
- No source was found on **asynchronous / AV-offset robustness** (e.g., lip-sync offset tolerance) in these specific models.
- Whisper-Flamingo has no audio-removed (video-only) WER test on LRS3.
- AV-HuBERT license: the README points to an "AV-HuBERT LICENSE AGREEMENT" with Meta ([GitHub](https://github.com/facebookresearch/av_hubert)). The fetch could not confirm commercial terms. From memory (unverified), it is a non-commercial research license, and the LRS3 / VoxCeleb data terms also restrict use. Check the LICENSE file. This affects Whisper-Flamingo and mWhisper-Flamingo too, since both depend on AV-HuBERT.
- No late-2026 AVSR SOTA claims beyond those above were found within the call budget.

## Q2. Audio-only speech enhancement: state of the art, tools, metrics, and whether it helps Whisper

### Takeaway
Lightweight real-time denoisers (RNNoise, DeepFilterNet3) and heavier models (Demucs, MetricGAN+, generative/diffusion) all raise perceptual metrics (PESQ/STOI). Several 2025–2026 studies show that **front-end enhancement often increases WER for modern robust ASR such as Whisper**, especially larger Whisper models. One study shows large gains with a specific enhancer (MP-SENet). PESQ/STOI do not predict ASR benefit.

### Cited Findings
- **DeepFilterNet3**: Voicebank+DEMAND WB-PESQ 3.17, CSIG 4.34, CBAK 3.61, COVL 3.77, STOI 0.944. DeepFilterNet v1 scores 2.81 and v2 scores 3.08. — [arXiv 2305.08227](https://arxiv.org/pdf/2305.08227)
- DeepFilterNet v1 runs at a single-threaded RTF of 0.19 on a laptop i5-8250U. Framework and weights are released under an open-source license; the specific license is not named in the paper. — [arXiv 2110.05588](https://arxiv.org/pdf/2110.05588)
- Comparing compute (aTENNuate paper, using public weights): DeepFilterNet3 has 2.13M parameters, 0.344 GMAC/s and 40 ms latency, with DNS1 no-reverb PESQ 2.58. DEMUCS (Meta Denoiser) has 33.53M parameters and 7.72 GMAC/s, with PESQ 2.65. — [arXiv 2409.03377](https://arxiv.org/pdf/2409.03377)
- RNNoise: 0.06M parameters, 0.04 GMAC/s, WB-PESQ 2.34, against DeepFilterNet's 2.81 in the same table. — [arXiv 2506.01023](https://arxiv.org/pdf/2506.01023); RNNoise origin: [arXiv 1709.08243](https://arxiv.org/pdf/1709.08243)
- **Enhancement hurts ASR (medical study, Dec 2025)**: MetricGAN+ (voicebank) front-end tested with Whisper, NVIDIA Parakeet, Gemini Flash 2.0 and Parrotlet-a on 500 medical recordings. Original noisy audio had lower semWER than enhanced audio in **all 40 configurations**, with absolute semWER increases of **1.1–46.6%**. The authors suggest that artifacts (spectral smearing, temporal discontinuities, unnatural formant transitions) are imperceptible to humans and to PESQ/STOI but harm neural ASR. — [arXiv 2512.17562](https://arxiv.org/abs/2512.17562)
- **SAM-Audio preprocessing study (Mar 2026)**: preprocessing consistently increased WER and CER relative to raw noisy speech, and the degradation was larger for larger Whisper models. — [arXiv 2603.04710](https://arxiv.org/html/2603.04710) (from a search snippet)
- **Counter-evidence ("Bridging the Gap", 2024)**: with CMGAN, MP-SENet, DEMUCS and SEMamba feeding Whisper, MP-SENet cut WER from 50.9% to 31.3% for Whisper base and from 39.9% to 15.5% for Whisper large-v3. The authors note that the highest PESQ/STOI does not guarantee the best Whisper WER. — [arXiv 2406.12699](https://arxiv.org/pdf/2406.12699) (from a search snippet)
- Mitigations mentioned in recent work: "observation adding", which mixes a share of the raw signal back into the enhanced output to weaken artifacts and can reverse the sign of the WER change; and fusing words across enhancement variants (SWORD). — [arXiv 2605.12107](https://arxiv.org/html/2605.12107v1), [arXiv 2612.11801](https://arxiv.org/pdf/2612.11801) (from search snippets)

### Inferences
- For a Whisper-based pipeline, do not denoise by default before ASR. A/B test raw against enhanced audio, and against a raw/enhanced remix (for example 0.3–0.5 raw), on in-domain data. Enhancement is clearly useful for **human listening output**, and possibly for small ASR models or very low SNR.
- DeepFilterNet3 is the practical real-time CPU choice. Demucs costs about 20x more compute for similar PESQ. RNNoise is the minimal-compute option with lower quality.

### Gaps
- Not verified within the budget: licenses and current state of Resemble Enhance, VoiceFixer, SGMSE (diffusion), SpeechBrain SepFormer/MetricGAN+, NVIDIA Maxine/Riva, and HTDemucs. From memory (unverified; check the repos): DeepFilterNet MIT/Apache-2.0 dual; Demucs, denoiser and RNNoise permissive (MIT/BSD); SpeechBrain Apache-2.0; SGMSE MIT; NVIDIA Maxine/Riva proprietary under NVIDIA SDK/AI Enterprise terms with GPU required.
- No DNSMOS figures were retrieved. The DNS Challenge reports were not fetched.
- No dereverberation-specific results were retrieved.

## Q3. Audio-visual speech enhancement / target speaker extraction, and video-to-speech (lip-to-speech)

### Takeaway
AV enhancement uses lip video to pick out and clean one target speaker. Challenge winners reach roughly PESQ 2.3 / STOI 0.77 from noisy inputs at about 1.3 / 0.55. Lip-to-speech synthesis remains far from usable for transcription: LipVoicer's synthesized speech gives about 33% WER on LRS3, worse than running a lip-reader directly (about 19–20%).

### Cited Findings
- **Looking to Listen** (Ephrat et al., Google, 2018): a speaker-independent AV separation model that uses a chosen face's visual features to isolate that speaker. It clearly outperforms audio-only separation on mixed speech and introduced the AVSpeech dataset (thousands of hours). — [arXiv 1804.03619](https://arxiv.org/abs/1804.03619); [Google blog](https://research.google/blog/looking-to-listen-audio-visual-speech-separation/?m=1)
- **VisualVoice** (Gao & Grauman, CVPR 2021) jointly learns separation and cross-modal speaker (face-voice) embeddings, so it still works when lips are occluded or the head turns away. It claims state of the art on 5 AV separation/enhancement benchmarks (SDR/SIR/SAR). — [arXiv 2101.03149](https://arxiv.org/pdf/2101.03149)
- **AVSEC-4 (monaural track), blind test**: noisy input PESQ 1.31 / STOI 0.55; challenge baseline 1.25 / 0.33; the winning system AVSEMamba (full-face vision plus Mamba) 2.31 / 0.77. — [arXiv 2508.13624](https://arxiv.org/pdf/2508.13624)
- AVSEC 2024 results from participant papers. LSTMSE-Net reports a baseline PESQ of 1.49 / STOI 0.62 against noisy 1.47 / 0.61, beating the baseline by +0.06 PESQ and +0.03 STOI. AUREXA-SE reports gains of +0.098 PESQ and +0.027 STOI. The two papers use inconsistent baselines. — [arXiv 2409.02266](https://arxiv.org/pdf/2409.02266), [arXiv 2510.05295](https://arxiv.org/pdf/2510.05295)
- A later two-track AV enhancement setup on real-world data ("Separate First, Then Associate", 2026): the Track-2 AV-ConvTasNet baseline scores SI-SDR -5.9, PESQ 1.14, STOI 0.30. Intrusive metrics are reported only on remixed data, because real mixtures have no clean reference. The approach separates sources first and then associates them with faces. — [arXiv 2608.14812](https://arxiv.org/pdf/2608.14812)
- **LipVoicer** (ICLR 2024) runs a lip-reader to get text, then a diffusion mel generator guided by a pre-trained ASR as classifier. On LRS3 its synthesized speech gives 33.2% WER, against 33.9% for ReVISE. The lip-reader alone has 19.1% WER, and the evaluation ASR has 6.4% on ground-truth audio. — [arXiv 2306.03258](https://arxiv.org/pdf/2306.03258); [project](https://lipvoicer.github.io)
- **LipDiffuser** (2025), a conditional diffusion lip-to-speech model on LRS3, improves perceptual quality and speaker similarity while staying competitive on downstream ASR. — [arXiv 2505.11391](https://arxiv.org/html/2505.11391v3)

### Inferences
- If audio is **absent**, run VSR/lip-reading directly to get text (Auto-AVSR VSR about 20% WER on LRS3). Lip-to-speech followed by ASR is worse, because it inherits lip-reader errors and adds synthesis errors. Lip-to-speech is useful only when the goal is audible output.
- If audio is **present but multi-speaker**, AV target-speaker extraction (Looking-to-Listen/VisualVoice style) is useful to isolate the on-screen speaker. Given Q2, though, feeding an AVSR model the raw mixture plus lips may beat enhancement followed by ASR; this is untested here.

### Gaps
- Exact SDR numbers for Looking to Listen and VisualVoice were not extracted. The official AVSEC overview papers were not found. AV-Gen, Lip2Wav, and "Intelligible lip-to-speech" numbers were not retrieved.
- No source was found that measures AV-enhancement followed by Whisper WER against AVSR directly.

## Q4. Speaker diarization / active speaker detection to match faces with audio

### Takeaway
Active speaker detection (ASD) on AVA-ActiveSpeaker is mature: TalkNet about 91–92% mAP, Light-ASD 94.1%, LoCoNet 95.2%. pyannote provides open audio diarization (community-1 under CC-BY-4.0, 3.1 under MIT), but audio-only diarization is weak on in-the-wild video (AVA-AVD DER about 45–50%). This supports fusing it with face-based ASD.

### Cited Findings
- **LoCoNet** (CVPR 2024): 95.2% mAP on AVA-ActiveSpeaker. — [arXiv 2301.08237](https://arxiv.org/html/2301.08237v2); HF weights at [Superxixixi/LoCoNet_ASD](https://huggingface.co/Superxixixi/LoCoNet_ASD)
- **Light-ASD** (CVPR 2023): 94.1% mAP with about 1.02M parameters and 0.20 GFLOPs. — [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Liao_A_Light_Weight_Model_for_Active_Speaker_Detection_CVPR_2023_paper.pdf); [D2Stream comparison](https://arxiv.org/html/2512.19130v1)
- **TalkNet**: the paper reports 92.3% mAP; the released TalkNet_ASD model scores 90.8% on the AVA test set. The repo includes an end-to-end demo for in-the-wild video. — [GitHub](https://github.com/TaoRuijie/TalkNet_ASD); [TalkNCE table](https://pdf.arxiv.org/pdf/2309.12306)
- **pyannote speaker-diarization-3.1**: MIT, gated on Hugging Face (users must accept conditions). DER with no collar and overlap included: AMI 22.4%, AVA-AVD 50.0%, DIHARD3 21.7%, MSDWild 25.3%. — [HF card](https://huggingface.co/pyannote/speaker-diarization-3.1)
- **pyannote community-1** (2025): CC-BY-4.0, built from pyannote segmentation, WeSpeaker embeddings and VBx clustering. Against 3.1: AMI-IHM 17.0% vs 18.8%, AMI-SDM 19.9% vs 22.7%, AliMeeting 20.3% vs 24.5%, AVA-AVD 44.6% vs 49.7%. The paid pyannoteAI precision-2 pipeline is marketed as more accurate. — [HF card](https://huggingface.co/pyannote/speaker-diarization-community-1)

### Inferences
- Practical pipeline: face detection and tracking, then Light-ASD (cheap) or LoCoNet (accurate) per face track, then assign pyannote speaker turns to the face track with the highest ASD overlap. The chosen face's mouth crops then feed the AVSR model.

### Gaps
- No benchmark was found for a combined AV diarization system (ASD plus pyannote) on in-the-wild video. Licenses for TalkNet, Light-ASD and LoCoNet code were not verified.

## Q5. Practical open-source tools for a pipeline: licenses and compute

### Takeaway
There is a workable open stack: pyannote (diarization) + Light-ASD/TalkNet (face-speaker matching) + Auto-AVSR (Apache-2.0 code) or Whisper-Flamingo/mWhisper-Flamingo (AVSR) + optionally DeepFilterNet3 for listening output. The main licensing risk is AV-HuBERT-derived models and checkpoints trained on LRS3/VoxCeleb.

### Cited Findings
- Auto-AVSR: Apache-2.0 code; dataset-derived checkpoint terms; VSR/ASR/AVSR checkpoints. — [GitHub](https://github.com/mpc001/auto_avsr)
- AV-HuBERT: covered by a Meta "AV-HuBERT LICENSE AGREEMENT"; supports noise-SNR decoding through `override.noise_snr`. — [GitHub](https://github.com/facebookresearch/av_hubert)
- Whisper-Flamingo / mWhisper-Flamingo code and models: [github.com/roudimit/whisper-flamingo](https://arxiv.org/html/2502.01547v3) (link given in the paper).
- Llama-AVSR needs an 8B LLM (Llama3.1-8B), so it needs a GPU with substantial memory; only LoRA and projectors are trained. — [arXiv](https://arxiv.org/abs/2409.12319)
- DeepFilterNet3: 2.13M parameters, 0.344 GMAC/s, real-time on CPU. Demucs denoiser: 33.5M parameters, 7.72 GMAC/s. RNNoise: 0.06M parameters, 0.04 GMAC/s. — [arXiv 2409.03377](https://arxiv.org/pdf/2409.03377), [arXiv 2506.01023](https://arxiv.org/pdf/2506.01023)
- Light-ASD: about 1M parameters and 0.2 GFLOPs (edge-friendly). — [D2Stream table](https://arxiv.org/html/2512.19130v1)
- pyannote 3.1 MIT (gated) / community-1 CC-BY-4.0. — [3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

### Inferences
- For commercial use, Auto-AVSR code plus self-trained or permissively licensed checkpoints is safer than AV-HuBERT-based models. Verify checkpoint terms, because LRS3 and VoxCeleb carry research-use restrictions.
- Compute ranking, cheapest first: RNNoise < DeepFilterNet3 / Light-ASD (CPU real-time) < Demucs / TalkNet / LoCoNet / Auto-AVSR (GPU recommended) < Whisper-Flamingo large < Llama-AVSR (8B LLM).

### Gaps
- Exact GPU memory and inference speed for Auto-AVSR, Whisper-Flamingo and Llama-AVSR were not found.
- Licenses of the Whisper-Flamingo code, Resemble Enhance, VoiceFixer, SGMSE and NVIDIA Maxine/Riva were not verified in this session.
