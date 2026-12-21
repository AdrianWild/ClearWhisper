# Video super-resolution and face restoration (for upscaling ~40 px faces before lip reading)

Notes compiled 2026-12-19. Provenance tag on every finding:

- **[V]** = the source page, PDF or repository file was opened and read in this session.
- **[S]** = taken from a search-result snippet only; the source itself was not opened. Treat as a lead, not as confirmed.
- **[R]** = stated from the researcher's background knowledge of the cited primary paper; the link is the primary source but was not re-opened in this session. Numbers tagged [R] should be re-checked before being quoted in a final report.

"Older" = 2016-2022 work; "recent" = 2024-2026 work. Dates are given per item.

## 1. Video super-resolution: what each method contributed, and how much multi-frame aggregation recovers compared with single-image SR

### Takeaway
On the standard clean x4 benchmarks, multi-frame VSR recovers roughly 2-3.7 dB PSNR more than the best single-image SR model in the same table (REDS4: SwinIR 29.05 dB vs BasicVSR++ 32.39 / RVRT 32.75), and regression-trained recurrent VSR (BasicVSR family) is the most temporally stable class in the one independent face-video benchmark found. Diffusion-based VSR (2023-2026) gives sharper output but several papers report it hallucinating texture, drifting from the input and costing tens to hundreds of seconds per short clip; none of these results is on compressed 40 px faces.

### Cited Findings

**Benchmark table (one consistent source, x4, bicubic degradation) [V]**

- PSRT paper Table 8, REDS4 / Vimeo-90K-T / Vid4 PSNR (dB), with parameters and frames used (REDS/Vimeo) — [PSRT, arXiv 2207.08494](https://ar5iv.labs.arxiv.org/html/2207.08494):
  - Bicubic: 26.14 / 31.32 / 23.78
  - Single-image SR: RCAN 28.78 / 35.35 / 25.46; SwinIR (11.9 M) 29.05 / 35.67 / 25.68
  - TOFlow (5/7 frames): 27.98 / 33.08 / 25.89
  - EDVR (20.6 M, 5/7 frames): 31.09 / 37.61 / 27.35
  - BasicVSR (6.3 M, 15/14 frames): 31.42 / 37.18 / 27.24
  - IconVSR (8.7 M, 15/14): 31.67 / 37.47 / 27.39
  - BasicVSR++ (7.3 M, 30/14): 32.39 / 37.79 / 27.79
  - VRT (35.6 M, 16/7): 32.19 / 38.20 / 27.93
  - RVRT (10.8 M, 30/14): 32.75 / 38.15 / 27.99
  - PSRT-recurrent (13.4 M, 16/14): 32.72 / 38.27 / 28.07
- So in that table the gap from the best single-image model (SwinIR) to the best multi-frame model is +3.70 dB on REDS4, +2.60 dB on Vimeo-90K-T and +2.39 dB on Vid4; the gap from bicubic to the best multi-frame model is +6.6 dB on REDS4 (arithmetic on the figures above) — [PSRT, arXiv 2207.08494](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- PSRT's conclusions on alignment: "VSR Transformers can directly utilize multi-frame information from unaligned videos"; "existing alignment methods are sometimes harmful to VSR Transformers"; resampling and imprecise optical flow can destroy sub-pixel information; alignment is still needed when motion exceeds the attention window; its "patch alignment" moves whole patches with nearest-neighbour resampling to keep sub-pixel detail — [PSRT, arXiv 2207.08494](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]

**Per-method contributions (older, 2016-2022)**

- VESPCN (Caballero et al., CVPR 2017): first end-to-end real-time video SR network combining sub-pixel convolution (ESPCN) with a jointly trained spatial-transformer motion-compensation module; early/slow fusion of a few neighbouring frames — [arXiv 1611.05250](https://arxiv.org/abs/1611.05250) [R]
- TOFlow (Xue et al., IJCV 2019): "task-oriented flow" — the optical-flow estimator is trained jointly with the restoration task rather than for flow accuracy; introduced the Vimeo-90K dataset — [arXiv 1711.09078](https://arxiv.org/abs/1711.09078) [R]
- EDVR (Wang et al., CVPR Workshops 2019): pyramid, cascading and deformable (PCD) feature alignment plus temporal-spatial attention (TSA) fusion over a sliding window; winner of the NTIRE 2019 video restoration challenges — [arXiv 1905.02716](https://arxiv.org/abs/1905.02716) [R]. Parameters 20.6 M — [PSRT table](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- BasicVSR / IconVSR (Chan et al., CVPR 2021): reduced VSR to four components (propagation, alignment, aggregation, upsampling); bidirectional recurrent propagation with optical-flow feature alignment; IconVSR adds information-refill from keyframes and coupled propagation — [arXiv 2012.02181](https://arxiv.org/abs/2012.02181) [R]. 6.3 M / 8.7 M parameters — [PSRT table](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- BasicVSR++ (Chan et al., CVPR 2022): second-order grid propagation and flow-guided deformable alignment; 7.3 M parameters, 32.39 dB REDS4 — paper [arXiv 2104.13371](https://arxiv.org/abs/2104.13371) [R]; figures from [PSRT table](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- RealBasicVSR (Chan et al., CVPR 2022): real-world (blind) VSR; an image pre-cleaning module removes noise/artifacts before propagation, because long-term propagation otherwise accumulates and amplifies artifacts under real degradations — [arXiv 2111.12704](https://arxiv.org/abs/2111.12704) [R]
- Real-ESRGAN video models (Wang et al., ICCV Workshops 2021 for the base paper; small video models added to the repo later): the repo's `realesr-animevideov3` is described as an "Anime video model with XS size" (x4, usable for x1-x3) and `realesr-general-x4v3` as "A tiny small model (consume much fewer GPU memory and time); not too strong deblur and denoise capacity" — [Real-ESRGAN anime_video_model.md](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/anime_video_model.md), [Real-ESRGAN model_zoo.md](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md) [V]. These are per-frame image networks; the video script processes frames independently, with no temporal module — [Real-ESRGAN repo](https://github.com/xinntao/Real-ESRGAN) [R]
- VRT (Liang et al., arXiv Jan 2022; later IEEE TIP): transformer with temporal mutual self-attention and parallel warping; 35.6 M parameters, 32.19 dB REDS4 — paper [arXiv 2201.12288](https://arxiv.org/abs/2201.12288) [R]; figures [PSRT table](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- RVRT (Liang et al., NeurIPS 2022): recurrent clip-level processing with guided deformable attention; 10.8 M parameters, 32.75 dB REDS4 — paper [arXiv 2206.02146](https://arxiv.org/abs/2206.02146) [R]; figures [PSRT table](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- PSRT (Shi et al., NeurIPS 2022): see alignment conclusions above; 13.4 M parameters — [arXiv 2207.08494](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]

**Diffusion-based video SR (recent, 2023-2026)**

- Upscale-A-Video (Zhou et al., CVPR 2024): text-guided latent diffusion upscaler; "utilizes local temporal convolution and global flow-guidance to improve temporal consistency" — paper [arXiv 2312.06640](https://arxiv.org/abs/2312.06640) [R]; quoted description via search snippet [S]
- MGLD-VSR (Yang et al., ECCV 2024): motion-guided latent diffusion using optical flow of the LR input to guide sampling — [arXiv 2312.00853](https://arxiv.org/abs/2312.00853) [R]
- VEnhancer (He et al., 2024): generative space-time enhancement (spatial and temporal SR) for generated video — [arXiv 2407.07667](https://arxiv.org/abs/2407.07667) [R]
- SeedVR (Wang et al., CVPR 2025): diffusion transformer for generic video restoration with shifted-window attention for arbitrary length/resolution — [arXiv 2501.01320](https://arxiv.org/abs/2501.01320) [R]
- SeedVR2 (NTU + ByteDance Seed; arXiv June 2025, ICLR 2026): one-step restoration by adversarial post-training initialised from SeedVR; adaptive window attention; the paper claims it is over 4x faster than existing diffusion video-restoration methods; the model card says the released models are prototypes and can over-sharpen lightly degraded inputs — [arXiv 2506.05301](https://arxiv.org/abs/2506.05301), [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/444d69470b24ded080183c907b711bbf-Abstract-Conference.html), [HF model card](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) [S]
- STAR (Xie et al., ICCV 2025): text-to-video-model-based real-world VSR (I2VGen-XL and CogVideoX-5B variants) — [arXiv 2501.02976](https://arxiv.org/abs/2501.02976) [R]; variants confirmed by [STAR README](https://github.com/NJU-PCALab/STAR) [V]
- Fidelity criticism of diffusion VSR from later papers (each is a competitor's own comparison): "SeedVR and STAR achieve outstanding perceptual quality, but they cannot preserve the consistent output with origin input" — [RealisVSR, arXiv 2507.19138](https://arxiv.org/html/2507.19138v1) [S]; existing methods exhibit "misalignment (e.g., Upscale-A-Video and STAR) or blurring (e.g., MGLD-VSR)" — [DOVE, NeurIPS 2025](https://arxiv.org/html/2505.16239v1) [S]; Upscale-A-Video and VEnhancer "frequently hallucinate inconsistent fine-scale textures that drift over time" — [DTG-Restore, arXiv 2605.30431](https://arxiv.org/html/2605.30431v1) [S]
- Runtime of diffusion VSR on face video, 81 frames at 512x512 on one 80 GB A100: MGLD-VSR (50 steps) 98.73 s; STAR (15 steps) 456.83 s; SeedVR-3B (50 steps) 151.43 s; SeedVR2-3B (1 step) 19.98 s — [VividFace Table 3, arXiv 2509.23584](https://arxiv.org/html/2509.23584v2) [V]
- For a 33-frame 720p clip on an A100, MGLD-VSR takes 425.23 s and STAR 173.07 s — [DOVE](https://arxiv.org/html/2505.16239v1) [S]

**VSR models applied to face video**

- On the synthetic VFHQ-Test (x4), "BasicVSR obtains the best result in PSNR and SSIM, while EDVR ranks second"; "For inter-frame stability (VIDD), BasicVSR and EDVR yield significantly better results than others due to the multi-frame and MSE-oriented training strategies" — [FOS benchmark, arXiv 2404.19500](https://arxiv.org/abs/2404.19500) [V]
- In the same paper's user study on real video (FOS-V), "BasicVSR exhibits the highest stability performance (point 3.57) among all methods ... However, its reconstruction only achieves less than 3.3 points" (5-point scale) — [FOS benchmark](https://arxiv.org/abs/2404.19500) [V]
- VFHQ authors argue that temporal information is key to reducing video-consistency problems in face video SR, and that models trained on VoxCeleb1 give poor visual quality because its frames are low quality — [VFHQ, arXiv 2205.03409](https://arxiv.org/abs/2205.03409) [V]

### Inferences
- The +2.4 to +3.7 dB multi-frame gain is measured on clean bicubic x4 downsampling of high-quality footage. With H.26x-compressed 352x288 meeting video the sub-pixel information that multi-frame methods exploit is partly destroyed by quantisation and block-based motion compensation, so the real gain on this footage is likely smaller; it has to be measured, not assumed.
- For lip reading, the regression-trained (PSNR-oriented) recurrent models (BasicVSR, BasicVSR++, EDVR, RVRT) are the safest class: they cannot invent a mouth shape that is not supported by the neighbouring frames, their failure mode is blur, and the only independent benchmark found rates them most stable. Their weakness (soft output) matters little to a lip-reading network that takes 88-96 px crops.
- Real-ESRGAN's small video models and all per-frame GAN upscalers have no temporal mechanism, so any stability they show comes from input similarity between frames, not from design.
- Diffusion VSR is a poor fit for this use: generative sampling can replace mouth detail, competitors report input-inconsistent output, and cost is 20-450 s per 81-frame clip on an A100.
- Bidirectional and long-window methods (BasicVSR family, 15-30 frames) need future frames, so they are offline or add latency; that is acceptable for recorded meetings.

### Gaps
- No VSR paper found evaluates on faces of ~40 px in compressed CIF video. VFHQ-style tests start from 512x512 clips downsampled x4 (about 128 px faces).
- No source found that isolates how much of the multi-frame gain survives heavy H.264/H.263 compression at this resolution.
- Year/venue/architecture statements tagged [R] were not re-opened in this session.
- The quoted statements about SeedVR/STAR/Upscale-A-Video/VEnhancer fidelity are from search snippets of competitor papers; there is no neutral benchmark comparing all diffusion VSR methods under one protocol.

## 2. Face restoration models: what they introduced, and what is known about identity change and altered mouth, teeth and expression

### Takeaway
Every strong blind-face-restoration model works by replacing degraded content with content drawn from a learned face prior (a StyleGAN2 generator, a discrete codebook, a dictionary of facial components, or a diffusion model), which is exactly the mechanism by which mouth and teeth get invented; the papers measure identity with ArcFace-type similarity and landmark distance, and in independent tables CodeFormer scores worst of the common models on identity (0.627 vs 0.74-0.75 for GFPGAN/RestoreFormer on VFHQ-mild). No paper found measures expression or mouth-shape change directly.

### Cited Findings

**Earlier face hallucination (older)**

- FSRNet (Chen et al., CVPR 2018): end-to-end face SR that estimates facial landmark heatmaps and parsing maps from a coarse SR image and uses them as geometry priors; typical setting 16x16 to 128x128 (x8) — [arXiv 1711.10703](https://arxiv.org/abs/1711.10703) [R]
- Super-FAN (Bulat and Tzimiropoulos, CVPR 2018): jointly super-resolves a low-resolution face and localises its landmarks, with a heatmap loss through a face-alignment sub-network — [arXiv 1712.02765](https://arxiv.org/abs/1712.02765) [R]
- PULSE (Menon et al., CVPR 2020): searches StyleGAN latent space for a high-resolution face that downsamples to the LR input; not a reconstruction of the true face — [arXiv 2003.03808](https://arxiv.org/abs/2003.03808) [R]. Independent confirmation: "PULSE generates high-quality face images without considering maintaining the identity information" — [FOS benchmark](https://arxiv.org/abs/2404.19500) [V]
- DFDNet (Li et al., ECCV 2020): multi-scale dictionaries of facial components (eyes, nose, mouth) built from high-quality faces; degraded components are restored by transferring dictionary features — [arXiv 2008.00418](https://arxiv.org/abs/2008.00418) [R]

**GAN-prior and codebook models (older, 2021-2023)**

- GFPGAN (Wang et al., CVPR 2021): "leverages rich and diverse priors encapsulated in a pretrained face GAN (e.g., StyleGAN2) for blind face restoration" — [GFPGAN README](https://github.com/TencentARC/GFPGAN) [V]. The authors' own model notes list V1.3 as "not very sharp" with "a slight change on identity", V1.2 as "sharper output" "with beauty makeup" and "some outputs are unnatural", and V1.4 as "slightly more details and better identity than V1.3" — [GFPGAN README](https://github.com/TencentARC/GFPGAN) [V]
- GPEN (Yang et al., CVPR 2021): embeds a pretrained GAN as the decoder of a U-shaped network (GAN prior embedded network) — [arXiv 2105.06070](https://arxiv.org/abs/2105.06070) [R]
- CodeFormer (Zhou et al., NeurIPS 2022): casts restoration as predicting indices into a learned discrete codebook of high-quality face parts with a transformer, plus a controllable feature transformation with weight w — [arXiv 2206.11253](https://arxiv.org/abs/2206.11253) [R]. "Fidelity weight w lays in [0, 1]. Generally, smaller w tends to produce a higher-quality result, while larger w yields a higher-fidelity result" — [CodeFormer README](https://github.com/sczhou/CodeFormer) [V]. The latent code is "highly downsampled by a factor of 32x" — [KEEP paper](https://arxiv.org/html/2408.05205v1) [V]
- CodeFormer authors' own claim: "CodeFormer not only produces high-quality faces but also preserves the identity well", and "GFP-GAN with skip connection alleviates identity issues but introduces notable artifacts" — [CodeFormer paper](https://arxiv.org/pdf/2206.11253) [S]
- RestoreFormer (Wang et al., CVPR 2022) and RestoreFormer++ (TPAMI 2023): cross-attention between degraded features and a high-quality dictionary (key-value pairs) rather than only skip connections — [arXiv 2201.06374](https://arxiv.org/abs/2201.06374), [arXiv 2308.07228](https://arxiv.org/abs/2308.07228) [R]
- VQFR (Gu et al., ECCV 2022): vector-quantised dictionary with a parallel decoder to keep fidelity while using codebook texture — [arXiv 2205.06803](https://arxiv.org/abs/2205.06803) [R]

**Diffusion models (2023-2024)**

- DR2 (Wang et al., CVPR 2023): diffusion-based degradation remover that first maps the input to a coarse degradation-invariant prediction, then an enhancement module restores detail — [arXiv 2303.06885](https://arxiv.org/abs/2303.06885) [R]
- DiffBIR (Lin et al., ECCV 2024): two-stage blind restoration — a regression module removes degradation, then a Stable-Diffusion-based generation module adds detail; has a face mode — [arXiv 2308.15070](https://arxiv.org/abs/2308.15070) [R]
- Diffusion face-restoration authors themselves note that fully generative restoration "may result in important information missing of original LQ face and uncontrollable diffusion reversion", and that for severely corrupted inputs "it is almost impossible to predict an identity-preserving face without any additional identity information" — reported from [DiffMAC, arXiv 2403.10098](https://arxiv.org/pdf/2403.10098) and related results [S] (the second quote's exact source paper among the search results was not pinned down)

**Independent / third-party measurements of identity and landmark fidelity**

- VFHQ-mild (512x512 clips, x4 degradation), per-frame models, from the KEEP paper's Table 1 — PSNR / IDS (ArcFace cosine similarity) / AKD (average landmark distance to ground truth): GPEN 25.52 / 0.714 / 11.47; GFPGAN 26.29 / 0.744 / 10.55; RestoreFormer 25.57 / 0.753 / 10.54; CodeFormer 24.66 / 0.627 / 11.50 — [KEEP, arXiv 2408.05205](https://arxiv.org/html/2408.05205v1) [V]
- VFHQ-test, from the SVFR paper's Table 2 — PSNR / IDS: GPEN 26.24 / 0.786; CodeFormer 26.53 / 0.784; PGDiff (diffusion) 23.64 / 0.489 — [SVFR, arXiv 2501.01235](https://arxiv.org/html/2501.01235v2) [V]
- VFHQ-test, from the VividFace paper's Table 7 — IDS: CodeFormer 0.772; DifFace (diffusion) 0.600 — [VividFace, arXiv 2509.23584](https://arxiv.org/html/2509.23584v2) [V]
- FOS benchmark (real-world faces, 2024): current BFR methods "have difficulty generalizing to cases in complex scenarios, such as faces with large pose movements or object occlusion"; all methods perform worse on occluded and side-face subsets; the study's rating scale treats "fine-grained facial attribute reconstruction/generation (e.g., pupil, teeth, etc.)" as the remaining weakness of merely "acceptable" results — [FOS benchmark, arXiv 2404.19500](https://arxiv.org/abs/2404.19500) [V]
- When the mouth is partly occluded (a microphone), SVFR's authors report that other restoration methods "distort the mouth region during generation" — [SVFR](https://arxiv.org/html/2501.01235v2) [V]
- "Traditional GAN-based methods (GFPGAN, GPEN) frequently suffer from identity drift or unnatural lighting artifacts under severe blur" — a 2025-2026 paper surfaced in search; exact source among [arXiv 2601.19506](https://arxiv.org/pdf/2601.19506) and neighbouring results not pinned down [S]
- Community tool documentation (not a paper): for CodeFormer fidelity, "A value of 0 offers higher quality but may significantly alter the person's facial appearance and cause noticeable flickering between frames"; it recommends starting around 0.75 — [Wav2Lip Studio model card](https://huggingface.co/numz/wav2lip_studio) [S]
- NTIRE 2026 Real-World Face Restoration challenge (second edition): ranked by a weighted image-quality score, with "the AdaFace model as an identity checker"; 96 teams registered, 10 submitted valid models, 9 ranked. The challenge optimises "perceptual quality and realism" with identity consistency as a constraint, not fidelity of expression — [NTIRE 2026 report, arXiv 2604.10532](https://arxiv.org/abs/2604.10532) [V]

### Inferences
- The field's fidelity metrics are identity embeddings (ArcFace/AdaFace) and whole-face landmark distance. Identity embeddings are designed to be insensitive to expression, so a model can score well on IDS while changing the mouth opening. No standard benchmark would detect a restored mouth that is plausible but wrong.
- Codebook models (CodeFormer, VQFR, RestoreFormer) decode from a finite set of learned high-quality parts at 32x-downsampled latent resolution (a 16x16 grid for a 512 px face), so the mouth is represented by a handful of discrete tokens. That is a structural reason to expect quantised, snapped mouth shapes rather than the continuous range of apertures a lip reader needs. This is an inference from the architecture, not a measured result.
- All these models expect an aligned 512x512 face. A 40 px face must first be upsampled about 13x before entering them, far beyond the x4 degradation at which the identity numbers above were measured; identity scores of 0.63-0.79 at x4 suggest considerably more invention at x13 on compressed input.
- AKD values of roughly 10-11 for per-frame models, if in pixels on 512 px frames as the definition suggests, correspond to about 2% of face width averaged over all landmarks; lip aperture differences between visemes are of similar magnitude, so this error level is not negligible for lip reading. The unit is an assumption.
- PULSE and pure diffusion models (PGDiff 0.489, DifFace 0.600 IDS) are the worst choice wherever fidelity matters.

### Gaps
- No paper or survey found that quantifies change of expression, mouth aperture, or teeth visibility caused by GFPGAN, GPEN, CodeFormer, RestoreFormer, VQFR, DiffBIR or DR2. Evidence on teeth/mouth is qualitative only.
- No published blind-face-restoration survey was opened in this session; survey-level statements on identity drift are therefore missing.
- The DiffMAC-type quotes and the "identity drift under severe blur" quote come from search snippets with uncertain attribution.
- A December 2026 arXiv item comparing GFPGAN, OSDFace and CodeFormer for face verification under degradation appeared in search ([arXiv 2612.26883](https://arxiv.org/pdf/2612.26883)) but was not opened; its results are unknown [S].
- Method descriptions tagged [R] were not re-opened.

## 3. Video face restoration: KEEP, PGTFormer, SVFR and successors, VFHQ, flicker of per-frame restoration, and any evaluation of lip motion

### Takeaway
Independent and self-reported studies agree that per-frame face restorers flicker and jitter on video and that general VSR models are more stable but blurrier; dedicated video face models (PGTFormer and KEEP 2024, SVFR 2025, VividFace/DicFace 2025, DVFace/FADRA 2026) narrow the gap, but their rankings disagree between papers. Only audio-assisted restoration papers evaluate anything lip-related (SyncNet scores); no video face restoration paper found evaluates lip-reading accuracy or a mouth-specific landmark metric.

### Cited Findings

**Flicker of per-frame restoration (independent benchmark, 2024)**

- FOS benchmark conclusion: "None existing BFR or VSR methods produce high-quality faces while maintaining inter-frame stability when restoring video faces" (text has "iter-frame") — [FOS benchmark, arXiv 2404.19500](https://arxiv.org/abs/2404.19500) [V]
- On real video (FOS-V): "The VSR methods achieve the best performance in VIDD, showing high stability"; BFR methods have better image-quality metrics "However, they fall behind in maintaining video restoration stability"; CodeFormer's "stability falls out of the top five"; GFP-GAN "achieves good performance regarding VIDD, indicating its excellent balance on reconstruction performance and stability" — [FOS benchmark](https://arxiv.org/abs/2404.19500) [V]
- User study: CodeFormer best reconstruction (3.58 points) but less stable than BasicVSR (3.57 stability); "there exists a huge gap between the reconstruction and stability performance of VQFR"; "BFR methods can generate visually pleasant results but underperform in maintaining temporal consistency" — [FOS benchmark](https://arxiv.org/abs/2404.19500) [V]
- The benchmark introduced VIDD (Video IDentity Distance): mean distance between face-recognition features of consecutive frames, reported to correlate with subjective stability scores (0.763 quoted for one correlation) — [FOS benchmark](https://arxiv.org/abs/2404.19500) [V]

**VFHQ (2022, older)**

- VFHQ (Xie, Wang, Zhang, Dong, Shan; arXiv May 2022): over 16,000 high-fidelity interview clips collected by an automatic pipeline; shows models trained on VFHQ give sharper edges and finer textures than those trained on VoxCeleb1; argues temporal information is key to consistency; benchmarks existing algorithms under bicubic and blind settings — [arXiv 2205.03409](https://arxiv.org/abs/2205.03409) [V]. Clips are 512x512 in the versions used by later papers — [KEEP](https://arxiv.org/html/2408.05205v1) [V]

**KEEP (ECCV 2024, recent)**

- Feng, Li, Loy (S-Lab NTU). Recurrently updates the current latent state in CodeFormer using information from preceding frames via a Kalman-filter-style network, with cross-frame attention in the decoder — [arXiv 2408.05205](https://arxiv.org/abs/2408.05205v1), [ECCV page](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3752_ECCV_2024_paper.php) [V/S]
- Motivation: "This frame-by-frame approach, while straightforward, introduces temporal inconsistencies in the video"; "Image-based models (GFPGAN, CodeFormer, and RestoreFormer) have obvious discontinuity around the eyes and wrinkles" — [KEEP](https://arxiv.org/html/2408.05205v1) [V]
- VFHQ-mild Table 1 (PSNR / LPIPS / IDS / AKD / sigma-IDS x1e-2 / sigma-AKD; sigma = standard deviation across a video, a temporal-stability proxy) — [KEEP](https://arxiv.org/html/2408.05205v1) [V]:
  - GFPGAN 26.29 / 0.248 / 0.744 / 10.55 / 4.57 / 3.65
  - CodeFormer 24.66 / 0.274 / 0.627 / 11.50 / 6.37 / 3.69
  - RestoreFormer 25.57 / 0.320 / 0.753 / 10.54 / 4.72 / 3.41
  - EDVR 26.61 / 0.248 / 0.720 / 11.62 / 4.80 / 3.58
  - BasicVSR 26.05 / 0.250 / 0.697 / 11.37 / 5.03 / 3.61
  - BasicVSR++ 27.20 / 0.196 / 0.764 / 11.31 / 5.25 / 4.64
  - KEEP 28.00 / 0.162 / 0.796 / 8.82 / 3.69 / 3.25
- KEEP's one mouth-related note: in Figure 6, "The teeth in red boxes illustrate a slight difference" between observed and predicted latent states when decoded. Stated limitation: "Our method might produce inconsistent results on non-facial areas when the input video exhibits heavy degradation" — [KEEP](https://arxiv.org/html/2408.05205v1) [V]
- KEEP code and weights released August 2024, training code May 2025 — [KEEP README](https://github.com/jnjaby/KEEP) [V]

**PGTFormer (IJCAI 2024, recent)**

- Xu et al. (Xidian). First blind video face restoration method that works without face pre-alignment; temporal-spatial VQGAN prior, temporal parse-guided codebook predictor and temporal fidelity regulator. Motivation: landmark detection on low-quality faces is error-prone and inter-frame alignment errors cause discontinuous restoration — [arXiv 2404.13640](https://arxiv.org/abs/2404.13640v1), [IJCAI proceedings](https://www.ijcai.org/proceedings/2024/165) [S]

**SVFR and "stable" diffusion video face restoration (2025, recent)**

- SVFR (Wang et al., CVPR 2025): unified restoration/inpainting/colourisation built on Stable Video Diffusion; trained on VoxCeleb2, CelebV-Text and VFHQ. States that "image-based methods often suffer from jitter and misalignment along the temporal axis" — [SVFR, arXiv 2501.01235](https://arxiv.org/html/2501.01235v2) [V]
- SVFR Table 2, VFHQ-test (PSNR / IDS / VIDD lower-better / FVD lower-better) — [SVFR](https://arxiv.org/html/2501.01235v2) [V]: GPEN 26.24 / 0.786 / 0.575 / 412.8; CodeFormer 26.53 / 0.784 / 0.700 / 379.5; PGTFormer 29.00 / 0.845 / 0.577 / 154.9; KEEP 27.34 / 0.790 / 0.787 / 399.2; SVFR 29.56 / 0.902 / 0.479 / 89.3
- StableBFVR (Samsung Research): Stable-Diffusion-based blind face video restoration with temporal layers and nearby-frame attention; only a research blog post was found, no paper or code — [Samsung Research blog](https://research.samsung.com/blog/Blind-Face-Video-Restoration-with-Temporal-Consistent-Generative-Prior-and-Degradation-Aware-Prompt) [S]. "BFVR" in the brief appears to denote the task (blind face video restoration) and this method; no separate method called just "BFVR" was found.

**One-step and later models (late 2025-2026, recent)**

- VividFace (Zhang et al., arXiv Sept/Nov 2025): one-step flow-matching model on the Wan video generator. VFHQ-test Table 1 (PSNR / IDS / FVD) — KEEP 27.50 / 0.795 / 388.6; PGTFormer 28.78 / 0.861 / 197.0; SVFR 28.09 / 0.864 / 103.3; DicFace 28.25 / 0.885 / 340.8; SeedVR2-3B 27.75 / 0.889 / 116.6; VividFace 30.03 / 0.913 / 79.1; per-frame CodeFormer 27.27 / 0.772 / 332.0 — [VividFace, arXiv 2509.23584](https://arxiv.org/html/2509.23584v2) [V]
- Runtime for 81 frames at 512x512 on an A100: SVFR (30 steps) 94.60 s; SeedVR2-3B 19.98 s; VividFace (1 step) 7.43 s — [VividFace Table 3](https://arxiv.org/html/2509.23584v2) [V]
- VividFace uses landmark-type metrics AKD* and TLME* for "pose consistency" but reports no mouth- or lip-specific metric; on real-world RFV-LQ its own table shows it is not best on NIQE or MUSIQ despite the text's claim of leading on all metrics — [VividFace](https://arxiv.org/html/2509.23584v2) [V]
- DVFace (2026, described as a TPAMI-format manuscript): one-step diffusion with spatio-temporal dual-codebook priors — [arXiv 2604.14560](https://arxiv.org/pdf/2604.14560) [S]
- FADRA (2026): DiT-based video face restoration with a residual adaptation head; its authors report that a one-step image model is faster but far less temporally consistent (FVD 155.98 vs 38.97), and that some video restorers over-smooth fine eye detail — [FADRA project page](https://fadra-vfr.github.io/), [arXiv 2607.06389](https://arxiv.org/pdf/2607.06389) [S]

**Work that evaluates lip-related quantities during restoration**

- GAVN, "Audio-Assisted Face Video Restoration" (Cao et al., SJTU/ECNU, arXiv Aug 2025): feeds the audio track into an identity module alongside landmarks; evaluates with SyncNet confidence (Sync-C, higher better) and distance (Sync-D). VoxCeleb2 super-resolution: PSNR 36.15 vs BasicVSR++ 35.51; Sync-C 6.724 vs BasicVSR++ 6.544. Compression-artifact removal: PSNR 28.98 vs BasicVSR++ 28.69; Sync-C 4.846 vs DAVD-Net 4.679. Removing audio features changes Sync-C only from 4.8463 to 4.8340. No lip-reading or mouth-landmark metric — [GAVN, arXiv 2508.04161](https://arxiv.org/html/2508.04161v1) [V]
- Sharma, Dhall, Kumar, Bawa (arXiv Nov 2022, older), "Audio-visual video face hallucination with frequency supervision and cross modality support by speech based lip reading loss": VFH-GAN super-resolves 32x32 face crops to 128x128 using neighbouring frames and audio; adds a "lip reading loss" (L1 between features of a pretrained lip-reading network for generated and ground-truth sequences) explicitly "to address the issue of blurriness of mouth region and ensure the temporal consistency across the video frames"; trained on LRW, tested on GRID and LRS2; reports PSNR/SSIM/ERQA only (LRS2 ablation PSNR rises from 26.003 to 28.603 across loss combinations). A text search of the paper found no downstream lip-reading accuracy figure — [arXiv 2211.10883](https://arxiv.org/pdf/2211.10883) [V]
- A journal follow-up by an overlapping group, "Speech-aided facial video super resolution with accurate lip motion and enhanced frequency details", exists but was not opened — [Plymouth research portal](https://researchportal.plymouth.ac.uk/en/publications/speech-aided-facial-video-super-resolution-with-accurate-lip-moti/) [S]
- TaoMate-FVSR (Li et al., arXiv 2 Nov 2026, recent): audio-guided facial video restoration on a video diffusion transformer. States the central dilemma: enhancing existing mouth detail can keep structural errors, while regenerating it "can change facial identity and articulation". Reports lowest LPIPS/DISTS and "the best lip synchronization scores among the evaluated restoration baselines". The model deliberately corrects lip movements to match the audio; no code link on the arXiv page — [arXiv 2611.03393](https://arxiv.org/abs/2611.03393) [V, abstract only]

### Inferences
- Cross-paper rankings of video face models are unstable. KEEP's own table has KEEP ahead of CodeFormer and BasicVSR++ on every metric; SVFR's table gives KEEP a worse VIDD (0.787) than per-frame CodeFormer (0.700) and GPEN (0.575); VividFace's table gives KEEP a worse FVD (388.6) than per-frame CodeFormer (332.0). The FOS benchmark says VSR models are the most stable, while KEEP's table gives BasicVSR++ the worst sigma-AKD (4.64). Each paper retrains or re-degrades differently, so none of these rankings should be treated as settled.
- KEEP and PGTFormer are codebook models (KEEP is CodeFormer plus temporal filtering). Temporal filtering of latent codes reduces flicker but can also smooth or delay fast mouth transitions; no paper tests this. Fast articulations at 25 fps last 1-3 frames, so a recurrent prior that favours consistency is a specific risk for lip reading.
- All video face restoration evaluation is done at 512x512 output from roughly 128 px effective input (x4) or similar blind degradations; none approaches a 40 px face.
- Audio-assisted restoration (GAVN, TaoMate-FVSR, Sharma et al.) is unsuitable when the purpose is visual-only lip reading in noisy audio: the mouth it produces is partly derived from the audio, so the "visual" evidence would no longer be independent of the audio, and TaoMate-FVSR explicitly rewrites lip motion.
- SyncNet scores measure audio-visual timing correlation, not whether the correct viseme is shown; a small Sync-C difference (6.72 vs 6.54) says little about lip-reading accuracy.

### Gaps
- No video face restoration paper found reports lip-reading word error rate, viseme accuracy, or a mouth-only landmark metric before and after restoration.
- PGTFormer's numbers were only seen second-hand (SVFR and VividFace tables); its own paper was not opened.
- DVFace and FADRA details are from search snippets only. DicFace's own paper was not opened.
- KEEP's runtime and parameter count are not given in the paper text that was read.
- VFHQ identity count and exact clip statistics beyond "over 16,000 clips" were not confirmed.

## 4. Talking-face and lip-sync work: does restoration or enhancement disturb mouth shapes, and does resolution limit lip reading?

### Takeaway
No study was found that measures lip-sync or lip-reading scores before and after applying GFPGAN/CodeFormer-type enhancement, nor any that tests super-resolution as a pre-processing step for lip reading; the practice of running a face enhancer after Wav2Lip rests on anecdote. The nearest quantitative evidence is a 2017 study placing the resolution floor for (HMM-era) lip reading at about four pixels of closed-lip height, and a December 2026 preprint showing automatic lip readers are almost insensitive to flicker, twitch and a smudged mouth interior, and that blurring the mouth can even make it more readable.

### Cited Findings

- Bear, Harvey, Theobald, Lan (University of East Anglia; arXiv Oct 2017, older), "Resolution limits on visual speech recognition": two talkers recorded at 1440x1080, 60 fps, downsampled to 18 resolutions down to 42x32 and upsampled back; AAM features with HMM viseme recognisers. Lip height at rest was about 26 px (talker 1) and 17 px (talker 2) at full resolution. Findings: "a clear inflection point at around four pixels (two pixels per lip)"; "For successful lip-reading one needs a minimum four pixels across the closed lips"; "the remarkable resilience that computer lip-reading shows to resolution"; "resolution need not be that great for automatic lip-reading" — [arXiv 1710.01073](https://arxiv.org/html/1710.01073) [V]
- Modern lip-reading models already operate at low resolution: a CVPR 2022 sub-word lip-reading model reporting 22.6% WER on LRS2 uses 96x96 input crops — [Prajwal et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Prajwal_Sub-Word_Level_Lip_Reading_With_Visual_Attention_CVPR_2022_paper.pdf) [S]
- A 2025-era paper (FLARE) reports WER across video resolutions and says joint face-lip modelling improves robustness to degraded resolution; it does not involve a super-resolution step as far as the snippet shows — [ResearchGate entry](https://www.researchgate.net/publication/415846427_Learning_Visual_Speech_Representations_via_Cross-Modal_Distillation_and_Joint_Face-Lip_Modeling) [S]
- "Lip Readers Are Good Teachers but Blind Critics" (Chernev, arXiv 3 Dec 2026, recent; single author, one character, one voice, no human study): fine-tunes LatentSync 1.6 with a lip-reader loss; WER on 60 Harvard sentences (auto_avsr / AV-HuBERT) falls from 54% / 67% (stock) to 22% / 32%. A viewer "reported flicker, a twitch, a lack of expression and a smudged mouth interior", yet calibrated versions of these defects "move the readers by at most 0.03 nats" while the fine-tuning gain exceeds 1 nat; blurring the plain render's mouth made it more readable. "We trace the twitch to LatentSync's per-frame face alignment and fix it with temporal smoothing" — [arXiv 2612.05183](https://arxiv.org/abs/2612.05183) [V, abstract page]
- Wav2Lip's open-source model generates a low-resolution face region and the authors advertise a separate HD model with a 192x288 generated face, which is why enhancers are commonly chained after it — [Wav2Lip README](https://github.com/Rudrabha/Wav2Lip) [V]
- Community pipelines chain Wav2Lip then CodeFormer or GFPGAN, with README-level claims only (for example a Wav2Lip-CodeFormer project stating it is better than Wav2Lip-GFPGAN); no measurements — [Wav2Lip-CodeFormer (Gitee)](https://gitee.com/shuyanRTX/Wav2Lip-CodeFormer) [S]
- Wav2Lip Studio documentation warns that low CodeFormer fidelity "may significantly alter the person's facial appearance and cause noticeable flickering between frames" — [HF model card](https://huggingface.co/numz/wav2lip_studio) [S]
- One talking-head paper (LaDTalk / "Lipschitz-Driven Noise Robustness in VQ-AE for High-Frequency Texture Repair in ID-Specific Talking Heads", arXiv Oct 2024, revised June 2025) was summarised in search as saying GFPGAN and CodeFormer maintain the base model's lip-synchronisation performance but lack fidelity for identity-specific heads; the abstract, which was opened, does not contain that statement, so it is unconfirmed — [arXiv 2410.00990](https://arxiv.org/abs/2410.00990) [S for the claim; V for the abstract]
- Talking-face papers that use GFPGAN as a final upscaling step typically report LSE-C/LSE-D for the base generator rather than isolating the enhancer's effect (example: an audio-visual speech-representation "expert" paper trains at 96x96 because high-resolution lip-sync learning is harder, then applies GFPGAN) — [Yaman et al., CVPRW 2024](https://arxiv.org/pdf/2405.04327) [S]
- Talking-head work uses mouth landmark error (LME) for lip accuracy and vertex jitter for temporal consistency (VLOGGER), and earlier work attributes residual flicker to mouth and jawline landmark jitter — [VLOGGER](https://enriccorona.github.io/vlogger/paper.pdf), [Everybody's Talkin', arXiv 2001.05201](https://arxiv.org/pdf/2001.05201) [S]

### Inferences
- A face 40 px wide has a mouth roughly 12-16 px wide and a closed-lip height of only a few pixels, which places this footage near Bear et al.'s four-pixel floor. That floor comes from an AAM/HMM pipeline on clean, uncompressed video downsampled in software; compression at 352x288 will make the effective resolution worse. The pixel estimate for the mouth is a proportional guess, not a measurement of the actual footage.
- Bear et al.'s protocol (downsample, then interpolate back up, then recognise) is itself evidence that plain interpolation to the recogniser's input size is the baseline that any learned upscaler has to beat. Lip-reading front ends resize the mouth crop to 88-96 px regardless, so a 40 px face is being upsampled only about 3-4x for the mouth region by bicubic interpolation already.
- The December 2026 preprint suggests lip readers key on coarse mouth dynamics, not fine texture: defects that are obvious to people barely move reader scores, and blur can help. This implies that the texture and sharpness that face restorers add is unlikely to help a lip reader, while any change to coarse mouth shape is what would hurt. It is a single-author preprint on a synthetic character, so the weight is limited.
- The same preprint's finding that per-frame face alignment causes mouth twitch is directly relevant: any per-frame face-restoration pipeline (detect, align to 512 px template, restore, paste back) introduces alignment jitter independent of the restorer, and landmark detection on 40 px compressed faces will be noisy (the same concern motivates PGTFormer's alignment-free design).
- Because no one has published the before/after measurement, the decision has to rest on a local experiment: take clean lip-reading test video, degrade it to the target condition (40 px face, CIF, 25 fps, matching codec and bitrate), and compare lip-reading WER for (a) bicubic upsampling, (b) a regression VSR model such as BasicVSR++, (c) a per-frame face restorer, (d) a video face restorer such as KEEP, plus mouth-landmark trajectory error against the clean original.

### Gaps
- No experiment found that compares lip-reading WER with and without super-resolution or face restoration as pre-processing. Two targeted searches returned none.
- No study found that reports LSE-C/LSE-D or mouth landmark error before versus after GFPGAN/CodeFormer/GPEN enhancement of lip-synced video.
- The "Towards Generating Ultra-High Resolution Talking-Face Videos with Lip synchronization" paper (IIIT Hyderabad, 2023/2024) surfaced in search but was not opened; whether it measures sync loss from its super-resolution stage is unknown — [paper PDF](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/Ultra-High.pdf) [S]
- No evidence found on how modern neural lip readers (AV-HuBERT, auto_avsr) degrade with face size below 50 px in compressed video, other than the FLARE lead which was not opened.

## 5. Licences of released code and weights, and compute cost

### Takeaway
Among video SR models, the BasicVSR family (BasicSR/MMagic), RealBasicVSR, Real-ESRGAN and SeedVR/SeedVR2 are permissively licensed, while VRT/RVRT are CC BY-NC; among face models, CodeFormer, KEEP and Upscale-A-Video are under the non-commercial NTU S-Lab licence, PGTFormer and DFDNet are non-commercial, SVFR's weights are non-commercial, and GFPGAN is Apache-2.0 for its own code but bundles StyleGAN2-derived code carrying NVIDIA's non-commercial licence text. Regression VSR models are 6-36 M parameters; diffusion models take 7-450 s per 81-frame 512 px clip on an A100.

### Cited Findings

**Licences (checked 2026-12-19 from repository licence files, READMEs or GitHub licence metadata) [V]**

| Method | Licence as found | Source |
|---|---|---|
| EDVR (original repo) | README: "released under the Apache 2.0 license" (GitHub detects no licence file at root) | [xinntao/EDVR](https://github.com/xinntao/EDVR) |
| BasicVSR / IconVSR / EDVR in BasicSR | Apache-2.0 | [XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR) |
| BasicVSR family in MMagic | Apache-2.0 | [open-mmlab/mmagic](https://github.com/open-mmlab/mmagic) |
| BasicVSR++ | Apache-2.0 | [ckkelvinchan/BasicVSR_PlusPlus](https://github.com/ckkelvinchan/BasicVSR_PlusPlus) |
| RealBasicVSR | Apache-2.0 | [ckkelvinchan/RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR) |
| Real-ESRGAN (incl. animevideov3, general-x4v3) | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| VRT | CC BY-NC 4.0 (non-commercial) | [JingyunLiang/VRT](https://github.com/JingyunLiang/VRT) |
| RVRT | CC BY-NC 4.0 (non-commercial) | [JingyunLiang/RVRT](https://github.com/JingyunLiang/RVRT) |
| PSRT | No licence detected in repo metadata or README | [XPixelGroup/RethinkVSRAlignment](https://github.com/XPixelGroup/RethinkVSRAlignment) |
| Upscale-A-Video | S-Lab License 1.0 (non-commercial) | [sczhou/Upscale-A-Video](https://github.com/sczhou/Upscale-A-Video) |
| MGLD-VSR | GitHub reports a non-standard ("Other") licence; text not read | [IanYeung/MGLD-VSR](https://github.com/IanYeung/MGLD-VSR) |
| VEnhancer | No licence detected; none mentioned in README | [Vchitect/VEnhancer](https://github.com/Vchitect/VEnhancer) |
| STAR | No LICENSE file; README: I2VGen-XL-based models under MIT, CogVideoX-5B-based model under the CogVideoX License | [NJU-PCALab/STAR](https://github.com/NJU-PCALab/STAR) |
| SeedVR | Apache-2.0 | [IceClear/SeedVR](https://github.com/IceClear/SeedVR) |
| SeedVR2 | Apache-2.0 | [IceClear/SeedVR2](https://github.com/IceClear/SeedVR2) |
| GFPGAN | Apache-2.0 "except for the third-party components listed below"; the list includes StyleGAN2 code ("modified from the repository stylegan2-pytorch") with the NVIDIA licence reproduced, which restricts use to "non-commercially ... research or evaluation purposes only" | [TencentARC/GFPGAN LICENSE](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE) |
| GPEN | No licence file; README says the released weights are "not our best model due to commercial issues" and a 2048 model was taken down for commercial reasons | [yangxy/GPEN](https://github.com/yangxy/GPEN) |
| CodeFormer | NTU S-Lab License 1.0: "Redistribution and use for non-commercial purpose" | [sczhou/CodeFormer LICENSE](https://github.com/sczhou/CodeFormer/blob/master/LICENSE) |
| RestoreFormer | Apache-2.0 | [wzhouxiff/RestoreFormer](https://github.com/wzhouxiff/RestoreFormer) |
| RestoreFormer++ | Apache-2.0 | [wzhouxiff/RestoreFormerPlusPlus](https://github.com/wzhouxiff/RestoreFormerPlusPlus) |
| VQFR | Apache-2.0 "except for the third-party components listed below" (list not read) | [TencentARC/VQFR](https://github.com/TencentARC/VQFR) |
| DFDNet | CC BY-NC-SA 4.0 | [csxmli2016/DFDNet](https://github.com/csxmli2016/DFDNet) |
| DiffBIR | Apache-2.0 | [XPixelGroup/DiffBIR](https://github.com/XPixelGroup/DiffBIR) |
| DR2 | MIT | [Kaldwin0106/DR2_Drgradation_Remover](https://github.com/Kaldwin0106/DR2_Drgradation_Remover) |
| KEEP | NTU S-Lab License 1.0 (non-commercial) | [jnjaby/KEEP](https://github.com/jnjaby/KEEP) |
| PGTFormer | Custom licence: "Redistribution and use for non-commercial purposes" (Xidian University) | [kepengxu/PGTFormer](https://github.com/kepengxu/PGTFormer) |
| SVFR | Code MIT; "The pretrained models ... are available for non-commercial research purposes only" | [wangzhiyaoo/SVFR](https://github.com/wangzhiyaoo/SVFR) |
| Wav2Lip (open-source model) | "can only be used for personal/research/non-commercial purposes"; trained on LRS2, "any form of commercial use is strictly prohibited" | [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip) |

- GFPGAN's README links a pretrained StyleGAN2 checkpoint (`StyleGAN2_512_Cmul1_FFHQ_B12G4_scratch_800k.pth`) as a training dependency, confirming the dependence on StyleGAN2 weights for the original version; the "clean" version removes the need for custom CUDA extensions — [GFPGAN README](https://github.com/TencentARC/GFPGAN) [V]

**Compute cost**

- Parameters of regression VSR models: EDVR 20.6 M; BasicVSR 6.3 M; IconVSR 8.7 M; BasicVSR++ 7.3 M; VRT 35.6 M; RVRT 10.8 M; PSRT-recurrent 13.4 M; (single-image SwinIR 11.9 M for reference) — [PSRT Table 8](https://ar5iv.labs.arxiv.org/html/2207.08494) [V]
- Real-ESRGAN small video models are described by the authors as "XS size" (animevideov3) and "tiny small model (consume much fewer GPU memory and time)" (general-x4v3); no numeric speed given in those documents — [model zoo](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md) [V]
- Diffusion-based restoration, 81 frames at 512x512, one 80 GB A100: MGLD-VSR 98.73 s (50 steps); STAR 456.83 s (15 steps); SeedVR-3B 151.43 s (50 steps); SeedVR2-3B 19.98 s (1 step); SVFR 94.60 s (30 steps); VividFace 7.43 s (1 step) — [VividFace Table 3](https://arxiv.org/html/2509.23584v2) [V]
- SeedVR2 is released in 3B and 7B parameter variants (names "SeedVR2-3B" in the VividFace table and "SeedVR2 7B" on the model card) — [VividFace](https://arxiv.org/html/2509.23584v2) [V], [HF model card](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) [S]
- SeedVR2's paper claims over 4x speed-up against existing diffusion video restoration methods — [arXiv 2506.05301](https://arxiv.org/abs/2506.05301) [S]

### Inferences
- If the project may ever be used commercially, the usable set is narrow: BasicVSR/BasicVSR++/RealBasicVSR via BasicSR or MMagic (Apache-2.0), Real-ESRGAN (BSD-3), SeedVR/SeedVR2 (Apache-2.0), RestoreFormer/RestoreFormer++ (Apache-2.0), DiffBIR (Apache-2.0 code), DR2 (MIT). CodeFormer, KEEP, PGTFormer, DFDNet, VRT, RVRT, Upscale-A-Video and SVFR's weights are non-commercial. GFPGAN's position is ambiguous because of the bundled NVIDIA-licensed StyleGAN2 code.
- Code licence and weight licence can differ (SVFR is the explicit example). Weights for most face models were trained on FFHQ and/or VFHQ/VoxCeleb data, which carry their own terms; this was not checked per model and should be before any commercial use.
- At 40 px faces the pixel counts are tiny, so regression VSR models of 6-11 M parameters applied to a face/mouth crop (not the whole frame) should be cheap; the published timings for diffusion models (7-450 s per 3-second clip at 512 px on an A100) are orders of magnitude heavier and would dominate a lip-reading pipeline. No timing for the regression models on small crops was found, so this is an expectation, not a measurement.

### Gaps
- PULSE: the original repository URL has moved; its licence was not verified.
- MGLD-VSR and VQFR third-party licence details were not read. PSRT and VEnhancer have no detectable licence, which legally means no permission is granted by default.
- Dataset-derived restrictions on weights (FFHQ, VFHQ, VoxCeleb, LRS2) were not checked per model.
- Parameter counts and speeds for GFPGAN, GPEN, CodeFormer, RestoreFormer, VQFR, DiffBIR, DR2, KEEP and PGTFormer were not found in the sources read; frames-per-second figures for BasicVSR-family models were not retrieved.
