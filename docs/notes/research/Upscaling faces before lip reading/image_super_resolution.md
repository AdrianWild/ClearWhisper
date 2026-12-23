# Single-image super-resolution (general SISR): landmark papers, fidelity vs hallucination, licences

Research date: 2026-12-19. Scope: general single-image SR only (no video SR, no face-specific restoration).
Era labels used below: **[OLDER]** = 2014-2021, **[MID]** = 2022-2024, **[RECENT]** = 2025-2026.
Provenance labels: every bullet under "Cited Findings" was read in this session from the linked page (arXiv abstract/metadata, arXiv HTML full text, or GitHub API/licence file). Items I know only from background knowledge and did not re-verify are placed under "Gaps" and labelled as such.

## 1. What did the landmark papers contribute (SRCNN, VDSR, EDSR, RCAN, SRGAN, ESRGAN, Real-ESRGAN, BSRGAN, SwinIR, HAT, DAT, MambaIR)?

### Takeaway
The field split early into two lines: regression networks trained with pixel losses (SRCNN -> VDSR -> EDSR -> RCAN -> SwinIR -> HAT/DAT -> MambaIR/MambaIRv2), which compete on PSNR and have gained only about 0.7 dB on Set5 x4 between EDSR (2017) and MambaIRv2-L (2025), and GAN-trained networks (SRGAN -> ESRGAN -> BSRGAN/Real-ESRGAN), which explicitly give up PSNR to synthesise texture. All the classical-benchmark numbers are for clean bicubic downsampling, which is not the degradation present in compressed video frames.

### Cited Findings

**Regression / fidelity-oriented line**

- **[OLDER] SRCNN** (Dong et al., arXiv submitted 2014-12-31, arXiv comment says "journal" version): first end-to-end deep CNN for SR; "directly learns an end-to-end mapping between the low/high-resolution images", shows sparse-coding SR can be viewed as a deep CNN, lightweight structure. — [arXiv 1501.00092](https://arxiv.org/abs/1501.00092)
- **[OLDER] VDSR** (Kim et al., CVPR 2016 Oral): 20 weight layers inspired by VGG; learns residuals only; learning rates "10^4 times higher than SRCNN" enabled by adjustable gradient clipping. — [arXiv 1511.04587](https://arxiv.org/abs/1511.04587)
- **[OLDER] EDSR / MDSR** (Lim et al., CVPR 2017 Workshop; NTIRE 2017 best paper and challenge winner): removes "unnecessary modules in conventional residual networks" and widens the model; MDSR handles several scales in one model. — [arXiv 1707.02921](https://arxiv.org/abs/1707.02921)
- **[OLDER] RCAN** (Zhang et al., ECCV 2018): residual-in-residual structure for very deep networks plus channel attention; long/short skip connections let "abundant low-frequency information" bypass so the network focuses on high-frequency information. — [arXiv 1807.02758](https://arxiv.org/abs/1807.02758)
- **[OLDER] SwinIR** (Liang et al., arXiv 2021-08): Swin-Transformer restoration baseline (residual Swin Transformer blocks); covers classical, lightweight and real-world SR, denoising and JPEG artifact reduction; claims gains of "up to 0.14~0.45dB" with "up to 67%" fewer parameters. — [arXiv 2108.10257](https://arxiv.org/abs/2108.10257)
- **[MID] HAT** (Chen et al., CVPR 2023): Hybrid Attention Transformer combining channel attention and window self-attention plus an overlapping cross-attention module; same-task ImageNet pre-training; abstract claims ">1dB" over prior state of the art. The full text is less uniform: the introduction gives 0.3-1.2 dB and the largest gap is on Urban100 x2 for pre-trained HAT vs SwinIR, so the ">1dB" headline is a best-case figure. HAT has 20.8M parameters; training on DF2K (DIV2K+Flickr2K), pre-training on full ImageNet (1.28M images). — [arXiv 2205.04437 abstract](https://arxiv.org/abs/2205.04437); [HAT full text](https://arxiv.org/html/2205.04437v3)
- **[MID] DAT** (Chen et al., ICCV 2023): Dual Aggregation Transformer alternating spatial and channel self-attention across blocks, with an adaptive interaction module and spatial-gate feed-forward network. — [arXiv 2308.03364](https://arxiv.org/abs/2308.03364)
- **[MID] ATD** (Zhang et al., arXiv 2024-01): adaptive token dictionary and category-based self-attention to get past the local-window limit of SR transformers. — [arXiv 2401.08209](https://arxiv.org/abs/2401.08209)
- **[MID] DRCT** (Hsu et al., CVPR 2024 Workshop / NTIRE): dense-residual-connected Swin transformer addressing an "information bottleneck" where feature-map intensity is suppressed near the network end. — [arXiv 2404.00722](https://arxiv.org/abs/2404.00722)
- **[MID] MambaIR** (Guo et al., ECCV 2024): state-space (Mamba) restoration baseline with local enhancement and channel attention; "outperforms SwinIR by up to 0.45dB on image SR, using similar computational cost but with a global receptive field". — [arXiv 2402.15648](https://arxiv.org/abs/2402.15648)
- **[RECENT] MambaIRv2** (Guo et al., CVPR 2025): "attentive state-space" giving Mamba non-causal modelling; claims +0.35 dB over SRFormer on lightweight SR with 9.3% fewer parameters and up to +0.29 dB over HAT on classic SR. — [arXiv 2411.15269](https://arxiv.org/abs/2411.15269)

**Headline x4 numbers (classical bicubic benchmark, PSNR dB / SSIM, models trained on DF2K unless noted).** Taken verbatim from the comparison table in the MambaIRv2 paper; the EDSR, RCAN, SwinIR and HAT rows match the HAT paper's own table. — [MambaIRv2 Table 4](https://arxiv.org/html/2411.15269v2); [HAT Table 6](https://arxiv.org/html/2205.04437v3)

| Method (year) | Params | Set5 | Set14 | B100 | Urban100 | Manga109 |
|---|---|---|---|---|---|---|
| EDSR (2017) | 43.0M | 32.46/0.8968 | 28.80/0.7876 | 27.71/0.7420 | 26.64/0.8033 | 31.02/0.9148 |
| RCAN (2018) | 15.6M | 32.63/0.9002 | 28.87/0.7889 | 27.77/0.7436 | 26.82/0.8087 | 31.22/0.9173 |
| SwinIR (2021) | 11.9M | 32.92/0.9044 | 29.09/0.7950 | 27.92/0.7489 | 27.45/0.8254 | 32.03/0.9260 |
| MambaIR (2024) | 20.4M | 33.03/0.9046 | 29.20/0.7961 | 27.98/0.7503 | 27.68/0.8287 | 32.32/0.9272 |
| DAT (2023) | 14.8M | 33.08/0.9055 | 29.23/0.7973 | 28.00/0.7515 | 27.87/0.8343 | 32.51/0.9291 |
| HAT (2023) | 20.8M | 33.04/0.9056 | 29.23/0.7973 | 28.00/0.7517 | 27.97/0.8368 | 32.48/0.9292 |
| MambaIRv2-B (2025) | 23.1M | 33.14/0.9057 | 29.23/0.7975 | 28.00/0.7511 | 27.89/0.8344 | 32.57/0.9295 |
| MambaIRv2-L (2025) | 34.2M | 33.19/0.9062 | 29.29/0.7982 | 28.01/0.7521 | 28.07/0.8383 | 32.66/0.9304 |

- HAT-L with ImageNet pre-training reaches 33.30/0.9083 (Set5), 29.47/0.8015 (Set14), 28.09/0.7551 (BSD100), 28.60/0.8498 (Urban100), 33.09/0.9335 (Manga109) at x4. — [HAT Table 6](https://arxiv.org/html/2205.04437v3)

**GAN / perceptual line**

- **[OLDER] SRGAN** (Ledig et al., CVPR oral per arXiv comment; arXiv 2016-09): first framework "capable of inferring photo-realistic natural images for 4x upscaling factors"; perceptual loss = adversarial loss + VGG-feature content loss. The abstract states the motivation directly: MSE-minimising estimates "have high peak signal-to-noise ratios, but they are often lacking high-frequency details". — [arXiv 1609.04802](https://arxiv.org/abs/1609.04802)
- **[OLDER] ESRGAN** (Wang et al., ECCV 2018 Workshop; won PIRM2018-SR Region 3): RRDB block without batch norm, relativistic discriminator, perceptual loss on pre-activation features. The abstract itself uses the word: SRGAN's "hallucinated details are often accompanied with unpleasant artifacts". — [arXiv 1809.00219](https://arxiv.org/abs/1809.00219)
- **[OLDER] BSRGAN** (Zhang et al., ICCV 2021) and **Real-ESRGAN** (Wang et al., arXiv 2021-07, listed as "Tech Report"): covered in section 4 (degradation modelling).

### Inferences
- Progress on the classical fidelity benchmark has nearly saturated: EDSR (2017) to MambaIRv2-L (2025) is +0.73 dB on Set5 x4 and +0.30 dB on B100 x4. The larger gains (Urban100, Manga109) are on images with repeated structure that long-range attention exploits; a 40 px face crop has little such self-similarity, so the practical difference between SwinIR, HAT, DAT and MambaIRv2 for this use case is probably small. This is an inference; no source tested face crops of this size.
- All numbers above are for bicubic-downsampled clean images. They say nothing about behaviour on H.26x/MPEG-compressed CIF video frames (see section 4).
- Even the abstracts of the GAN papers describe their own output as "hallucinated" texture, so the fidelity/perceptual split is acknowledged by the authors, not only by critics.

### Gaps
- SRCNN and VDSR headline PSNR figures were not retrieved in this session (the RCAN abstract page carries no table). From background knowledge, x4 Set5 PSNR is roughly 30.5 dB (SRCNN) and 31.35 dB (VDSR) against about 28.4 dB for bicubic; treat as unverified. The RCAN full text at https://arxiv.org/html/1807.02758v2 has the table.
- Venues not confirmed by the retrieved metadata (background knowledge only): SRCNN at ECCV 2014 with the extended version in TPAMI 2016; SRGAN at CVPR 2017; SwinIR at ICCV 2021 Workshops; Real-ESRGAN at ICCV 2021 Workshops.
- HAT-L parameter count was not stated in the retrieved text.
- I found no evidence for or against any 2026 transformer/Mamba backbone clearly superseding HAT/DAT/MambaIRv2 on the classical benchmark; the NTIRE 2026 report (section 5) shows top teams still building on HAT, DAT and MambaIRv2.

## 2. Diffusion-based super-resolution (SR3, StableSR, DiffBIR, SeeSR, SUPIR, ResShift, one-step variants): what they achieve and what is said about fidelity and hallucination

### Takeaway
Diffusion SR gives the best no-reference "looks real" scores but consistently lower PSNR/SSIM than GAN or regression models, and the papers themselves repeatedly name fidelity loss as the problem they are patching (feature wrapping in StableSR, guidance in DiffBIR, restoration-guided sampling in SUPIR, LQ-as-starting-point in OSEDiff). One-step distilled models (2024-2026) cut cost by 10-100x and remove sampling randomness, but they still rely on a text-to-image prior and do not close the fidelity gap to GAN models on RealSR/DRealSR.

### Cited Findings

**Methods**

- **[OLDER] SR3** (Saharia et al., arXiv 2021-04): conditional DDPM that starts from pure Gaussian noise and iteratively refines. On 8x face SR, human fool rate "close to 50%" while "GANs do not exceed a fool rate of 34%". — [arXiv 2104.07636](https://arxiv.org/abs/2104.07636)
- SR3 16x16 -> 128x128 faces: PSNR 23.04 / SSIM 0.65 for SR3 vs 23.96 / 0.69 for the regression baseline (PULSE 16.88, FSRGAN 23.01). "Consistency" (MSE between the downsampled output and the LR input, x10^-5): SR3 2.68, regression 2.71, FSRGAN 33.8, PULSE 161.1. ImageNet 64 -> 256: regression PSNR 27.9 vs SR3 26.4, but FID 15.2 vs 5.2. The authors argue PSNR/SSIM "do not correlate well with human perception" at low input resolution and large magnification, and describe regression outputs as faithful but blurry. — [SR3 full text](https://arxiv.org/html/2104.07636v2)
- **[MID] StableSR** (Wang et al., IJCV 2024): uses a frozen pre-trained text-to-image diffusion model with a time-aware encoder for blind SR; adds a "controllable feature wrapping module" explicitly "to remedy the loss of fidelity caused by the inherent stochasticity of diffusion models", exposing a scalar quality/fidelity knob. — [arXiv 2305.07015](https://arxiv.org/abs/2305.07015)
- **[MID] ResShift** (Yue et al., NeurIPS 2023 Spotlight): builds a Markov chain that shifts the residual between HR and LR images, needing only 15 sampling steps; trained from scratch rather than on a text-to-image prior (119M parameters total). — [arXiv 2307.12348](https://arxiv.org/abs/2307.12348); parameter count from [OSEDiff Table 2](https://arxiv.org/html/2406.08177v3)
- **[MID] DiffBIR** (Lin et al., arXiv 2023-08): two stages, (1) degradation removal with a restoration module giving "high-fidelity restored results", (2) "information regeneration" with IRControlNet on a latent diffusion model that "generat[es] the lost image content"; a region-adaptive guidance scale lets users "balance realness and fidelity". — [arXiv 2308.15070](https://arxiv.org/abs/2308.15070)
- **[MID] SeeSR** (Wu et al., CVPR 2024): motivated by the observation that with heavily degraded inputs "the content of reproduced high-resolution image may have semantic errors"; adds degradation-aware tag prompts and injects the LR image into the initial noise "to mitigate the diffusion model's tendency to generate excessive random details". — [arXiv 2311.16518](https://arxiv.org/abs/2311.16518)
- **[MID] SUPIR** (Yu et al., CVPR 2024): SDXL base (2.6B parameters) with a trimmed-encoder adaptor and ZeroSFT connector; trained on about 20M 1024x1024 images with captions, 64 A6000 GPUs for 10 days; LLaVA-v1.5-13B writes the prompt at test time; negative-quality prompts. Authors call the generative prior "a double-edged sword" and add restoration-guided sampling; in their ablation a weak guidance setting (tau_r = 6) "produces texture absent from the input, especially in flat areas". — [arXiv 2401.13627](https://arxiv.org/abs/2401.13627); [SUPIR full text](https://arxiv.org/html/2401.13627v2)
- **[MID] SinSR** (Wang et al., arXiv 2023-11): distils ResShift's deterministic sampling into a one-step student with a consistency-preserving loss. — [arXiv 2311.14760](https://arxiv.org/abs/2311.14760)
- **[MID] AddSR** (Xie et al., arXiv 2024-04): adversarial diffusion distillation plus ControlNet; timestep-adaptive ADD "to address the perception-distortion imbalance problem introduced by original ADD"; "7x faster than SeeSR". — [arXiv 2404.01717](https://arxiv.org/abs/2404.01717)
- **[MID] OSEDiff** (Wu et al., NeurIPS 2024): one-step; takes the LQ image itself as the diffusion starting point because "the random noise introduces uncertainty in the output, which is unfriendly to image restoration tasks"; LoRA-style trainable layers (8.5M trainable of 1775M) on SD 2.1-base with variational score distillation; trained on LSDIR plus 10K FFHQ faces using the Real-ESRGAN degradation pipeline. — [arXiv 2406.08177](https://arxiv.org/abs/2406.08177); [OSEDiff full text](https://arxiv.org/html/2406.08177v3)
- **[MID] S3Diff** (arXiv 2024-09): one-step with degradation-guided LoRA. **TSD-SR** (arXiv 2024-11): target score distillation, "40 times faster than SeeSR". **PiSA-SR** (arXiv 2024-12): two LoRA modules, one trained with L2 for pixel-level regression and one with LPIPS + classifier score distillation for semantic detail, with two inference-time guidance scales to dial fidelity versus generated detail. **InvSR** (CVPR 2025): diffusion inversion with a noise predictor, 1-5 steps. — [S3Diff](https://arxiv.org/abs/2409.17058); [TSD-SR](https://arxiv.org/abs/2411.18263); [PiSA-SR](https://arxiv.org/abs/2412.03017); [InvSR](https://arxiv.org/abs/2412.09013)
- **[RECENT] HYPIR** (arXiv 2025-07): initialises a restoration network from a pre-trained diffusion model and fine-tunes with adversarial training only, single forward pass; frames MSE, GAN and diffusion methods as each failing "to achieve a good balance between restoration quality, fidelity, and speed". — [arXiv 2507.20590](https://arxiv.org/abs/2507.20590)
- **[RECENT] 2026 one-step work** (search-result level only, not read in full): SANA-SR (32x compression autoencoder + linear-attention DiT, May 2026), StrSR (one-step distillation for diffusion-transformer SR, reports "grid-like periodic artifacts" in existing methods, March 2026), TADSR (time-aware VAE encoder with a controllable fidelity-realism trade-off, revised Feb 2026), SMFSR (SplitMeanFlow + GAN refinement). — [SANA-SR](https://arxiv.org/html/2605.23451); [StrSR](https://arxiv.org/html/2603.06275); [TADSR](https://arxiv.org/abs/2508.16557v3); [SMFSR](https://arxiv.org/pdf/2605.09328)
- NTIRE 2026 perceptual-track entries used one-step diffusion on newer bases: VEPG used OMGSR on FLUX.2-klein-base (4B); HONORAICamera used Z-Image-Turbo. — [NTIRE 2026 x4 report](https://arxiv.org/html/2604.14558v1)

**Head-to-head numbers on real-world benchmarks (x4, as reported in the OSEDiff paper; "sN" = N sampling steps)** — [OSEDiff Tables 1, 2 and 8](https://arxiv.org/html/2406.08177v3)

| Method | Family | RealSR PSNR | RealSR SSIM | RealSR LPIPS | RealSR MUSIQ | DRealSR PSNR | DRealSR SSIM | DRealSR LPIPS |
|---|---|---|---|---|---|---|---|---|
| BSRGAN | GAN | 26.39 | 0.7654 | 0.2670 | 63.21 | 28.75 | 0.8031 | 0.2883 |
| Real-ESRGAN | GAN | 25.69 | 0.7616 | 0.2727 | 60.18 | 28.64 | 0.8053 | 0.2847 |
| ResShift-s15 | diffusion (from scratch) | 26.31 | 0.7421 | 0.3460 | 58.43 | 28.46 | 0.7673 | 0.4006 |
| SinSR-s1 | one-step (ResShift distilled) | 26.28 | 0.7347 | 0.3188 | 60.80 | 28.36 | 0.7515 | 0.3665 |
| StableSR-s200 | SD prior | 24.70 | 0.7085 | 0.3018 | 65.78 | 28.03 | 0.7536 | 0.3284 |
| DiffBIR-s50 | SD prior | 24.75 | 0.6567 | 0.3636 | 64.98 | 26.71 | 0.6571 | 0.4557 |
| SeeSR-s50 | SD prior | 25.18 | 0.7216 | 0.3009 | 69.77 | 28.17 | 0.7691 | 0.3189 |
| PASD-s20 | SD prior | 25.21 | 0.6798 | 0.3380 | 68.75 | 27.36 | 0.7073 | 0.3760 |
| OSEDiff-s1 | one-step SD prior | 25.15 | 0.7341 | 0.2921 | 69.09 | 27.92 | 0.7835 | 0.2968 |

- Cost on a 512x512 output, A100 GPU: StableSR 200 steps / 11.50 s / 1410M params; DiffBIR 50 / 2.72 s / 1717M; SeeSR 50 / 4.30 s / 2524M; PASD 20 / 2.80 s / 1900M; ResShift 15 / 0.71 s / 119M; SinSR 1 / 0.13 s / 119M; OSEDiff 1 / 0.11 s / 1775M. — [OSEDiff Table 2](https://arxiv.org/html/2406.08177v3)
- SUPIR's own Table 1 (x4 synthetic): SUPIR PSNR 22.66 / SSIM 0.5763 / LPIPS 0.2662 versus BSRGAN 25.06 / 0.6741 / 0.2159 and Real-ESRGAN 24.26 / 0.6657 / 0.2116; SUPIR leads only on no-reference scores (ManIQA 0.4738, ClipIQA 0.8049, MUSIQ 73.83). At x8: SUPIR 20.68 / 0.4488 / 0.3749 versus BSRGAN 22.26 / 0.5212 / 0.3523. The authors acknowledge the "disadvantages" on full-reference metrics and argue those metrics need reconsidering. — [SUPIR full text](https://arxiv.org/html/2401.13627v2)

**What the literature says about fidelity and hallucination of these models**

- The OSEDiff authors excluded SUPIR from their comparison because it yields "rich yet excessive details, which are however unfaithful to the input image"; they describe PASD as generating excessive and unnatural details and attribute unnatural detail in SeeSR to random noise sampling. They also state that OSEDiff, "like other SD-based methods", struggles with fine structures such as small scene text. — [OSEDiff full text](https://arxiv.org/html/2406.08177v3)
- SUPIR authors: negative prompts can introduce artifacts when the low-quality input lacks clear semantics. — [SUPIR full text](https://arxiv.org/html/2401.13627v2)
- Moser et al. diffusion-SR survey (arXiv 2024-01, v3 June 2024) lists open problems of diffusion SR: "high computational demands, comparability, lack of explainability, color shifts, and more". — [arXiv 2401.00736](https://arxiv.org/abs/2401.00736)
- NTIRE 2026 report: generative priors help perceptual quality but can hurt structural consistency; adding a CLIP loss to raise CLIP-IQA "may also introduce pseudo-textures and high-frequency artifacts". — [NTIRE 2026 x4 report](https://arxiv.org/html/2604.14558v1)
- Measured hallucination scores for these models are in section 3.

### Inferences
- On the two real-photo benchmarks, the GAN models (BSRGAN, Real-ESRGAN) have higher PSNR and SSIM, and also lower LPIPS, than every SD-prior diffusion model in the table; the diffusion models win only on no-reference quality scores (MUSIQ, CLIPIQA). For a task where the output is consumed by a recognition model rather than a human viewer, no-reference "looks good" scores have no obvious value, so the diffusion family's main advantage does not apply.
- Every SD-prior method listed has 1.4-2.5B parameters and was trained on 512-1024 px natural images; SUPIR conditions on a caption of the degraded image. A 40 px face is far below the semantic resolution these priors expect, which is the regime in which SeeSR's authors warn of "semantic errors" and SUPIR's authors report artifacts "when the LQ input lacks clear semantics". Expect more, not less, invention at this input size. (Inference; no source tested 40 px inputs.)
- SR3's consistency result shows a diffusion model can stay consistent with the LR input after re-downsampling while still inventing the high-frequency content: LR-consistency does not imply the added detail is correct. For lip reading, the invented detail is exactly the part that matters (lip contour, teeth, tongue visibility).
- One-step models are deterministic given the input (no noise sampling), which removes frame-to-frame sampling variance as a source of flicker, but the methods are still single-image and none of the cited papers evaluates temporal consistency.

### Gaps
- No retrieved source evaluates any of these models on inputs as small as about 40 px, or on face/mouth crops from compressed CIF video. SR3's 16x16 -> 128x128 face experiment is the nearest, and it is on clean downsampled CelebA-HQ.
- SR3 venue was not shown in the retrieved text (background knowledge: published in TPAMI). DiffBIR and SinSR venues likewise not shown (background knowledge: ECCV 2024 and CVPR 2024). AddSR venue unknown.
- The 2026 one-step papers (SANA-SR, StrSR, TADSR, SMFSR, OMGSR) were seen only as search snippets; their fidelity numbers were not checked.
- I did not find an independent (third-party) benchmark with PSNR/LPIPS for SUPIR on RealSR/DRealSR; the SUPIR numbers above are from its own paper on its own synthetic test set.

## 3. The perception-distortion trade-off and later work quantifying hallucination

### Takeaway
Blau and Michaeli (CVPR 2018) proved that lower distortion and better perceptual quality are mathematically at odds for any distortion measure; a 2024 information-theoretic follow-up shows that perfect perceptual quality costs at least twice the inherent uncertainty of the problem. From 2025, dedicated hallucination metrics (Hallucination Score, VHA, HalluGen/SHAFE) show that standard metrics barely track hallucination, and in both SR-specific studies plain bicubic interpolation scores as the least hallucinating method, ahead of every generative SR model tested.

### Cited Findings
- **[OLDER] Blau and Michaeli, "The Perception-Distortion Tradeoff"** (CVPR 2018, pp. 6228-6237, long oral): "we prove mathematically that distortion and perceptual quality are at odds with each other"; as mean distortion decreases, the probability of discriminating outputs from real images must increase; "this result holds true for any distortion measure, and is not only a problem of the PSNR or SSIM criteria"; GANs "provide a principled way to approach the perception-distortion bound". — [arXiv 1711.06077](https://arxiv.org/abs/1711.06077)
- **[MID] Cohen et al., "Looks Too Good To Be True"** (arXiv 2024-05; Verily AI): defines hallucinations as "realistic-looking details that do not exist in the ground truth images"; proves "the global minimal uncertainty in generative models grows in tandem with perception" and that "attaining perfect perceptual quality entails at least twice this [inherent] uncertainty"; shows the uncertainty-perception trade-off induces the perception-distortion trade-off. — [arXiv 2405.16475](https://arxiv.org/abs/2405.16475)
- Same paper, experiments: BSD100 x4 bicubic SR with EDSR, ESRGAN, SRResNet/SRGAN variants, EnhanceNet, SinGAN, DIP and latent-diffusion samplers; an unreachable region exists where models have both low uncertainty and high perceptual quality, and small perception gains near the frontier come with large uncertainty increases. Recommendation: in safety-critical settings accept lower perceptual quality in exchange for reliability. — [full text](https://arxiv.org/html/2405.16475v3)
- **[RECENT] Hallucination Score (HS)** (Samsung AI Center Toronto, arXiv 2025-07, v2 revised Jan 2026): hallucinations are "orthogonal to both exact fidelity and no-reference quality". GPT-4o is given the LR, SR and ground-truth images and returns 1-5 (5 = minimal or no hallucination). — [arXiv 2507.14367](https://arxiv.org/abs/2507.14367); [full text](https://arxiv.org/html/2507.14367v2)
- HS results (GPT-HS, higher = fewer hallucinations) on RealSR / DRealSR: Bicubic 4.56 / 4.76; Swin2SR 3.57 / 3.68; StableSR 3.22 / 3.51; PiSA-SR 3.11 / 3.62; Real-ESRGAN 2.96 / 3.27; SeeSR 2.92 / 3.11; PASD 2.89 / 2.72. The authors note Bicubic and Swin2SR score highest because they produce blur rather than hallucinated content, and that SeeSR and PASD have "more prevalent hallucinations". — [HS full text, Table 3](https://arxiv.org/html/2507.14367v2)
- HS versus other metrics (Pearson with GPT-HS, 12K images): PSNR 0.27, SSIM 0.23, LPIPS 0.16, DISTS 0.03, MUSIQ -0.23, sharpness -0.14. Correlation of GPT-HS with human ratings 0.55 (276 images; inter-rater Spearman 0.54). Reward fine-tuning against an HS proxy raised SeeSR's HS on RealSR from 2.92 to 3.45 and PASD's from 2.89 to 3.62, with PSNR/SSIM dropping. — [HS full text](https://arxiv.org/html/2507.14367v2)
- **[RECENT] VHA** (Seoul National University, arXiv 2026-10): bidirectional visual question answering with Qwen3-VL-8B; forward score measures ground-truth content no longer supported by the SR image, reverse score measures unsupported additions; higher = more hallucination. VHA-bench: 90 RealSR images x 6 generative SR methods = 540 pairs, 200 raters. — [arXiv 2610.25770](https://arxiv.org/abs/2610.25770); [full text](https://arxiv.org/html/2610.25770v1)
- VHA on RealSR (lower is better): Bicubic 0.9861; OSEDiff 1.2806; DiffBIR 1.3234; SeeSR 1.3439; PURE 1.3613; StableSR 1.4394. The text states bicubic upsampling achieves better VHA than the pre-trained generative SR models. — [VHA Table 4](https://arxiv.org/html/2610.25770v1)
- VHA correlation with human hallucination judgements (Spearman / Pearson): VHA 0.618 / 0.645; VHA+ 0.659 / 0.675; HS prompting 0.543 / 0.563; PSNR 0.162 / 0.181; LPIPS 0.083 / 0.089; DISTS 0.066 / 0.069. — [VHA Table 1](https://arxiv.org/html/2610.25770v1)
- **[RECENT] HalluGen** (arXiv 2025-12): synthesises controlled hallucinations (brain MRI); "existing metrics overlook hallucinations"; proposes the SHAFE metric and reference-free hallucination detectors. Medical domain, not natural images. — [arXiv 2512.03345](https://arxiv.org/abs/2512.03345)
- A search also surfaced sFRC, a Fourier-ring-correlation-style hallucination detector for CT/MRI super-resolution (not read in full). — [arXiv 2603.04673](https://arxiv.org/html/2603.04673)

### Inferences
- The theory says the trade-off cannot be engineered away: any model that makes a 40 px face "look" like a sharp 160 px face must, on average, be further from the true face than the MSE-optimal (blurrier) estimate. The 2x-uncertainty bound is the strongest formal statement of this.
- The two SR-specific hallucination studies give a consistent ordering, least to most hallucination: bicubic interpolation < regression transformer (Swin2SR) < generative models, with the heavier text-prior multi-step models (SeeSR, PASD, StableSR) generally worst and the one-step or fidelity-adjustable models (OSEDiff, PiSA-SR) somewhat better. Real-ESRGAN sits within the diffusion range on HS (2.96 vs 2.92-3.22 on RealSR), so on this metric a GAN is not clearly safer than diffusion despite its higher PSNR.
- PSNR and LPIPS correlate only weakly with human hallucination judgements (0.16-0.27 and 0.08-0.16). A model selected on PSNR is therefore not guaranteed to be hallucination-free, though the direction of the correlation favours it.
- These metrics measure hallucination as judged semantically by a vision-language model or by people viewing natural photos. None measures the property that matters here, namely whether mouth-shape (viseme) information is preserved or altered. The only way to get that number is a task-level test (lip-reading accuracy with and without the upscaler on held-out data).

### Gaps
- Neither HS nor VHA evaluates HAT, DAT, MambaIR, SwinIR (classical), BSRGAN, SUPIR, ResShift, SinSR, InvSR or TSD-SR, so there is no measured hallucination ranking for most methods in section 1 or for SUPIR. VHA makes no family-level claim.
- Venue of "Looks Too Good To Be True" was not confirmed (the page includes a NeurIPS checklist but no acceptance statement). HS and VHA appear to be preprints; peer-review status not confirmed.
- HS's agreement with humans is moderate (Pearson 0.55, close to the inter-rater agreement of 0.54), so its absolute values are noisy.
- A late-2026 Preprints.org manuscript reportedly finds negative correlations of PSNR/SSIM with preference on real-world benchmarks; it is unreviewed and was not read, so it is not used here. — https://www.preprints.org/manuscript/202612.0288

## 4. Blind / real-world degradation modelling: which methods are designed for real compressed frames rather than clean bicubic downsampling?

### Takeaway
Classical SR models (EDSR, RCAN, classical SwinIR, HAT, DAT, MambaIR) are trained on clean bicubic downsampling only. BSRGAN and Real-ESRGAN (both 2021) introduced the synthetic blur + resize + noise + JPEG pipelines that almost all later "real-world" models, including the diffusion ones, reuse; these simulate JPEG still-image compression, not video-codec artifacts, and Real-ESRGAN's authors warn that out-of-distribution degradations may be amplified.

### Cited Findings
- **[OLDER] BSRGAN** (Zhang et al., ICCV 2021): "SISR methods would not perform well if the assumed degradation model deviates from those in real images"; proposes randomly shuffled blur (isotropic and anisotropic Gaussian), downsampling (nearest, bilinear, bicubic) and noise (Gaussian, "JPEG compression with different quality factors", and camera-sensor noise via a reverse-forward ISP model); trains a blind ESRGAN on it. — [arXiv 2103.14006](https://arxiv.org/abs/2103.14006)
- **[OLDER] Real-ESRGAN** (Wang et al., arXiv 2021-07): "high-order degradation modeling", i.e. two rounds of blur -> resize -> noise -> JPEG; JPEG quality factor in [30, 95]; Gaussian/Poisson noise; sinc filters to simulate ringing and overshoot; U-Net discriminator with spectral normalisation; trained on DIV2K, Flickr2K and OutdoorSceneTraining with L1 + VGG perceptual + GAN losses (weights 1, 1, 0.1). — [arXiv 2107.10833](https://arxiv.org/abs/2107.10833); [full text](https://arxiv.org/html/2107.10833v2)
- Real-ESRGAN is trained in two stages: **Real-ESRNet**, a PSNR-oriented model trained with L1 loss only (1000K iterations), then Real-ESRGAN fine-tuned from it with perceptual and GAN losses (400K iterations). — [Real-ESRGAN full text](https://arxiv.org/html/2107.10833v2)
- The official repository's command-line tool exposes the L1-only model by name: model options are "realesr-animevideov3 | realesrgan-x4plus | realesrgan-x4plus-anime | realesrnet-x4plus". — [Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN/blob/master/README.md)
- Real-ESRGAN stated limitations: twisted lines from aliasing; "unpleasant artifacts" from GAN training on some samples; out-of-distribution real-world degradations are not removed and may be amplified. The paper reports no PSNR/SSIM, only NIQE and visual comparisons. — [Real-ESRGAN full text](https://arxiv.org/html/2107.10833v2)
- **[OLDER] SwinIR** includes real-world SR and JPEG compression-artifact reduction among its evaluated tasks. — [arXiv 2108.10257](https://arxiv.org/abs/2108.10257)
- The diffusion models inherit these pipelines: OSEDiff synthesises training pairs with the Real-ESRGAN degradation pipeline; SUPIR's training uses synthetic degradations following Real-ESRGAN. — [OSEDiff full text](https://arxiv.org/html/2406.08177v3); [SUPIR full text](https://arxiv.org/html/2401.13627v2)
- StableSR and SeeSR are framed as "blind" / "real-world" SR; DiffBIR as blind image restoration with a separate degradation-removal first stage; S3Diff estimates degradation from the LR image to steer a LoRA. — [StableSR](https://arxiv.org/abs/2305.07015); [SeeSR](https://arxiv.org/abs/2311.16518); [DiffBIR](https://arxiv.org/abs/2308.15070); [S3Diff](https://arxiv.org/abs/2409.17058)
- NTIRE's main x4 track still uses bicubic downsampling (2025 and 2026); a separate NTIRE 2026 "Mobile Real-World Image SR" challenge uses "unknown degradations" at x4, ranked by an IQA score combined with speed-up (108 registrants, 16 valid teams). — [NTIRE 2026 x4](https://arxiv.org/abs/2604.14558); [NTIRE 2026 mobile real-world](https://arxiv.org/abs/2604.17306)
- Blind-SR survey (Liu et al., arXiv 2021-07): taxonomy of blind SR methods into three classes by how degradation is modelled and what data is used, with comparisons on synthetic and real test images. — [arXiv 2107.03055](https://arxiv.org/abs/2107.03055)
- The 2025 survey by Zhang et al. notes "simulating all degradation processes is challenging", so bicubic and Gaussian blur kernels remain common approximations. — [arXiv 2509.22692](https://arxiv.org/html/2509.22692v1)

### Inferences
- For compressed 352x288 footage, bicubic-trained models (classical SwinIR, HAT, DAT, MambaIR, EDSR, RCAN) face a train/test mismatch: they will tend to sharpen block and ringing artifacts as if they were image content. The candidates with matching training degradations and a fidelity (non-GAN) objective are Real-ESRNet (`realesrnet-x4plus`) and, per background knowledge, the PSNR-oriented companions of BSRGAN (BSRNet) and SwinIR's real-world checkpoints.
- No general SISR method found here models video-codec degradation (motion-compensated block artifacts, chroma subsampling, inter-frame quantisation). JPEG simulation is an approximation of intra-frame block artifacts only. Codec-aware training exists in the video-SR literature, which is out of scope for these notes.
- Real-ESRGAN's degradation ranges (blur sigma up to 3, noise sigma up to 30, two rounds) describe much heavier damage than typical broadcast video, which pushes the trained model towards aggressive smoothing-then-resynthesis. On already-small faces this may erase weak true detail before the GAN re-invents texture.

### Gaps
- Not verified in this session (background knowledge): the BSRGAN repository also ships BSRNet (PSNR-oriented), and the SwinIR repository ships real-world SR checkpoints trained with BSRGAN/Real-ESRGAN-style degradations, including PSNR-oriented variants. Check the model zoo before relying on this.
- I found no general-SISR paper that trains on H.264/MPEG-compressed frames or that reports results on CIF-resolution video frames.
- No retrieved source quantifies how much classical bicubic-trained models degrade on JPEG- or codec-compressed input.

## 5. Surveys and benchmark reports: what do they conclude?

### Takeaway
NTIRE now ranks x4 SR on two separate leaderboards (PSNR and a no-reference-heavy perceptual score), and the 2026 report shows teams near the top of one track ranking near the bottom of the other; it concludes that transformers "remain the strongest foundation for high-fidelity super-resolution" while generative priors help perceptual scores at a cost to structural consistency. Surveys agree that pixel-loss models over-smooth and generative models add detail of uncertain correctness, and that evaluation metrics are a weak point.

### Cited Findings
- **[RECENT] NTIRE 2026 Image SR (x4)** (fourth edition, CVPR 2026 workshop; 194 registered, 31 valid teams): bicubic x4 on DIV2K + LSDIR. Track 1 ranks by PSNR; Track 2 by Score = (1-LPIPS) + (1-DISTS) + CLIP-IQA + MANIQA + MUSIQ/100 + max(0, (10-NIQE)/10). — [arXiv 2604.14558](https://arxiv.org/abs/2604.14558); [full text](https://arxiv.org/html/2604.14558v1)
- NTIRE 2026 restoration track top results: SamsungAICamera 33.73 dB, I2WM&JNU 33.45, SR-Strugglers 31.98, IK-Lab 31.18, FengFans 31.18. Perceptual track: SamsungAICamera 4.7853, VEPG 4.7666, HONORAICamera 4.4787, RandomSeed42 4.3917, CIPLAB 4.2940. — [NTIRE 2026 full text](https://arxiv.org/html/2604.14558v1)
- NTIRE 2026 methods: winner is a HAT-based global module cascaded with a NAFNet detail module; second place ensembles a pre-trained hybrid network with MambaIRv2; others fuse HAT/MSHAT or HAT + DAT with 8x self-ensemble. Perceptual track: one-step diffusion (OMGSR) on FLUX.2-klein-base and on Z-Image-Turbo. — [NTIRE 2026 full text](https://arxiv.org/html/2604.14558v1)
- NTIRE 2026 conclusions: transformer models "remain the strongest foundation for high-fidelity super-resolution"; two-stage pipelines separating fidelity restoration from perceptual enhancement work well because they preserve structure from the LR input; there is "a trade-off between metric-oriented optimization and perceptual fidelity"; the VEPG team ranked 25th on PSNR but 2nd on perceptual score. — [NTIRE 2026 full text](https://arxiv.org/html/2604.14558v1)
- **[RECENT] NTIRE 2025 Image SR (x4)** (CVPR 2025 Workshops, pp. 1525-1535; 286 registered, 25 valid teams): first edition described with "dual objectives", same two tracks; DIV2K, Flickr2K, LSDIR. Best PSNR 33.46 dB (SamsungAICamera, HAT + NAFNet fusion); the report says two teams surpassed the previous year's best of 31.94 dB. Best perceptual score 4.3472 (SNUCV: MambaIRv2 upsampler followed by one-step diffusion TSD-SR). Notes Mamba models are "widely adopted" and hybrid Transformer-CNN designs "demonstrated exceptional performance". — [arXiv 2504.14582](https://arxiv.org/abs/2504.14582); [full text](https://arxiv.org/html/2504.14582v2)
- **[RECENT] NTIRE 2026 Efficient SR** (eleventh edition): 95 registered, 15 valid teams, DIV2K and LSDIR. — [arXiv 2604.03198](https://arxiv.org/abs/2604.03198)
- **[OLDER] Wang, Chen, Hoi, "Deep Learning for Image Super-resolution: A Survey"** (IEEE TPAMI, arXiv 2019-02): groups work into supervised SR, unsupervised SR and domain-specific SR; covers benchmark datasets and evaluation metrics; lists open issues. — [arXiv 1902.06068](https://arxiv.org/abs/1902.06068)
- **[OLDER] Liu et al., "Blind Image Super-Resolution: A Survey and Beyond"** (arXiv 2021-07). — [arXiv 2107.03055](https://arxiv.org/abs/2107.03055)
- **[MID] Moser et al., "Diffusion Models, Image Super-Resolution And Everything: A Survey"** (arXiv 2024-01): diffusion models "further closed the gap between image quality and human perceptual preferences" but bring "high computational demands, comparability, lack of explainability, color shifts". — [arXiv 2401.00736](https://arxiv.org/abs/2401.00736)
- **[RECENT] Zhang, Li, Hou, Zhu, Eldar, "Deep Learning Empowered Super-Resolution: A Comprehensive Survey and Future Prospects"** (arXiv 2025-09): pixel-wise losses "can lead to overly smooth results and suboptimal perceptual quality"; generative models "focus on generating perceptually realistic images, while regression models aim for pixel-wise accuracy"; notes "high-frequency noise often introduced by GAN-based methods" and the need to separate "genuine high-frequency details from artifacts". Listed open issues include arbitrary-scale SR, lightweight design, modelling diverse degradations, and large low-level datasets. — [arXiv 2509.22692](https://arxiv.org/html/2509.22692v1)

### Inferences
- The benchmark community has institutionalised the fidelity/perceptual split: one model is no longer expected to win both. For a fidelity-critical use, the restoration-track lineage (HAT, DAT, MambaIRv2, ensembles) is the relevant one, and the perceptual-track winners are the wrong reference class.
- The perceptual score is built mostly from no-reference metrics (CLIP-IQA, MANIQA, MUSIQ, NIQE), which reward plausible detail regardless of correctness; combined with the section 3 finding that these metrics correlate negatively or negligibly with hallucination scores, a high NTIRE perceptual score is, if anything, a warning sign for this use case.
- Challenge-winning restoration entries rely on large ensembles and 8x test-time augmentation, which are impractical for per-frame video processing; single-model numbers (section 1 table) are the realistic reference.

### Gaps
- The NTIRE 2026 report has internal inconsistencies noted on reading: the caption calls the score a combination of "seven" metrics while the formula has six terms, and the text says three solutions exceed 33.00 dB while the table shows two.
- The jump in best DIV2K-test PSNR from 31.94 dB (2024, as quoted in the 2025 report) to 33.46 dB (2025) and 33.73 dB (2026) is far larger than architecture gains in section 1; the retrieved text does not explain it (external training data was allowed). Treat cross-year comparisons with caution.
- The NTIRE 2025 top-five ordering above comes from the teams the report describes in detail; the complete leaderboard was not checked.
- The Zhang et al. 2025 survey was only read up to mid-document (the page was truncated before its diffusion, open-issues and conclusion sections). The search result described it as published in Proceedings of the IEEE (Oct 2025), but the page itself only shows the arXiv preprint; venue unconfirmed.
- The Wang et al. TPAMI survey's specific conclusions on the fidelity/perception issue were not read beyond the abstract. It predates transformers and diffusion.
- No survey or benchmark found addresses SR as pre-processing for downstream recognition; that question was outside the searches run here.

## 6. Licences of released code and weights

### Takeaway
The regression backbones and the BSRGAN/Real-ESRGAN family are permissively licensed (Apache-2.0, BSD-3-Clause, MIT). Several diffusion models are non-commercial: StableSR, ResShift and InvSR use the S-Lab License 1.0, SinSR is CC BY-NC-SA 4.0, and SUPIR has a custom non-commercial licence. Three older official repositories (RCAN, SRGAN-tensorlayer, EDSR Torch7) carry no detectable licence at all.

### Cited Findings
Licence as reported by the GitHub API on 2026-12-19, plus the licence file where the API returned "NOASSERTION".

| Method | Repository | Licence | Notes |
|---|---|---|---|
| Real-ESRGAN / Real-ESRNet | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | last push 2024-08 |
| ESRGAN | [xinntao/ESRGAN](https://github.com/xinntao/ESRGAN) | Apache-2.0 | last push 2022-10 |
| BasicSR (toolbox: ESRGAN, EDSR, RCAN, SwinIR etc. re-implementations) | [XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR) | Apache-2.0 | |
| BSRGAN | [cszn/BSRGAN](https://github.com/cszn/BSRGAN) | Apache-2.0 | |
| KAIR (same author's training toolbox) | [cszn/KAIR](https://github.com/cszn/KAIR) | MIT | |
| SwinIR | [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR) | Apache-2.0 | |
| HAT | [XPixelGroup/HAT](https://github.com/XPixelGroup/HAT) | Apache-2.0 | |
| DAT | [zhengchen1999/DAT](https://github.com/zhengchen1999/DAT) | Apache-2.0 | |
| DRCT | [ming053l/DRCT](https://github.com/ming053l/DRCT) | MIT | |
| MambaIR / MambaIRv2 | [csguoh/MambaIR](https://github.com/csguoh/MambaIR) | Apache-2.0 | last push 2026-06 |
| EDSR (author's PyTorch port) | [sanghyun-son/EDSR-PyTorch](https://github.com/sanghyun-son/EDSR-PyTorch) | MIT | |
| EDSR (original Torch7, NTIRE2017) | [LimBee/NTIRE2017](https://github.com/LimBee/NTIRE2017) | no licence detected | |
| RCAN | [yulunzhang/RCAN](https://github.com/yulunzhang/RCAN) | no licence detected | README has no licence statement |
| SRGAN (TensorLayer implementation) | [tensorlayer/srgan](https://github.com/tensorlayer/srgan) | no licence detected | |
| VDSR (third-party PyTorch) | [twtygqyy/pytorch-vdsr](https://github.com/twtygqyy/pytorch-vdsr) | MIT | unofficial |
| SR3 (third-party PyTorch) | [Janspiry/Image-Super-Resolution-via-Iterative-Refinement](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement) | Apache-2.0 | unofficial; the SR3 paper text retrieved does not mention released model code ([SR3](https://arxiv.org/html/2104.07636v2)) |
| StableSR | [IceClear/StableSR](https://github.com/IceClear/StableSR) | S-Lab License 1.0 | "Redistribution and use for non-commercial purpose" ([LICENSE.txt](https://github.com/IceClear/StableSR/blob/main/LICENSE.txt)) |
| ResShift | [zsyOAOA/ResShift](https://github.com/zsyOAOA/ResShift) | S-Lab License 1.0 | non-commercial ([LICENSE](https://github.com/zsyOAOA/ResShift/blob/journal/LICENSE)) |
| InvSR | [zsyOAOA/InvSR](https://github.com/zsyOAOA/InvSR) | S-Lab License 1.0 | non-commercial ([LICENSE](https://github.com/zsyOAOA/InvSR/blob/master/LICENSE)) |
| SinSR | [wyf0912/SinSR](https://github.com/wyf0912/SinSR) | CC BY-NC-SA 4.0 | "released for academic research use only"; parts licensed by ResShift ([LICENSE](https://github.com/wyf0912/SinSR/blob/main/LICENSE)) |
| SUPIR | [Fanghua-Yu/SUPIR](https://github.com/Fanghua-Yu/SUPIR) | custom "SUPIR Software License Agreement" (SupPixel Pty Ltd) | README: "strictly for non-commercial purposes"; commercial use needs written permission ([LICENSE](https://github.com/Fanghua-Yu/SUPIR/blob/master/LICENSE), [README](https://github.com/Fanghua-Yu/SUPIR/blob/master/README.md)) |
| DiffBIR | [XPixelGroup/DiffBIR](https://github.com/XPixelGroup/DiffBIR) | Apache-2.0 | |
| SeeSR | [cswry/SeeSR](https://github.com/cswry/SeeSR) | Apache-2.0 | |
| OSEDiff | [cswry/OSEDiff](https://github.com/cswry/OSEDiff) | Apache-2.0 | |
| AddSR | [NJU-PCALab/AddSR](https://github.com/NJU-PCALab/AddSR) | Apache-2.0 | |
| TSD-SR | [Microtreei/TSD-SR](https://github.com/Microtreei/TSD-SR) | Apache-2.0 | |
| S3Diff | [ArcticHare105/S3Diff](https://github.com/ArcticHare105/S3Diff) | Apache-2.0 | |
| PiSA-SR | [csslc/PiSA-SR](https://github.com/csslc/PiSA-SR) | README says "Apache 2.0 license"; GitHub API detects no licence file | conflicting signals ([README](https://github.com/csslc/PiSA-SR/blob/main/README.md)) |

### Inferences
- A repository with no licence file grants no rights by default, so RCAN, the TensorLayer SRGAN and the original EDSR Torch7 code should be treated as not licensed for reuse; the Apache-2.0 BasicSR re-implementations are the usual way round this for the architectures, though that does not by itself settle the licence of weights trained by the original authors.
- The permissive, fidelity-oriented and degradation-aware options that survive all filters in these notes are: Real-ESRNet (BSD-3-Clause), SwinIR (Apache-2.0), HAT / DAT / MambaIRv2 (Apache-2.0), BSRGAN repo (Apache-2.0).
- Diffusion repositories under Apache-2.0 (DiffBIR, SeeSR, OSEDiff, AddSR, TSD-SR, S3Diff) still depend on a base text-to-image checkpoint (OSEDiff states SD 2.1-base) with its own licence terms, and SUPIR additionally on SDXL and LLaVA; the repository licence does not cover those.

### Gaps
- Licences of the base model weights (Stable Diffusion 2.1-base, SDXL, SD3, FLUX.2-klein, Z-Image-Turbo, LLaVA) were not checked in this session.
- Licences of the training datasets (DIV2K, Flickr2K, LSDIR, FFHQ, OST) were not checked; some are research-only, which can matter for commercial use of weights even under a permissive code licence.
- Whether released weight files carry a separate licence from the code (e.g. on Hugging Face model cards) was not checked for any method.
- No official SRCNN or VDSR code repository was checked; the VDSR entry above is a third-party port.
- The HiT-SR repository path I tried returned "Not Found", so it is not listed.
