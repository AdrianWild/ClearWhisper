# Upscaling and face-restoration papers, 30 December 2026

Sixteen papers are rated here. Scores below are the papers' own numbers. None of these models has been run on the ClearWhisper clips. None of the sixteen measures lip-reading word error, mouth-shape accuracy, or transcript accuracy.

A rating is the value of the paper to this tool: writing a transcript from a face, or deciding whether a face should be enlarged before the lip reader.

- **High** would mean a lip-reading or transcript score with and without the upscaler. No paper in this batch has that score.
- **Medium** means the paper measures face detection, face recognition, identity, or landmarks after enlargement or restoration. Those scores can change a later face step. They do not show that lip reading improves.
- **Low** means the paper reports picture quality only, or rebuilds a face from a stored face model and does not test a later face task.

The earlier write-up still stands: crop the face, and do not put a learned upscaler in front of the lip reader unless a word-error test beats plain resizing. Write-up: `docs/reports/Upscaling faces before lip reading.md`.

## What this batch shows

Eight papers report picture quality only. Their scores are PSNR, SSIM, LPIPS, FID, or a similar picture measure. Several of those methods are generative. They can draw facial detail that was not in the small picture. None of them checks whether the restored mouth has the right shape.

Eight papers put enlargement, deblurring, or restoration in front of face detection or face recognition. Some report a gain. Singh, Rathore, and Kumar report face recognition rising after super-resolution on their low-resolution tests. Zhang and others report driver-face accuracy rising when the original face and the super-resolved face are used together, and they also say restoration can cause identity mistakes. Koo and others report face-recognition error falling after GAN deblurring. Those are recognition results, not lip-reading results.

Abotaleb, Fakhr, and Zaki condition face super-resolution on speech. On their evaluation set, recognition recall at rank 1 is 16.90% when speech is used, against 6.80% for super-resolution without speech. The generated face is not independent evidence of what was said. ClearWhisper calls the lip reader when the sound is missing or poor, so a mouth drawn from the audio cannot be used as a second reading.

## Papers

| Paper | What it does | Published result | Value |
|---|---|---|---|
| Chen, Sasatani, and Han, face hallucination, Scientific World Journal 2014 | Rebuilds a larger face from training faces, with residual high-frequency compensation | MaVIC mean PSNR 44.17 for the best proposed variant, against 31.16 for bicubic. Unaligned set 32.96, against 30.86 for bicubic. | Low. Picture quality only. The face is assembled from other faces. |
| Hu and Chen, multi-phase attention face super-resolution, PLOS ONE 2023 | Attention network for face super-resolution, aimed at eyes, mouth, and texture | 4x PSNR 24.573 and SSIM 0.8386 on their FFHQ split. Best compared baseline, EDSR, PSNR 24.549. | Low. Picture quality only. Mouths are a reconstruction target, not a lip-reading score. |
| Zha and others, dual-branch face super-resolution, Scientific Reports 2024 | Face super-resolution trained with mixed noise and blur | Scale x2 on SCUT_FBP: PSNR 32.13, SSIM 0.9264, LPIPS 0.0618. | Low. Picture quality only. Face recognition is named and not measured. |
| Liu, Sun, Chen, and Liu, GAN face super-resolution, Journal of Imaging 2025 | GAN face super-resolution with attention and edge guidance | CelebA-HQ: PSNR 23.35, SSIM 0.7424, against bicubic PSNR 18.51. The printed LPIPS values are outside the usual 0 to 1 range and are not used here. | Low. Picture quality only. The generator draws facial detail. |
| Fathy, Faheem, and Elbasiony, real-world face super-resolution, Scientific Reports 2026 | GAN face super-resolution with a face-alignment network | Face detection accuracy 97.80% on LS3D-W and 95.96% on FFHQ. FaceNet verification on FFHQ 91.72%, against 97.56% for the real high-resolution faces. On LS3D-W the paper prints PSNR 9.5325 and SSIM 0.0900 for its own method. The abstract claims the highest detection accuracy; the FFHQ table shows a compared method at 96.84%. | Medium. Detection and verification after enlargement. No lip reading. |
| Abotaleb, Fakhr, and Zaki, speech-conditioned face super-resolution, Scientific Reports 2024 | Diffusion model that generates or enlarges a face from speech, a tiny face, or both | Super-resolution with speech: recognition recall at rank 1 16.90%. Super-resolution without speech: 6.80%. | Medium. The face task is measured. Speech is used to draw the face, so the result is not a lip-reading input. |
| Teng, Yu, and Wu, blind face restoration, Frontiers in Neurorobotics 2022 | Restores a degraded face with a generative prior and a face-parsing prior | CelebA test: FID 29.26, LPIPS 0.3097, PSNR 23.82, SSIM 0.6684. | Low. Generative restorer. Picture quality only. |
| Min, Lee, and Heo, PDGrad, Sensors 2024 | Guides a face diffusion model with a coarse restoration and a same-person reference | 662-image subset: LPIPS 0.4437, identity angle 53.10, landmark distance 6.01, PSNR 18.33. | Medium. Identity and landmark scores after restoration. No lip reading. The method generates the face. |
| Son and Jeong, heavy-rain face restoration, Sensors 2022 | Removes synthetic rain, then super-resolves the face, with local discriminators for eyes, nose, and lips | Synthetic test: PSNR 23.2075, SSIM 0.7120. No real rainy faces. | Low. Picture quality only. Lip shape is not scored. |
| Ding and others, low-light face video enhancement, Scientific Reports 2026 | Diffusion enhancement of dark face video, with a temporal branch | DID: PSNR 22.92, SSIM 0.72, LPIPS 0.17. Temporal scores AB(Var) 25.40 and MABD 0.08. | Low. Picture quality and flicker only. The diffusion prior synthesizes texture. |
| Xu and others, YOLOv5 face detection with super-resolution, 2021 | Detects faces, enlarges uncertain small faces with SRGAN, and detects again | WIDER FACE mAP 96.3 / 94.9 / 88.2 on easy, medium, and hard. The paper does not report the same detector with super-resolution turned off. | Medium. Detection can change which face a later lip reader sees. No lip-reading score. |
| Koo and others, GAN blur restoration for recognition, Sensors 2020 | Deblurs face and body images, then recognizes the person | DFB-DB2 face equal-error rate 43.52% without DeblurGAN and 10.19% with it. Fusion equal-error rate 7.694%. | Medium. Recognition error changes after deblurring. No lip reading. |
| Singh, Rathore, and Kumar, super-resolution for face recognition, Multimedia Tools and Applications 2022 | Super-resolves low-resolution faces before recognition | Caltech BRISK at K=5: original 93.0, quarter-size 78.0, super-resolved from quarter-size 81.5. ChokePoint: super-resolved quarter-size 97.11, quarter-size 96.15, original 100. | Medium. Recognition with and without super-resolution. The gain does not reach the original-resolution score. |
| Zhang and others, driver face recognition with super-resolution, Scientific Reports 2025 | Super-resolves a low-resolution driver face and fuses it with the original | AR 40x50, MobileNet: original 0.807, super-resolved 0.856, both 0.866. LFW MobileNet: original 0.6492, super-resolved 0.8491, both 0.8651. | Medium. Recognition with and without super-resolution. The paper says restoration can cause identity mistakes. |
| Zhai and others, historical blurry video face recognition, Journal of Imaging 2024 | Detects and recognizes faces in historical film, with an optional restoration step | Johnson recognition recall 0.863 with tracking, and 0.879 after restoration. Classifier training accuracy 0.9312 without restoration and 0.9528 with it. | Medium. Restoration changes recognition recall. Mouth landmarks are used only to train detection. |
| Zhang, Kim, Li, and Lu, deblurring face recognition, Journal of Imaging 2025 | Self-supervised deblurring before face recognition | WiderFace accuracy: GAN 62.25, improved GAN with deblur 75.83, full model 79.77. | Medium. Recognition accuracy changes with the deblurring pieces. Some blur and accuracy sentences in the paper conflict. |

## What this changes

Nothing in this batch is a reason to enlarge a face before lip reading. No paper measures word error with the upscaler on and off. The picture-quality papers, including the generative restorers, do not show that the mouth stayed faithful. The recognition papers show that enlargement can change a face-recognition score. That is a different task from reading a mouth.

The speech-conditioned paper is the one to keep in view. It uses speech to generate the face. ClearWhisper needs the mouth as evidence when the sound has failed, so that generated face cannot stand in for the recording.
