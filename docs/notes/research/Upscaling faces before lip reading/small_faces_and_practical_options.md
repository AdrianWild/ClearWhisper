# Small faces and practical upscaling options (detection, landmarking, and super-resolution on Apple Silicon)

Notes compiled 2026-12-19. Conventions used below:

- "Measured" = a number from a paper's experiments or a published benchmark table. "Claim" = README or vendor statement with no method given.
- "(snippet only)" = the fact came from a search-result excerpt; the page itself was not opened and should be re-checked before it is quoted in a report.
- Several sources named in the brief could not be opened or were not reached in the research budget. They are listed under Gaps for each question rather than filled from memory.

## 1. Tiny-face detection: what the papers say, and whether enlarging the input helps

### Takeaway
Enlarging the image by plain interpolation is an accepted, measured technique for finding small faces: Hu and Ramanan built it into their detector (faces under 20 px are searched for only on a 2x interpolated image) and report gains of about 6 points from it. Whether learned super-resolution beats interpolation for detection is not established by anything I could open; the one paper that claims so (Bai et al. 2018) trains the SR network jointly with the detector, which is not the same as putting an off-the-shelf upscaler in front of a detector.

### Cited Findings

Hu and Ramanan, "Finding Tiny Faces" (CVPR 2017):
- The paper studies three things for small-face detection: scale invariance, image resolution and contextual reasoning. It states "context is crucial" and uses templates with very large receptive fields. — [arXiv abstract](https://arxiv.org/abs/1612.04402)
- Measured: "building templates at 2x resolution improves overall accuracy by 6.3%" for small faces (Fig. 7). — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- Measured: running a medium-size template (50x40 px) on a 2x upsampled image raised accuracy on small faces (25x20 px) from 69% to 75% (Sec. 3.2). — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- The paper says interpolating the lowest layer of the image pyramid is "particularly crucial for finding small objects". — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- Detector design: small objects are defined as under 40 px tall. "A-type" templates cover faces 40-140 px tall and run on the whole coarse pyramid including a 2x upsampled level; "B-type" templates for faces under 20 px run only on the 2x interpolated image. Training images are randomly rescaled 0.5x, 1x or 2x. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- Context, measured: adding context improves accuracy for small faces by 18.9% and for large faces by 1.5% (Sec. 3.1). In a human study, "Adding a fixed contextual window of 300 pixels dramatically reduces error on small faces by 20%". Receptive fields of about 300x300 px work well for tiny faces; more than that hurt through overfitting. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- High-resolution ("foveal") features also matter: for the small template, using only res4 features was 7% worse and only res5 features 33% worse (Fig. 5). — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)
- WIDER FACE results, measured: AP 82% on the hard test set against 29-64% for prior art. Validation hard set: 0.823 (HR-ResNet101), 0.802 (HR-ResNet50), 0.749 (HR-VGG16); prior methods 0.273 (ACF) to 0.624 (CMS-RCNN). The hard subset includes all faces taller than 10 px. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1612.04402)

Bai et al., "Finding Tiny Faces in the Wild with Generative Adversarial Network" (CVPR 2018):
- The method generates a clear high-resolution face from a blurry small one with a GAN; the generator contains a super-resolution network that upsamples small faces, plus a refinement network, and the discriminator classifies face/non-face as well as real/fake. The authors report results that beat other methods on WIDER FACE, "especially on the most challenging Hard subset". — [CVF open access page](https://openaccess.thecvf.com/content_cvpr_2018/html/Bai_Finding_Tiny_Faces_CVPR_2018_paper.html) (snippet only; the PDF returned HTTP 403)
- The up-sampling sub-network outputs a 4x super-resolved image and the paper's motivating example is faces of about 10x10 px. The paper's claim against interpolation is qualitative: compared with bilinear resizing, the SR network "can reduce the artefact and improve the quality of up-sampled images" at large upscaling factors. — [Neurohive summary of the paper](https://neurohive.io/en/state-of-the-art/finding-tiny-faces-in-the-wild-with-generative-adversarial-network/) (secondary source)
- A journal extension by the same group (2019) adds contextual information and again reports gains mainly on the Hard subset. — [British Library catalogue entry](https://eld.bl.uk/catalog/100086572415_0x000001) (snippet only)

SCRFD (InsightFace), measured numbers from the official repository:
- WIDER FACE validation AP (easy / medium / hard), all at "VGA resolution": SCRFD_500M 90.57 / 88.12 / 68.51 (0.57 M params); SCRFD_2.5G 93.78 / 92.16 / 77.87 (0.67 M); SCRFD_10G 95.16 / 93.87 / 83.05 (3.86 M); SCRFD_34G 96.06 / 94.92 / 85.29 (9.80 M). Variants with a `_KPS` suffix also output 5 facial keypoints (for example SCRFD_10G_KPS 95.40 / 94.01 / 82.80). Inference times in that table (3.6-11.7 ms) are the repository's own GPU figures, not Apple Silicon. — [InsightFace SCRFD README](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)

YuNet (OpenCV Zoo):
- README claim: detects faces "between around 10x10 to 300x300" pixels. — [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- Measured (repository evaluation table), WIDER FACE validation: 0.8844 / 0.8656 / 0.7503 (easy / medium / hard); the int8 quantised model scores 0.8810 / 0.8629 / 0.7503. The same page's introduction gives different, lower figures (0.834 / 0.824 / 0.708); the page does not explain the difference. — [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

Other small-face detectors:
- A WACV 2020 paper ("Robust Face Detection via Learning Small Faces on Hard Images") reports 95.7 / 94.9 / 89.7 AP on WIDER FACE validation easy / medium / hard, which shows how far the hard set moved after 2017. — [Zhang et al., WACV 2020](https://openaccess.thecvf.com/content_WACV_2020/papers/Zhang_Robust_Face_Detection_via_Learning_Small_Faces_on_Hard_Images_WACV_2020_paper.pdf) (snippet only)

Super-resolution versus interpolation for downstream face tasks (recognition, not detection):
- A 2018 comparison of low-resolution face recognition found that sparse-representation SR and bicubic interpolation "consistently outperform" deep-learning SR methods on its datasets, and attributes the deep models' failures to artifacts on heavily degraded images. — [Li et al., arXiv 1805.11529](https://arxiv.org/pdf/1805.11529) (snippet only)
- Face SR networks are mostly trained on bicubically downsampled images and "most often fail to produce good results when applied to real LR images". — [Super-Resolution of Real-World Faces, arXiv 2011.02427](https://arxiv.org/html/2011.02427) (snippet only)
- A CMU thesis presentation reports that SR fine-tuned together with the recognition network beats bicubic upsampling, and that plain SR networks "may lose identity". This is a student slide deck, not peer-reviewed. — [Mynepalli, "Recognizing Tiny Faces", CMU RI 2019](https://ri.cmu.edu/app/uploads/2019/08/reco_tiny_faces.pdf) (snippet only)

### Inferences
- Interpolating the image (or a crop of it) before detection is mainstream practice, not a hack: the best-known tiny-face paper does exactly this and quantifies it. The gain there comes from matching the face size the detector was trained on, not from adding detail.
- Hu and Ramanan's context result has a direct design consequence for the "user marks a region" idea: the marked region should include generous surroundings (head, hair, shoulders), not a tight box on the face. A tight crop removes exactly the cue the paper found most valuable for small faces.
- Where learned SR is shown to help detection or recognition, it is trained jointly with, or fine-tuned for, the downstream task (Bai et al.; the CMU slides). Evidence that a generic pretrained upscaler placed in front of an unmodified detector beats bicubic was not found; the recognition literature that does compare them is mixed and sometimes favours bicubic.
- Detectors trained on WIDER FACE (SCRFD, YuNet) are designed for faces down to roughly 10 px and may find a 40 px face at native resolution without any upscaling. That is a cheaper experiment than adding an upscaler.

### Gaps
- Bai et al. 2018: the exact ablation numbers (baseline detector AP versus AP with the GAN, and any bilinear/bicubic comparison row) could not be retrieved; the CVF PDF returned HTTP 403. The paper's ablation table should be read directly before the report quotes figures.
- S3FD, PyramidBox, DSFD and RetinaFace: their papers and WIDER FACE hard-set numbers were not opened in this research pass. No sourced figures are given here.
- YOLO-face variants (YOLOv5-face, YOLOv8-face and later): not researched; no sourced figures. A 2025 arXiv paper on the effect of image resolution on MTCNN and YOLO v11/v12 face detection ([arXiv 2507.23341](https://arxiv.org/pdf/2507.23341)) surfaced in search but was not read.
- No study was found that runs a standard detector on WIDER FACE small faces with bicubic-upscaled versus SR-upscaled inputs. This direct comparison appears to be missing from the literature I could reach; it would have to be run locally.
- SCRFD's table says "VGA resolution" without defining how images are resized; the README's licence text for the weights was not shown on that page (see section 2 for the repository-level licence statement).

## 2. MediaPipe specifics, the crop-and-enlarge workaround, and alternative detectors

### Takeaway
MediaPipe's Face Landmarker uses the BlazeFace short-range detector, which takes a 128x128 input and is documented as a selfie/webcam model for faces within about 2 m; Google publishes no minimum face size in pixels. With a 352x288 frame squeezed into 128x128, a 40 px face is roughly 15 px at the detector, which explains the failures; cropping a region so the face fills more of the input addresses that directly, but no official MediaPipe documentation was found that recommends it.

### Cited Findings

Face Landmarker bundle (official documentation):
- `face_landmarker.task` packages three models: face detection (BlazeFace short-range, input 128x128, float16), face landmark model (FaceLandmarker-V2 in the docs' table, input 256x256, float16, 478 3D landmarks), and a blendshape model (52 scores). — [Google AI Edge Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- Options and defaults: `num_faces` 1; `min_face_detection_confidence` 0.5; `min_face_presence_confidence` 0.5; `min_tracking_confidence` 0.5. "Temporal smoothing is applied when numFaces is set to 1." — [Google AI Edge Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- The guide states no limit on face size, subject distance or image resolution. — [Google AI Edge Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)

Face Detector models (official documentation):
- BlazeFace short-range: "a lightweight model for detecting single or multiple faces within selfie-like images from a smartphone camera or webcam", input 128x128. The Face Detector guide also describes a full-range model "optimized for full-range images, like those taken with a back-facing phone camera" and a sparse full-range variant about 60% smaller. — [Google AI Edge Face Detector guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/index) (snippet only)
- Legacy model listing: the short-range model is best for faces within 2 metres of the camera; full-range models for faces up to about 5 metres. The dense and sparse full-range models have the same F-score; the sparse one is about 30% faster on CPU via XNNPACK. — [MediaPipe Models and Model Cards (mirror of legacy docs)](https://chuoling.github.io/mediapipe/solutions/models.html) (snippet only; the path on the official repository now returns 404)
- A Hugging Face port of the short-range model notes results "may be poor for longer-range images of faces". — [unity/sentis-blaze-face](https://huggingface.co/unity/sentis-blaze-face) (snippet only)

Reports from issue trackers:
- A feature request asks for a full-range detector option for Face Mesh on Android, because the mesh pipeline uses the short-range detector. — [google-ai-edge/mediapipe issue 3163](https://github.com/google-ai-edge/mediapipe/issues/3163) (snippet only)
- A third-party project reports that Face Mesh misses small or far-away faces that the standalone face detector can find. — [sensity-ai/dot issue 22](https://github.com/sensity-ai/dot/issues/22) (snippet only)
- In one report, lowering detection and presence confidence to 0.02 still found only one of four faces. — [google-ai-edge/mediapipe issue 4698](https://github.com/google-ai-edge/mediapipe/issues/4698) (snippet only)
- A report sometimes cited as "upscaling 4x did not help" is not evidence about small faces: the input was CGI imagery and the maintainer's explanation was that MediaPipe "is only trained on camera images". Face sizes were not stated. — [comfyui_controlnet_aux issue 204](https://github.com/Fannovel16/comfyui_controlnet_aux/issues/204)
- The legacy `mp.solutions.face_mesh` API is deprecated in favour of the Face Landmarker task; the MediaPipe team closed a Face Mesh bug on that basis. — [google-ai-edge/mediapipe issue 4271](https://github.com/google-ai-edge/mediapipe/issues/4271) (snippet only)

Alternative detectors and licences:
- InsightFace (SCRFD, RetinaFace, buffalo_l model pack): "The code of InsightFace is released under the MIT License. There is no limitation for both academic and commercial usage." But the training data and the models trained on it are "available for non-commercial research purposes only", and this applies both to manually downloaded models and to those auto-downloaded by the Python library. A 2025-11-24 update says commercial licensing for the open-sourced recognition models, such as buffalo_l, goes through the InsightFace repository. The README changelog lists InsightFace 2.2 dated 2026-12-15. — [InsightFace repository README](https://github.com/deepinsight/insightface)
- YuNet: MIT licence covering all files in the model directory. Current default file is `face_detection_yunet_2026may.onnx` (dynamic input shape, targets the OpenCV 5.x ONNX Runtime engine, re-exported from the 2023mar model); `face_detection_yunet_2023mar.onnx` has a fixed input shape; int8 variants exist. Detects 5 landmarks, not a dense mesh. — [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- CodeFormer's inference code offers dlib and "facelib" face detectors, with dlib added in February 2023 because it "produces more accurate face identity". — [CodeFormer README](https://github.com/sczhou/CodeFormer)

### Inferences
- Arithmetic on the documented input sizes: a 352x288 frame resized to the detector's 128x128 input is scaled by about 0.36 (if letterboxed to preserve aspect), so a 40 px face arrives at about 15 px wide. A face designed-for range of "selfie-like" framing is many times larger than that. If instead a region of about 100-120 px square around the face is cropped and passed to MediaPipe, the same face occupies about 40-50 px of the 128 px detector input, a 3x improvement, before any upscaling is applied.
- Because MediaPipe resizes whatever it is given to 128x128 for detection, upscaling the crop (by any method) beyond about 128 px cannot help the detection stage: the extra pixels are thrown away. The crop does the work, not the upscaler. This is an inference from the documented input shape; it was not confirmed by a MediaPipe source.
- The landmark model takes a 256x256 face region. For a 40 px face MediaPipe must already enlarge the region by roughly 5x internally. So an upscaler can only matter for (a) the quality of that 256x256 landmark input and (b) the 96x96 mouth patch given to the lip-reading model, where the mouth of a 40 px face is on the order of 15-20 px wide.
- Cropping changes `num_faces` handling too: with one face per marked region, `num_faces=1` applies, and the documentation says temporal smoothing is enabled in that case, which should help stability of the mouth crop.
- A two-stage design avoids relying on BlazeFace for the small face at all: use a WIDER FACE-trained detector (YuNet, MIT; or SCRFD, non-commercial weights) or the user's marked box to locate the face, then give MediaPipe only the enlarged face region for the 478 landmarks.
- Licence consequence: for anything beyond personal/research use, YuNet (MIT) is the safe small-face detector; InsightFace pretrained weights are not, regardless of the MIT code licence.

### Gaps
- No official BlazeFace or Face Landmarker model card was opened, so the minimum detectable face size as a fraction of the image, if Google states one, is not captured here. The model-card PDFs linked from the Face Detector guide are the place to check.
- The brief mentions a 192x192 input. The current official guides list 128x128 for the detector and 256x256 for the landmark model; I found no current official source giving 192x192. (The legacy full-range detector and legacy face mesh model may have used 192x192, but I could not confirm that from a page I opened.)
- Whether the Python `FaceLandmarker` task lets the caller swap in the full-range detector was not established. The feature request above suggests it was not available in the legacy solution; current status unknown.
- No official Google statement was found recommending "crop and enlarge the region" for small faces. It is consistent with how the pipeline works and is used in the community, but I cannot cite documentation for it.
- dlib (licence, minimum face size of its HOG and CNN detectors) and face-alignment/FAN (licence, behaviour on small faces) were not researched; no sourced statements are given.
- The sensity-ai and MediaPipe issue threads were seen only as search excerpts; the detail in them should be verified before quoting.

## 3. Landmark accuracy at low resolution, and whether upscaling first helps

### Takeaway
Landmark detectors trained on high-resolution faces degrade on small faces (one study puts the onset at about 50x50 px), and the evidence on fixing this with super-resolution is mixed: one paper built a purpose-trained SR network that improved landmarks, while another found that off-the-shelf SRGAN/ESRGAN before alignment did worse than simple rescaling. Nothing found measures MediaPipe's 478-point model against face size.

### Cited Findings
- "Landmark detection algorithms trained on high resolution images perform poorly on datasets containing low resolution images." The authors claim that "predicting landmarks directly on low resolution images is more effective than the current practice" of rescaling or super-resolving first, for faces under 32x32 px. — [Kumar et al., "Landmark Detection in Low Resolution Faces with Semi-Supervised Learning", arXiv 1907.13255](https://arxiv.org/html/1907.13255v1)
- Measured, landmark error on real low-resolution faces (normalised RMSE, lower is better): HRNet 0.4055, SAN 0.3901, the paper's low-resolution-trained method 0.257. MTCNN found only 479 of 700 faces and scored 0.9736 on those. — [arXiv 1907.13255, Table 1](https://arxiv.org/html/1907.13255v1)
- Measured, downstream face recognition on TinyFace (top-1 / mAP): baseline of rescaling to 128x128 (bilinear, per the paper's Figure 1) then a high-resolution landmark detector then ArcFace: 34.71 / 0.32. SRGAN then an HR aligner: 11.75 / 0.10. ESRGAN then the HR landmark detector: 26.21 / 0.24. Direct low-resolution alignment trained end to end: 51.10 / 0.47. — [arXiv 1907.13255, Tables 2-3](https://arxiv.org/html/1907.13255v1)
- The authors' explanation is a hypothesis, not a demonstrated cause: "possibly, the super-resolved images do not lie in the same space of images using which HR-LD was trained", and SR networks are trained on synthetic downsampled images that do not match real low-resolution footage. Caveats: the two SR rows use different aligners, and no landmark-error figures are reported for the SR pipelines, only recognition accuracy. — [arXiv 1907.13255](https://arxiv.org/html/1907.13255v1)
- Knoche, Merget and Rigoll (2017) measured landmark accuracy against face size, found measurable degradation below about 50x50 px, and report that a super-resolution network trained for the purpose improved landmark detection. — [Springer, "Improving Facial Landmark Detection via a Super-Resolution Inception Network"](https://link.springer.com/chapter/10.1007/978-3-319-66709-6_20) (snippet only)
- Super-FAN (Bulat and Tzimiropoulos, CVPR 2018) integrates landmark heatmap regression into a GAN-based face super-resolution network rather than running the two in sequence, noting that landmark detection on very low-resolution faces is hard and that earlier landmark-guided SR produced artifacts when the landmarks were poor. — [arXiv 1712.02765](https://arxiv.org/abs/1712.02765v2) (snippet only)

### Inferences
- The project's 40 px faces sit below the roughly 50 px point where one study saw landmark error start to rise, and above the under-32 px regime where the 2019 paper found upscaling pipelines broke down. Results from either paper transfer only loosely.
- The pattern across these papers matches section 1: SR helps landmarking when trained for it, and can hurt when a generic GAN upscaler is put in front of a detector trained on real high-resolution faces. That argues for testing plain bicubic/Lanczos enlargement as the baseline, and treating any learned upscaler as something that has to beat it on the project's own footage.
- For lip reading the landmarks only have to place a mouth box, so a few pixels of landmark error may be tolerable; the bigger question (outside this note's scope) is whether the upscaled mouth pixels help the lip-reading model.

### Gaps
- No measurement of MediaPipe Face Landmarker accuracy as a function of face size was found.
- No study was found that reports landmark error (as opposed to recognition accuracy) for bicubic versus learned SR preprocessing with the same landmark detector.
- The Knoche et al. and Super-FAN findings come from search excerpts and abstracts; exact figures were not retrieved.

## 4. Running super-resolution on Apple Silicon: implementations, speed, size

### Takeaway
Real-ESRGAN has several working Apple Silicon paths (Core ML and MLX ports with published timings, an official ncnn-Vulkan macOS executable, plus plain PyTorch), and its compact `realesr-general-x4v3` model is small (about 1.2 M parameters, about 5 MB) and fast: about 0.03 s for a 512x512 input on an M3 Ultra via Core ML. No Apple Silicon benchmark was found for SwinIR, BasicVSR++, RealBasicVSR, GFPGAN or CodeFormer, and none for PyTorch MPS on any of these models.

### Cited Findings

Real-ESRGAN, official project:
- Models listed: RealESRGAN_x4plus (default), RealESRNet_x4plus, RealESRGAN_x2plus, RealESRGAN_x4plus_anime_6B, realesr-animevideov3, and realesr-general-x4v3, described as "a tiny small model for general scenes" with a `-dn` denoise-strength option. — [xinntao/Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN)
- A portable ncnn-Vulkan executable is provided for Windows, Linux and macOS: "No CUDA or PyTorch environment is needed." The downloads shown are v0.2.5.0 (builds dated 2022-04-24). The README warns the ncnn build may show block inconsistency from tiling and gives slightly different results from the PyTorch implementation, and lacks some Python options such as `outscale`. — [xinntao/Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN)
- Face enhancement in Real-ESRGAN is done by calling GFPGAN (`--face_enhance`, off by default). — [xinntao/Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN)

Core ML port with a benchmark (third party, measured by the repository author on one machine):
- Hardware: Apple M3 Ultra, fp16. Seconds per 512x512 input image, Core ML versus MLX: x4plus 0.47 vs 0.75; x2plus 0.12 vs 0.20; anime_6B 0.15 vs 0.23; animevideo (SRVGG compact, 16 conv) 0.02 vs 0.02; general (SRVGG compact, 32 conv, i.e. realesr-general-x4v3) 0.03 vs 0.04. — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)
- Video: 22 frames of 848x456 with x4plus took 27.8 s sequentially (0.79 fps) and 18.8 s with pipelined I/O (1.17 fps). — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)
- Model file sizes stated: x4plus and x2plus 64 MB (RRDBNet-23); anime_6B 17 MB; animevideo 3 MB; general 6 MB. — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)
- Compute unit: "All inference runs on GPU regardless of the compute unit setting"; the author says these architectures do not run on the Neural Engine. Models use a fixed 522x522 input (512 tile plus padding) and other sizes are handled by tiling. Installation is by `uv sync`; no torch is needed at run time. Code is MIT; weights BSD-3 from the upstream project. Benchmarks are from the M3 Ultra only. — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)
- Power for x4plus on that machine: 110 W (Core ML) versus 131 W (MLX). — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)

Other Apple-specific ports:
- MLX port of realesr-general-x4v3: 1.21 M parameters, 4.87 MB fp16 file, BSD-3-Clause, used through `pip install realesrgan-mlx`. The card reports numerical parity with PyTorch (full-forward error 4.1e-6 versus PyTorch CPU fp32; 2.0e-3 for fp16 versus fp32) but no speed figures. — [mlx-community/Real-ESRGAN-general-x4v3](https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3)
- A separate conversion targeting the Neural Engine with a static 128x128 input and 512x512 output: realesr-general-x4v3 4.6 MB, the denoising `wdn` variant 4.6 MB, animevideov3 2.3 MB. Tested on an Apple M5 Max, macOS 27. The card says wall-clock time ties a well-tuned GPU path at this tile size while using about 4.5-4.9x less energy per frame (about 17 W versus 83 W over idle); first load takes about 8 s for compilation, cached afterwards. No milliseconds-per-tile figure is given. fp16 output matches fp32 PyTorch at 68.56 dB minimum PSNR for the general model. BSD-3-Clause. — [coreai-community/Real-ESRGAN-CoreAI](https://huggingface.co/coreai-community/Real-ESRGAN-CoreAI)
- A ComfyUI node page reports warm Core ML timings of about 16 ms at 256x256 and about 52-65 ms at 512x512 for the compact animevideo and general models, with a much slower first call because of compile-and-cache. Hardware not captured. — [ComfyUI Cloud "Real-ESRGAN upscale" node page](https://comfy.icu/node/GeneretiCoreUpscale) (snippet only)
- Note the conflict between the two Core ML sources on whether these models run on the Neural Engine: the M3 Ultra repository says they run on GPU regardless; the M5 Max / macOS 27 conversion says it targets the Neural Engine. Different conversions, chips and OS versions; not reconciled. — [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml); [coreai-community/Real-ESRGAN-CoreAI](https://huggingface.co/coreai-community/Real-ESRGAN-CoreAI)

PyTorch MPS:
- A ComfyUI issue reports silent output corruption on MPS for a large Real-ESRGAN upscale (1280x720 to 1920x1080): content sheared and repeated horizontally with heavy striping. — [Comfy-Org/ComfyUI issue 14837](https://github.com/Comfy-Org/ComfyUI/issues/14837) (snippet only)

Non-Apple reference timing:
- A third-party repository reports about 42.1 ms per call for realesr-general-x4v3 at 512x512 on CUDA with the original code and about 24.0 ms for its fastest variant. — [fastforks/compact on Hugging Face](https://huggingface.co/fastforks/compact) (snippet only; CUDA, not Apple Silicon)

OpenCV `dnn_superres` (opencv-contrib), measured table from the module README:
- x4 on a 768x512 image, CPU: EDSR 3.27 s (PSNR 29.24, SSIM 0.921); ESPCN 0.0116 s (26.55, 0.881); FSRCNN 0.0130 s (26.56, 0.881); LapSRN 0.283 s (26.73, 0.886); bicubic 0.00031 s (26.06, 0.875); Lanczos 0.00101 s (25.91, 0.871); nearest 0.00014 s (23.56, 0.817). The CPU for this table is not stated. — [opencv_contrib dnn_superres README](https://github.com/opencv/opencv_contrib/blob/4.x/modules/dnn_superres/README.md)
- Per-model notes for 256x256 inputs on an Intel i7-9700K: EDSR under 3 s, ESPCN and FSRCNN under 0.01 s, LapSRN under 0.1 s. — [opencv_contrib dnn_superres README](https://github.com/opencv/opencv_contrib/blob/4.x/modules/dnn_superres/README.md)
- Model sizes: EDSR about 38.5 MB (quantised from about 150 MB); ESPCN about 100 KB; FSRCNN about 40 KB (FSRCNN-small about 9 KB); LapSRN 1-5 MB. Models are downloaded separately from the trainers' GitHub repositories (Saafke/EDSR_Tensorflow, fannymonori/TF-ESPCN, Saafke/FSRCNN_Tensorflow, fannymonori/TF-LapSRN). — [opencv_contrib dnn_superres README](https://github.com/opencv/opencv_contrib/blob/4.x/modules/dnn_superres/README.md)

GFPGAN and CodeFormer:
- GFPGAN versions: V1 (paper model, with colourisation); V1.2 (no colourisation, "no CUDA extensions are required", sharper but "some outputs are unnatural"); V1.3 (more natural, but "not very sharp" and "a slight change on identity"); V1.4 ("slightly more details and better identity than V1.3"). The README gives no speed numbers or file sizes. — [TencentARC/GFPGAN README](https://github.com/TencentARC/GFPGAN)
- CodeFormer's README gives no speed numbers. — [CodeFormer README](https://github.com/sczhou/CodeFormer)

### Inferences
- Extrapolating to the project's input size (not measured): a 64x64 to 128x128 crop has 1/64 to 1/16 the pixels of the 512x512 benchmark input. If time scaled with pixel count, the compact general model at 0.03 s per 512x512 on an M3 Ultra would take low single-digit milliseconds per crop, and even RealESRGAN_x4plus (0.47 s per 512x512) would be in the tens of milliseconds. Fixed per-call overhead will dominate at this size, an M3 Ultra is far faster than a base M-series chip, and the Core ML ports use fixed input shapes (522x522 or 128x128), so a small crop either gets padded to the fixed size or needs a re-export at the crop size. Treat this as "real time looks feasible for the compact model", to be confirmed by a local timing.
- On the OpenCV numbers, ESPCN and FSRCNN gain only about 0.5 dB PSNR over bicubic at x4 on a clean test image; that is a small quality change for the added dependency, and those models were not trained on compressed video. EDSR's 3 s per frame on CPU is impractical for video unless crops are tiny.
- For a Python 3.14 pipeline, the lowest-friction options are the ones needing no compiled extras: PyTorch with the SRVGGNetCompact architecture (a short plain-convolution network) on CPU or MPS, or `cv2.dnn_superres` if the installed OpenCV build includes contrib modules. Core ML and MLX ports add packages whose Python 3.14 wheel availability was not checked.
- The MPS corruption report means MPS output should be compared against CPU output on a few frames before it is trusted.
- Face-restoration models (GFPGAN, CodeFormer) are a different category from general upscalers: they synthesise facial detail from a learned face prior. The GFPGAN README itself lists "a slight change on identity" as a weakness of V1.3. For lip reading the equivalent risk is a plausible but invented mouth shape.

### Gaps
- No PyTorch MPS benchmark was found for Real-ESRGAN, SwinIR, GFPGAN or CodeFormer on Apple Silicon. No MPS-versus-CPU comparison for any SR model was found.
- No Apple Silicon timing of any kind was found for SwinIR, BasicVSR++, RealBasicVSR, GFPGAN or CodeFormer. Model sizes and memory use for these five were also not retrieved.
- No published timing was found for small inputs (64x64 to 128x128) on any Apple chip; all Apple figures above are for 256x256 or 512x512 inputs, and all on high-end chips (M3 Ultra, M5 Max).
- No timing was found for `realesrgan-ncnn-vulkan` on Apple Silicon, and whether the official v0.2.5.0 macOS binary is native arm64 or runs under Rosetta was not established. The official README does not show a newer release.
- No Apple Silicon timing was found for OpenCV `dnn_superres`; the published numbers are Intel desktop CPU. Whether current `opencv-contrib-python` wheels exist for Python 3.14 and still ship `dnn_superres` under OpenCV 5.x was not checked.
- Memory footprint figures were not found for any model.
- BasicVSR++ and RealBasicVSR (MMagic) were not researched beyond the absence of Apple benchmarks; their MPS compatibility (they depend on optical-flow and deformable-convolution operators) is unknown.

## 5. Licences that matter for adoption

### Takeaway
The general-purpose upscalers are permissively licensed (Real-ESRGAN BSD-3-Clause; YuNet MIT), but the face-specific restorers carry non-commercial strings: CodeFormer is under the non-commercial S-Lab License 1.0, and GFPGAN, although Apache-2.0 itself, lists NVIDIA's non-commercial StyleGAN2 code and CC BY-NC-SA DFDNet among its third-party components and sits downstream of the non-commercial FFHQ dataset. InsightFace's pretrained detection models are non-commercial research only.

### Cited Findings
- Real-ESRGAN: BSD-3-Clause. — [xinntao/Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN)
- Real-ESRGAN converted weights are redistributed under BSD-3-Clause by the MLX and Core ML ports; the Core ML wrapper code is MIT. — [mlx-community/Real-ESRGAN-general-x4v3](https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3); [gil/real-esrgan-coreml](https://github.com/gil/real-esrgan-coreml)
- GFPGAN: "GFPGAN is released under Apache License Version 2.0." — [TencentARC/GFPGAN README](https://github.com/TencentARC/GFPGAN)
- GFPGAN's LICENSE file lists third-party components: basicsr (Apache-2.0); facexlib (MIT); StyleGAN2 PyTorch reimplementation by Kim Seonghyeon (MIT); official NVIDIA StyleGAN2 code under the NVIDIA Source Code License, whose section 3.3 says the work "only may be used or intended for use non-commercially" (defined as research or evaluation only); and DFDNet under CC BY-NC-SA 4.0. The file does not say which of these components are actually shipped in which GFPGAN model version. — [GFPGAN LICENSE](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE)
- GFPGAN V1.2 and later require "no CUDA extensions". — [TencentARC/GFPGAN README](https://github.com/TencentARC/GFPGAN)
- CodeFormer: "This project is licensed under NTU S-Lab License 1.0. Redistribution and use should follow this license." The licence permits redistribution and use "for non-commercial purpose" with the usual notice conditions, and directs anyone wanting commercial use to contact the contributors. — [CodeFormer README](https://github.com/sczhou/CodeFormer); [CodeFormer LICENSE](https://github.com/sczhou/CodeFormer/blob/master/LICENSE)
- FFHQ dataset: made available under CC BY-NC-SA 4.0 by NVIDIA; individual images carry Flickr licences that "allow free use, redistribution, and adaptation for non-commercial purposes". The dataset page also says it "should not be used for, development or improvement of facial recognition technologies". — [NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset)
- InsightFace: code MIT; training data and all pretrained models (manual or auto-downloaded) "available for non-commercial research purposes only"; commercial licences by contacting the project. — [InsightFace repository README](https://github.com/deepinsight/insightface)
- YuNet: MIT for all files in the model directory. — [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- OpenCV `dnn_superres` models: the module README names the third-party repositories the models come from but states no licence for the model files. — [opencv_contrib dnn_superres README](https://github.com/opencv/opencv_contrib/blob/4.x/modules/dnn_superres/README.md)

### Inferences
- For a tool that might ever be distributed or used commercially, the clean set is: Real-ESRGAN (code and weights, BSD-3), YuNet (MIT), MediaPipe, and plain interpolation. CodeFormer and InsightFace weights are excluded by their own terms. GFPGAN is ambiguous: the Apache-2.0 label covers the code, but the non-commercial components in its licence file and the FFHQ training data make its weights a legal question rather than a settled one.
- Whether a model trained on a non-commercial dataset inherits that restriction is unsettled and not answered by any source here; the FFHQ terms are stated for the dataset, not for derived model weights. If the project is personal or research-only this matters less, but it should be recorded as a known risk.
- FFHQ's "not for facial recognition" clause is worth noting for a project that analyses faces, even though lip reading is not identification.

### Gaps
- BasicSR (Apache-2.0 per the GFPGAN licence file's listing of `basicsr`, but its own repository was not opened), SwinIR, BasicVSR++ and MMagic licences were not verified from their repositories.
- Training-data terms for Real-ESRGAN (the brief suggests DIV2K, Flickr2K, OST) were not confirmed: the Real-ESRGAN README page as fetched does not mention the training datasets, and the DIV2K terms were not retrieved.
- Which GFPGAN versions actually include NVIDIA StyleGAN2-licensed code (as opposed to the MIT "clean" reimplementation) could not be determined from the licence file.
- Licences of the four individual `dnn_superres` model repositories were not checked.
- The licence of the SRVGG "compact" weights specifically is taken to be the repository's BSD-3; no separate statement for individual weight files was found.

## 6. Existing tools that upscale a region and then recognise, and what they warn

### Takeaway
The forensic video field is openly cautious: Amped Software, the main vendor, argues that single-image face super-resolution adds information that did not come from the footage and is unsuitable for forensic use, and a December 2026 study found blind face restoration lowered true-match rates in most conditions tested and never significantly raised them. No product was found that documents a "mark a region, upscale, then lip-read" workflow.

### Cited Findings
- Amped Software (maker of Amped FIVE) on its perspective super-resolution filter: it is intended for flat targets such as licence plates, and using it on faces or other non-flat subjects may be inappropriate and forensically unsafe. — [Amped blog, "Super Resolution from Different Perspectives", 2023-09-19](https://blog.ampedsoftware.com/2023/09/19/super-resolution-from-different-perspectives) (snippet only)
- Amped's earlier position on single-image face super-resolution: most implementations add data that does not come from the case footage, which makes them unsuitable for forensic work; a deep-learning demonstration it discusses produced plausible faces drawn from the training set, including one that appeared to be a different sex from the subject. — [Amped blog, "Be Conscious of the Algorithms You Use in a Forensic Setting", 2016-09-21](https://blog.ampedsoftware.com/2016/09/21/be-conscious-of-the-algorithms-you-use-in-a-forensic-setting) (snippet only)
- "Manufactured Matches" (Apartsin and Aperstein, arXiv, submitted 2026-12-01, v2 2026-12-06; a preprint): with the matcher threshold calibrated on unrestored probes, reference-guided face restoration caused an 8-pixel non-enrolled stranger to be accepted at 5 to 20 times the 1% false-positive identification rate; recalibrating thresholds did not raise the true-match rate. Blind restoration lowered the true-match rate in 94 of 112 conditions and significantly raised it in none. Frame pooling "plateaus below the next resolution step". The authors recommend making accept decisions on the unrestored probe and testing any restoration front end on non-enrolled probes. — [arXiv 2612.01644](https://arxiv.org/abs/2612.01644)
- Real-ESRGAN itself ships a region-specific path of this kind: detect faces, restore them with GFPGAN, paste back (`--face_enhance`). It is a visual enhancement feature; the README makes no recognition claim. — [xinntao/Real-ESRGAN README](https://github.com/xinntao/Real-ESRGAN)
- A real-world surveillance face SR study exists (Aakerberg et al., IET Image Processing 2022, "Real-world super-resolution of face-images from surveillance cameras"); not read. — [IET Image Processing](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ipr2.12359) (title only)

### Inferences
- The forensic community's distinction is useful for this project: methods that combine real information from several frames (multi-frame integration, as in Amped's plate workflow) are treated as legitimate, while single-image learned enhancement is treated as invention. A lip-reading pipeline has the same concern: a GAN upscaler can produce a sharp mouth that was never in the footage, and the lip-reading model would then read the upscaler's guess.
- The "Manufactured Matches" result is about identity matching, not lip reading, and is a fresh preprint; but its headline (restoration did not help recognition and often hurt it) is the closest recent evidence on "restore, then recognise" and points the same way as the 2018-2019 recognition studies in sections 1 and 3.
- Its recommended control transfers directly: evaluate any upscaling front end against the un-upscaled (or simply interpolated) input on the downstream task, rather than judging by how the upscaled frames look.

### Gaps
- No product documentation was found for a region-of-interest "upscale then lip-read" or "upscale then recognise text" workflow in surveillance or forensic software. Vendor products other than Amped (for example Cognitech, MotionDSP/Ikena, Topaz Video AI) were not researched.
- Amped's current documentation for any AI-based face enhancement feature, and any explicit disclaimer text in it, was not found. A competitor's marketing page attributes "Face Enhancement" features to Amped-style tools; that is not an Amped source and is not relied on here.
- Both Amped blog posts were seen as search excerpts only; exact wording should be checked before quoting.
- No source was found on upscaling for licence-plate or text recognition specifically (multi-frame SR then OCR), beyond Amped's mention of plates.
