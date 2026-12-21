# Word timestamps, per-word confidence, and video-to-text pipeline engineering (ASR + VSR), as of Dec 2026

Scope: how to emit (a) a transcript and (b) a per-word stream {word, start, end, confidence %} from a video file, with or without audio, on a Mac (Apple Silicon). Research done 2026-12-16 with about 17 search/fetch calls. Claims from my own background knowledge that I could not confirm in this session are marked [unverified].

## 1. Word timestamps: forced alignment and built-in word timing (audio ASR and VSR)

### Takeaway
There are two main ways to get word times from audio. (1) Whisper's own cross-attention + DTW timing, used by faster-whisper `word_timestamps=True` and by whisper-timestamped, adds no extra model and also yields a per-word probability. (2) Separate CTC forced alignment with wav2vec2 (WhisperX, torchaudio `forced_align`/`Wav2Vec2FABundle`, NeMo Forced Aligner) gives tighter boundaries, but each language needs its own model and words containing digits or symbols get no time. For VSR the same CTC forced-alignment math works on 25 fps visual encoder frames, which gives 40 ms resolution. No off-the-shelf VSR repo emits timestamps, so you have to write that yourself.

### Cited Findings
- **WhisperX** (BSD-2-Clause) has three stages: VAD pre-segmentation, batched Whisper transcription (faster-whisper backend), then forced alignment with a phoneme-recognition wav2vec2 model to get word-level timestamps. — [WhisperX paper arXiv 2303.00747](https://arxiv.org/html/2303.00747v2); [GitHub](https://github.com/m-bain/whisperx)
- WhisperX claims "70x realtime with large-v2" through batching, using under 8 GB GPU memory for large-v2 with beam_size=5. CPU use is documented as `--compute_type int8 --device cpu`, including on macOS. GPU use needs CUDA 12.8, and the README has no MPS notes. — [GitHub README](https://github.com/m-bain/whisperx)
- WhisperX limitations: words with characters missing from the alignment model's dictionary (e.g. "2014.", "£13.60") get no timing. Overlapping speech is handled poorly. Batching runs Whisper without its own timestamps, so output can differ from vanilla Whisper. Default alignment models cover en/fr/de/es/it via torchaudio and other languages via Hugging Face. The README says "a bigger alignment model was not found to be that helpful". — [GitHub README](https://github.com/m-bain/whisperx); [search summary of README](https://pypi.org/project/whisperx)
- WhisperX diarization uses pyannote `speaker-diarization-community-1` (CC-BY-4.0). It needs a Hugging Face token and acceptance of the model's user agreement, and supports min/max speaker counts. `--highlight_words True` writes word timing into the SRT. — [GitHub README](https://github.com/m-bain/whisperx)
- **whispermlx** is a WhisperX fork that swaps the backend for mlx-whisper so it runs natively on Apple Silicon. It still uses wav2vec2 forced alignment for word timestamps and maps "large-v3-turbo" to `mlx-community/whisper-large-v3-turbo`. — [whispermlx GitHub](https://github.com/kalebjs/whispermlx); [PyPI](https://pypi.org/project/whispermlx/)
- **faster-whisper** (MIT): `transcribe(..., word_timestamps=True)` returns `segment.words`. Each `Word` dataclass has `start`, `end`, `word`, `probability`. Timing uses "the cross-attention pattern and dynamic time warping" via CTranslate2 `align` with `median_filter_width=7`. — [transcribe.py source](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/faster_whisper/transcribe.py); [README](https://github.com/SYSTRAN/faster-whisper)
- faster-whisper `hallucination_silence_threshold` works only with word_timestamps. It uses a word anomaly score that penalizes word probability < 0.15, duration < 0.133 s, and duration > 2.0 s. — [transcribe.py](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/faster_whisper/transcribe.py)
- **whisper-timestamped** (AGPL-3.0, which matters for commercial use) uses DTW on cross-attention weights. Each word has `text, start, end, confidence`, and each segment has `confidence`, `avg_logprob`, `no_speech_prob`, `compression_ratio`. VAD options are Silero (default) or auditok. `--accurate` gives beam 5 / best_of 5 with temperature fallback. It writes JSON, plus CSV/SRT/VTT/TSV with word timestamps. It argues that wav2vec alignment needs a model per language, extra memory and character normalization, and handles disfluencies poorly. Disfluency detection inserts `[*]` tokens. The author calls it experimental and publishes no accuracy benchmarks. — [GitHub](https://github.com/linto-ai/whisper-timestamped)
- **torchaudio**: `torchaudio.functional.forced_align()` is the core CTC forced-alignment API, and `torchaudio.pipelines.Wav2Vec2FABundle` bundles it with a pretrained model for aligning a corpus. TorchAudio entered maintenance mode at 2.8. Some APIs were "deprecated in 2.8 and will be removed in 2.9", and audio/video I/O is moving to TorchCodec. — [forced alignment tutorial](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html)
- Sources disagree on whether `forced_align` itself was removed. The 2.8 docs say "This function has been deprecated. It will be removed from 2.9 release", but a 2.9.0 API page for `forced_align` still exists and notes that only batch_size==1 is supported. — [2.8 forced_align doc](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.functional.forced_align.html); [2.9 forced_align doc](https://docs.pytorch.org/audio/2.9.0/generated/torchaudio.functional.forced_align.html)
- torchaudio tutorial word scoring: frame probabilities come from the exponentiated log-softmax emissions. Repeated frames are merged into segments, each segment scored by its mean frame probability, and a word's score is the length-weighted average of its segment scores. Word spans are split at the `|` token. — [tutorial](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html)
- NVIDIA NeMo Forced Aligner (NFA) is documented as a NeMo tool. I only saw its docs page in search results and did not read it in detail. — [NFA docs](https://docs.nvidia.com/nemo/speech/nightly/tools/nemo_forced_aligner.html)
- **VSR frame rate**: in Auto-AVSR, audio and visual features from the ASR and VSR encoders run at 25 fps. — [Auto-AVSR arXiv 2303.14307](https://arxiv.org/html/2303.14307v3)
- Auto-AVSR is trained with hybrid CTC/attention (CTC loss weight default 0.1). Model sizes are about 250M parameters (VSR) and 243M (ASR). The repo says nothing about timestamps or confidence. — [auto_avsr GitHub](https://github.com/mpc001/auto_avsr)
- Visual_Speech_Recognition_for_Multiple_Languages: `python infer.py config_filename=... data_filename=<video>`. Face detection is RetinaFace by default or MediaPipe via `detector=mediapipe`. `gpu_idx=-1` switches to CPU. The README does not document an output format or timestamps. — [GitHub](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)

### Inferences
- **Recommended audio path on a Mac**: use faster-whisper (CPU int8) or mlx-whisper, with `word_timestamps=True`, for a first prototype. It gives start, end and probability per word from a single model. Add a wav2vec2 CTC re-alignment pass (WhisperX/whispermlx, or torchaudio `Wav2Vec2FABundle` pinned to torchaudio ≤2.8/2.9) only if boundary precision matters. Keep Whisper's probability as the confidence even when the times come from wav2vec2. Words the aligner cannot time (numbers) can fall back to the DTW times.
- **VSR timestamps (custom code)**: run the VSR encoder on the mouth-ROI video (25 fps). Take the CTC head's log-softmax posteriors (T×V). Decode with joint CTC/attention beam search to get the hypothesis, then CTC-force-align that hypothesis to the CTC posteriors using the same Viterbi as `torchaudio.functional.forced_align`. Frame index × 0.04 s plus the clip's start offset gives the time. Auto-AVSR's VSR vocabulary is SentencePiece subword units [unverified], so group tokens into words on the word-boundary marker. The low CTC weight (0.1) during training means the CTC posteriors may be peaky or less accurate than the attention decoder. Treat VSR word boundaries as roughly ±1–2 frames (±40–80 ms) until you measure them.
- If the source video is not 25 fps, resample with ffmpeg (`-r 25`) before VSR, or the times will drift.

### Gaps
- No published benchmark isolating wav2vec2 alignment runtime, and no word-boundary accuracy comparison of DTW vs wav2vec2 vs MFA found in this session.
- Montreal Forced Aligner was not researched (out of call budget). It is a Kaldi-based, phone-level aligner that needs a pronunciation dictionary [unverified], so it is probably overkill here.
- No mlx-whisper word-timestamp speed numbers on M-series chips were found.
- Final status of `torchaudio.functional.forced_align` in torchaudio 2.9/2.10 is unresolved. The third-party `ctc-forced-aligner` package was not checked.

## 2. Per-word confidence estimation and calibration (ASR and lip reading)

### Takeaway
The cheapest per-word "likelihood" is the mean (or min/product) of the token softmax probabilities in each word, which is what faster-whisper's `probability` is. It is usable but miscalibrated: roughly OK on clean audio, increasingly overconfident in noise. Better options, in increasing cost: entropy-based (Tsallis) frame/token confidence (NeMo, training-free), post-hoc temperature scaling fitted on a small labelled set, then a learned confidence estimation module (CEM) or fine-tuned Whisper confidence head. I found no work that gives calibrated per-word confidence for lip reading, so you would need to calibrate it yourself.

### Cited Findings
- faster-whisper word probability = `np.mean` of the word's token probabilities. — [transcribe.py](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/faster_whisper/transcribe.py)
- **Whisper calibration in noise** (arXiv 2509.07195, Whisper-medium-en). Token confidence = softmax over the full 51,865-token vocabulary at each step, and "overconfident" = wrong with confidence ≥ 0.7. ECE is 0.0412 at +10 to +5 dB SNR but 0.2396 at −18 to −15 dB. The paper says Whisper is "well-calibrated on clean inputs" but "increasingly overconfident under noise", with metrics stable until about −5 to −10 dB. Its selective temperature scaling (a 3.4M-parameter classifier flags overconfident tokens, which are then divided by T = 1 + softplus(·) > 1) cut low-SNR ECE from 0.086 to 0.036 (−58%) and overconfident mass from 11.1% to 6.6%. ECE got worse in the 0 to −5 dB band. The paper also notes that ECE cannot tell over- from under-confidence, so it should be paired with NCE. — [arXiv 2509.07195](https://arxiv.org/html/2509.07195v1)
- **"Adopting Whisper for Confidence Estimation"** (arXiv 2502.13446): fine-tunes a copy of Whisper's decoder to output word-level confidence, scoring each word at its last token. The fine-tuned Whisper-large beats a CEM baseline across datasets. — [arXiv 2502.13446](https://arxiv.org/html/2502.13446v1)
- Calibration of Whisper sub-token probabilities varies by language for the Large model (ICNLSP 2024). — [ACL Anthology](https://aclanthology.org/2024.icnlsp-1.15.pdf)
- **NVIDIA entropy-based confidence** (Laptev & Ginsburg, arXiv 2212.08703): training-free, word-level confidence from normalized Tsallis/Rényi entropy of per-frame/token distributions, aggregated to words by mean, min or product. A lower entropic index α means more sensitivity, which helps counter overconfidence. NVIDIA describes these as analogues of temperature scaling, with α = 1/3 a good default. Implemented in NeMo. — [arXiv 2212.08703](https://arxiv.org/pdf/2212.08703); [NVIDIA blog](https://developer.nvidia.com/blog/entropy-based-methods-for-word-level-asr-confidence-estimation)
- NeMo config: Tsallis entropy is the default/recommended type, aggregation is mean/min/max/prod, and the example uses `alpha: 0.33`, `entropy_norm: "exp"`. Defaults differ slightly between docs versions. — [NeMo docs 3.0](https://docs.nvidia.com/nemo/speech/3.0.0/asr/asr_language_modeling_and_customization.html); [NeMo docs latest](https://docs.nvidia.com/nemo/speech/latest/asr/asr_language_modeling_and_customization.html)
- A 2025 paper uses Tsallis confidence with Parakeet for error correction on disordered speech, citing that modern ASR models are often overconfident. — [arXiv 2509.25048](https://arxiv.org/pdf/2509.25048)
- **Qiu et al., "Learning Word-Level Confidence for Subword E2E ASR"** (Google, ICASSP 2021): word-piece tokenization is not unique, so subword-level confidence labels are noisy. The authors propose a self-attention confidence model that learns word-level confidence directly, using features from multiple hypotheses, and report substantial NCE/AUC/RMSE gains on Voice Search. The method is patented as US11610586B2. — [arXiv 2103.06716](https://arxiv.org/abs/2103.06716v1); [Google Patents](https://patents.google.com/patent/US11610586)
- Other benchmarks: "An evaluation of word-level confidence estimation for E2E ASR" (arXiv 2101.05525) and TeLeS (arXiv 2401.03251, temporal lexeme similarity confidence). — [arXiv 2101.05525](https://arxiv.org/pdf/2101.05525); [arXiv 2401.03251](https://arxiv.org/pdf/2401.03251)
- **Lip reading confidence**: I found no paper on calibrated per-word confidence for visual-only lip reading. Related work:
  - IBM's audio-visual ASR used single-modality confidence (e.g. stream entropy) to weight audio vs video streams, but its best measure fell well short of an oracle. — [IBM Research](https://researcher.watson.ibm.com/publications/stream-confidence-estimation-for-audio-visual-speech-recognition)
  - Zeiler et al. (ICASSP 2016) fed audio/visual observation uncertainties into decoding and improved AV recognition. — [White Rose eprint](https://eprints.whiterose.ac.uk/102623/7/Zeiler_submitted%20%281%29.pdf)
  - Viseme-based fine-tuning reduces VSR uncertainty for homophenes. — [arXiv 2307.10157](https://arxiv.org/pdf/2307.10157)
- VSR is inherently far less accurate than ASR. Auto-AVSR on LRS3 reports VSR WER 20.3% (repo) or 19.1% (other sources), against ASR 1.0% and AV 0.9%, and those are on clean TED-style frontal video. — [auto_avsr GitHub](https://github.com/mpc001/auto_avsr); [Auto-AVSR paper](https://arxiv.org/html/2303.14307v3); [AKVSR comparison table](https://arxiv.org/pdf/2308.07593)
- Human lip readers range from 23% to 73% accuracy, per a study cited in a review. — [search summary; arXiv 1409.1411](https://arxiv.org/pdf/1409.1411)

### Inferences
- **Practical recipe for the "likelihood %"**:
  1. Raw score per word = mean token probability (faster-whisper/whisper-timestamped give this directly). For VSR, compute the same from the attention decoder's token softmax during beam search, or from CTC posteriors along the aligned path (the torchaudio-style length-weighted mean).
  2. Optionally replace or augment it with Tsallis-entropy confidence (α≈0.33), which needs the full distribution per token. This is easy if you control decoding.
  3. Calibrate. Hand-label about 30–60 minutes of in-domain video, align hypotheses to the reference to get a correct/incorrect label per word, and fit temperature scaling, Platt or isotonic regression on the word scores. Report ECE and NCE.
  4. Output `confidence_raw` and `confidence_calibrated`, and state in the metadata that it is "estimated probability the word is correct" rather than a guarantee.
- Use **min** aggregation, or include it as an extra field, for long multi-token words, because mean hides one bad sub-token.
- Expect uncalibrated VSR confidences to be strongly overconfident: attention decoder plus language model, with WER ≥20% even in benchmark conditions. This is an inference by analogy with ASR findings, not a measured result.

### Gaps
- No quantitative ECE numbers for faster-whisper word `probability` on clean English were found. The 2509.07195 values are token-level on Whisper-medium.
- No VSR-specific confidence or calibration study was found. This looks like a genuine gap in the literature, not just a search miss, but I searched only once.
- "Oneata/Laptev" in the brief: the Laptev & Ginsburg (NVIDIA) entropy work is covered above. I did not find a separate Oneata confidence paper.

## 3. Output formats (JSON/JSONL, WebVTT/SRT word cues, CTM)

### Takeaway
Use JSON for the transcript plus metadata and JSONL (one word per line) for the word stream. Optionally also emit NIST CTM, which has a native optional confidence column and works with sclite scoring, and WebVTT/SRT for viewing. None of the subtitle formats has a confidence field.

### Cited Findings
- CTM grammar: `<F> <C> <BT> <DUR> <WORD> [<CONF>]`, meaning waveform ID, channel (A/B), begin time in seconds from file start, duration, word, and optional confidence. sclite auto-detects confidence in a hypothesis CTM. Files must be sorted by the first three columns. — [SCTK infmts.htm](https://raw.githubusercontent.com/usnistgov/SCTK/master/doc/infmts.htm)
- WebVTT cue timings are `hh:mm:ss.ttt`. The spec defines inline timestamp tags in cue text for karaoke-style timing, but browser rendering support has historically been limited: a 2014 W3C thread pointed to an open bug. — [W3C WebVTT](https://www.w3.org/TR/webvtt1/); [W3C list 2014](https://lists.w3.org/Archives/Public/public-texttracks/2014Sep/0007.html); [MDN](https://developer.mozilla.org/en-US/docs/Web/API/WebVTT_API/Web_Video_Text_Tracks_format)
- FFmpeg's WebVTT decoder treats inline cue timestamps as absolute media-timeline times. — [ffmpeg webvttdec.c](https://www.ffmpeg.org/doxygen/trunk/libavcodec_2webvttdec_8c_source.html)
- W3C Sync Media Lite proposes one cue per word with JSON payloads instead of inline tags. — [Sync Media Lite](https://w3c.github.io/sync-media-pub/sync-media-lite)
- Output support in the tools:
  - whisper-timestamped writes JSON/CSV/SRT/VTT/TSV with word timestamps. — [GitHub](https://github.com/linto-ai/whisper-timestamped)
  - WhisperX writes SRT with `--highlight_words`. — [GitHub](https://github.com/m-bain/whisperx)

### Inferences
- Suggested JSONL record: `{"i":12,"word":"hello","start":3.42,"end":3.71,"conf":0.83,"conf_raw":0.97,"source":"audio|visual|fused","speaker":"S1","alt":[...]}`. Keep times in float seconds (ms precision) relative to the start of the media file. Write a header line or a sidecar JSON with model names, versions, fps, sample rate, and calibration method.
- For human review, emit a WebVTT with one cue per word (or phrase cues with inline `<timestamp>` tags), and put the confidence in a NOTE or as a class such as `<c.lowconf>`, since there is no confidence field.

### Gaps
- No standard subtitle format carries confidence. The CTM confidence column has no defined calibration semantics.

## 4. Pipeline engineering: demux, audio usability, face tracking, fusion, multiple speakers

### Takeaway
Pipeline: ffprobe → ffmpeg extract 16 kHz mono WAV plus 25 fps video → Silero VAD (plus a crude SNR/level check) to decide whether the audio is usable → ASR with word timestamps. In parallel, or as a fallback when audio is absent or unusable: face detection/tracking (RetinaFace or MediaPipe) → mouth ROI crop → VSR → CTC alignment. Then fuse and attach speaker labels with pyannote diarization. Fusing the audio and visual hypotheses at word level (ROVER-style, confidence-weighted) is doable but mostly custom work. An off-the-shelf AVSR model (Auto-AVSR) fuses inside the model but gives no timestamps or confidence out of the box.

### Cited Findings
- **Silero VAD** (MIT): about 2 MB JIT model, under 1 ms per 30+ ms chunk on one CPU thread, 8/16 kHz, PyTorch or ONNX Runtime. `get_speech_timestamps(wav, model, return_seconds=True)` returns speech segments. — [silero-vad GitHub](https://github.com/snakers4/silero-vad)
- whisper-timestamped warns that newer Silero versions can produce false alarms on silence, and offers pinned `silero:v3.1`. — [whisper-timestamped](https://github.com/linto-ai/whisper-timestamped)
- faster-whisper `vad_filter=True` uses Silero and by default only removes silence longer than 2 s (`min_silence_duration_ms` is tunable). VAD is on by default in batched mode. — [faster-whisper README](https://github.com/SYSTRAN/faster-whisper)
- Face detection for VSR is RetinaFace (default) or the MediaPipe tracker. — [VSR multi-language repo](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- Audio-visual fusion from the literature: stream-confidence (entropy) weighting of audio vs video (IBM), and observation-uncertainty decoding (Zeiler 2016). Auto-AVSR's joint AV model reaches 0.9% WER on LRS3, against 1.0% for audio-only. — [IBM](https://researcher.watson.ibm.com/publications/stream-confidence-estimation-for-audio-visual-speech-recognition); [Zeiler](https://eprints.whiterose.ac.uk/102623/7/Zeiler_submitted%20%281%29.pdf); [Auto-AVSR](https://arxiv.org/html/2303.14307v3)
- WhisperX diarization: pyannote community-1, "far from perfect", poor on overlapping speech. — [WhisperX](https://github.com/m-bain/whisperx)

### Inferences
- **Concrete steps** (ffmpeg flags from standard usage, [unverified] in this session):
  - `ffprobe -v error -select_streams a -show_entries stream=codec_type -of csv=p=0 in.mp4` to check for an audio stream.
  - `ffmpeg -i in.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le audio.wav` to extract audio.
  - `ffmpeg -i in.mp4 -an -r 25 video25.mp4` to get 25 fps video for VSR.
  - Usability check: speech ratio from Silero, RMS level (reject near-silence), and a rough SNR (speech-segment energy vs non-speech energy, e.g. treat < 0–5 dB as "poor"). The 2509.07195 data suggests Whisper confidence degrades sharply below about −5 dB SNR.
- **Fusion options**, simplest first:
  - (a) Mode switch: audio usable → ASR only; otherwise → VSR only.
  - (b) Per-segment pick: use the higher mean calibrated confidence per VAD segment.
  - (c) ROVER-style word-level fusion: time-align both hypotheses into a word transition network and vote with calibrated confidences. ROVER is Fiscus (1997, NIST), [unverified]: not fetched this session.
  - (d) Use a joint AVSR model.
  - Calibrating each modality first is a prerequisite for (b) and (c).
- **Multiple speakers in VSR**: track every face, run active-speaker detection (e.g. TalkNet/LoCoNet-style [unverified]) or use lip-motion energy, then run VSR per speaking face track. Join to audio diarization by temporal overlap. This is the hardest engineering piece.

### Gaps
- ROVER, active-speaker detection models, and SNR estimators (e.g. WADA-SNR, Brouhaha) were not researched this session.
- No turnkey open-source tool was found that does word-level AV fusion with confidences.

## 5. Compute/effort on a Mac, and legal/ethical considerations

### Takeaway
The audio path is easy on Apple Silicon: faster-whisper CPU int8, or MLX via mlx-whisper/whispermlx, at roughly real-time or better. The VSR path is research-grade. Its CUDA-first repos run on CPU (slow) and MPS support is untested. Its licenses are mostly non-commercial: the multi-language VSR code is "non-commercial / benchmarking only" and LRS3-trained weights inherit BY-NC-ND TED terms. Lip reading also raises well-documented surveillance and privacy concerns.

### Cited Findings
- faster-whisper benchmark, 13 min of audio, beam 5:
  - large-v2 on an RTX 3070 Ti: fp16 1m03s, int8 59s; batched (batch 8) 16–17 s; openai/whisper 2m23s.
  - small on an i7-12700K CPU (8 threads): int8 1m42s, batched int8 51s; openai/whisper fp32 6m58s.
  - Only CUDA and CPU are documented; nothing on MPS/Metal.
  - [faster-whisper README](https://github.com/SYSTRAN/faster-whisper)
- WhisperX supports CPU int8 on macOS, with no MPS notes. — [WhisperX](https://github.com/m-bain/whisperx)
- whispermlx/mlx-whisper run natively on Apple Silicon via MLX. — [whispermlx](https://github.com/kalebjs/whispermlx)
- Auto-AVSR models are about 250M parameters (VSR). Training defaults were 4 nodes × 8 GPUs. The repo lists no inference hardware requirements. — [auto_avsr](https://github.com/mpc001/auto_avsr)
- VSR-multi-language inference defaults to cuda:0, and `gpu_idx=-1` switches to CPU. — [GitHub](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- **Licenses**:
  - WhisperX BSD-2-Clause, with the pyannote model CC-BY-4.0 and a gated HF agreement. — [WhisperX](https://github.com/m-bain/whisperx)
  - faster-whisper MIT. — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  - whisper-timestamped AGPL-3.0. — [whisper-timestamped](https://github.com/linto-ai/whisper-timestamped)
  - Silero VAD MIT. — [silero-vad](https://github.com/snakers4/silero-vad)
  - auto_avsr code Apache-2.0. Its pretrained models "may have their own licenses or terms derived from the training dataset". — [auto_avsr](https://github.com/mpc001/auto_avsr)
  - Visual_Speech_Recognition_for_Multiple_Languages code: "only be used for comparative or benchmarking purposes", "non-commercial purposes". — [GitHub](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
- LRS3 license: sources conflict. The KAIST page says CC BY 4.0, while the license.txt on the same site says TED terms plus CC BY-NC-ND 4.0. One HF mirror claims the official distribution was discontinued. — [KAIST license.txt](https://mm.kaist.ac.kr/datasets/lip_reading/files/license.txt); [KAIST page](https://mm.kaist.ac.kr/datasets/lip_reading); [HF mirror](https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-raw)
- **Ethics and surveillance**:
  - VSR papers flag "malign surveillance", such as eavesdropping via CCTV. — [arXiv 2110.07603](https://arxiv.org/pdf/2110.07603); [arXiv 2212.06246](https://arxiv.org/pdf/2212.06246)
  - Counterpoint: training data conditions make covert use limited. — [arXiv 2209.09735](https://arxiv.org/pdf/2209.09735)
  - Vice reports on a Motorola Solutions police lip-reading patent and ethicists calling for regulation of biometric surveillance. — [Vice](https://www.vice.com/en/article/tech-companies-are-training-ai-to-read-your-lips)
  - UK watchdog concerns about lip-reading CCTV. — [Futurism](https://futurism.com/the-byte/uk-angry-cctvs-read-lips)
  - Many sounds share visemes, which limits accuracy. — [MIT Tech Review 2014](https://www.technologyreview.com/2014/09/11/12564/the-challenges-and-threats-of-automated-lip-reading/)

### Inferences
- **Effort estimate (developer time, rough, my judgment)**:
  - Audio-only prototype (ffmpeg + faster-whisper/mlx-whisper word timestamps + JSON/JSONL/VTT/CTM writers): about 0.5–2 days.
  - Adding wav2vec2 re-alignment and a basic temperature/isotonic calibration on a hand-labelled set: +2–5 days, mostly labelling.
  - VSR prototype (mouth cropping + Auto-AVSR inference + custom CTC alignment for timestamps + token-probability confidence), getting the CUDA-oriented code running on Mac CPU/MPS: about 1–3 weeks.
  - Production quality (multi-speaker face tracking with active-speaker detection, AV fusion with calibrated confidences, evaluation harness with WER/ECE, packaging, robustness to profile views, low light and frame-rate quirks): about 1–3+ months.
- **Compute on a Mac**: the audio path should run near or faster than real time with turbo/medium models on M-series chips. Specific RTFs are unverified. VSR at about 250M parameters on CPU is likely several times slower than real time [unverified]. Test MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`, since some ops in face detectors or the conformer may not be supported [unverified].
- **Legal**: for anything beyond personal or research use, the audio stack (MIT/BSD) is fine, but the VSR weights and code are effectively non-commercial. Only process video with the consent of the people filmed, and do not run VSR on third-party or CCTV footage. Label visual-only outputs as low-reliability, because WER is ≥20% even on clean benchmarks and confidences are uncalibrated.

### Gaps
- No measured Apple Silicon (MPS/MLX) RTF numbers for mlx-whisper with word timestamps or for Auto-AVSR VSR were found.
- Pretrained Auto-AVSR weight licensing is not stated explicitly. Check before any commercial use.
- No regulatory analysis (EU AI Act biometric provisions, GDPR, wiretap laws) applied to lip reading was researched.
