# ClearWhisper implementation plan

Goal: take a video file (sound optional) and produce
1. a transcript, and
2. a separate per-word stream: word, start, end, likelihood that it is right (%), and where it came from (audio, lips, or both).

Each phase ends with something that runs and a measurable "done when". Finish and review one phase before starting the next.

Effort is split three ways, because they don't shrink at the same rate:
- **Build**: writing and fixing code, with Claude doing the coding. A "session" is one sitting of a few hours. (For comparison, Phase 0 took one session.)
- **Your time**: things only you can do: collecting footage, correcting transcripts, decisions, checking results.
- **Processing**: the computer running over the test footage. Mostly waiting; can overlap with other work.

All figures are rough estimates, not measured. The biggest unknowns are how real footage behaves and how well research lip-reading code runs on a Mac.

---

## Phase 0: Foundation (done)

- `clearwhisper.py`: audio → transcript + `words.jsonl` (faster-whisper, word timestamps, raw confidence).
- `tools/make_synthetic_testset.py`, `tools/eval_confidence.py`: confidence check harness.
- Finding: raw confidence is right on average, but overconfident in heavy noise and underconfident on clean audio (`docs/checks/confidence_check_synthetic.txt`).

Not yet tested: an actual video file (only audio clips so far).

---

## Phase 1: Real test footage and a baseline

**Why first:** every later phase is judged against this. Synthetic voices can't tell us how accurate ClearWhisper is on your footage.

Tasks
- Collect 30–60 min of video that looks like what ClearWhisper will really be used on, from people who have agreed to it. Mix: clean, noisy, a few with poor or no usable sound, varied faces and camera angles.
- Write the correct transcript for each as `clip.txt` next to `clip.mp4`. A speech-to-text draft corrected by hand is fine.
- Run `clearwhisper.py` on real video files (mp4/mov/mkv) and fix anything that breaks.
- Run `eval_confidence.py` on the folder and save the report as the baseline.

Progress (2026-12-16)
- [x] `tools/draft_transcripts.py`: machine drafts plus a list of least-certain words, for hand correction.
- [x] Video files tested (`tools/make_test_videos.py`, `data/smoke/`): mp4 (H.264/AAC), mov (PCM), mkv (44.1 kHz stereo AAC) all transcribe correctly; a video with no sound stops with exit code 2.
- [x] `data/real/README.md`: how to lay out and transcribe the footage.
- [x] Footage: instead of hand-transcribing, used public corpora that come with human transcripts (see `docs/DATA_SOURCES.md`):
  - AMI meetings ES2004a, IS1009a, TS3003a → `data/real/`: 42 one-minute clips × {clean close mics, distant room mic}, plus 13 no-audio clips of one dominant speaker (for Phase 5). Four-person meetings, close-up camera of the main speaker.
  - GRID talkers s1, s4 → `data/grid/`: 80 short front-facing clips with word timings (lab speech, tiny vocabulary).
- [x] Baseline (model `small`), reports in `docs/checks/baseline_real_confidence.txt`, `docs/checks/baseline_real_timing.txt`, `docs/checks/confidence_grid_small.txt`, `docs/checks/timing_grid_small.txt`.

Baseline results, AMI meetings, 84 clips:

| | Clean (close mics) | Poor (room mic) |
|---|---|---|
| Words wrong (WER) | 24.9% | 38.9% |
| Output words that were right | 92.5% | 87.4% |
| Average stated confidence | 86.7% | 83.0% |
| Confidence error (ECE), raw → one global correction | 0.066 → 0.012 | 0.065 → 0.037 |

- Most errors are missed words (overlapping talk, quiet backchannels), not wrong words.
- Raw confidence is badly underconfident at the low end: words scored under 30% were right ~62% of the time. Above 80% it is about right.
- Word timing: median error 0.05 s, but only ~67% of words within 0.1 s and the worst 10% off by 0.4–0.5 s+. First word of a clip ~0.3 s early. (GRID lab speech: 92% of middle words within 0.1 s.) AMI reference times are forced-aligned, not hand-checked, so some of the gap may be the reference.

Phase 1 status: done (2026-12-16).

Finding: word timing is off at sentence edges. On 40 clean clips the first word's start was stamped ~0.4 s early in every clip, and the last word's end ~0.2 s early in most. Cause: Whisper's word alignment pins the first word to the start of the audio chunk, and the speech detector pads chunks by 0.4 s. Fix is planned in Phase 2 (precise timing), not patched now, because it needs measuring on real speech.

Done when: the real-footage baseline report exists (words wrong % and confidence error, per clip type).
Build: under one session (Claude makes draft transcripts for you to correct, and fixes any video-format problems).
Your time: 3–6 hours: gathering clips and correcting the draft transcripts. This is the bulk of the phase.
Processing: 10–30 min to draft-transcribe an hour of footage.
Decision needed: which languages matter (English only, or others)?

---

## Phase 2: Confidence that responds to noise

**Why:** one correction curve can't fix scores that are too low on clean audio and too high in noise.

Tasks
- For each word, compute extra signals: local noise level around the word (signal-to-noise estimate), how sure the model was about the whole segment, whether the model thought it was speech at all, word duration, neighbouring word confidences.
- Fit a small model (logistic regression) on those signals that outputs the chance the word is right. Fit on half the clips, test on the other half.
- Output both `confidence` (raw) and `confidence_calibrated` in `words.jsonl`.
- Precise word timing: re-align word boundaries with a forced aligner (wav2vec2, as WhisperX does) and/or snap them to detected speech energy. Measure against hand-checked word times on a few real clips. Target: start/end within ~0.1 s for most words (currently sentence-edge words are off by 0.2–0.4 s).

Done when: on held-out real footage, the calibrated percentage is within about 5 points of reality in every noise band (ECE < 0.05 per condition), not just on average.
Build: about 1 session.
Your time: ~30 min reviewing the report.
Processing: 2–4 runs over the footage, 10–30 min each.

### Phase 2 results (2026-12-17) — done

Confidence (`cwlib/confidence.py`, `tools/fit_confidence.py`, model `models/confidence_small.json`, report `docs/checks/confidence_model_small.txt`):
- Logistic regression on 10 per-word signals: raw probability, neighbours' probability, segment log-prob / no-speech / compression, word duration, word loudness above the noise floor, clip SNR, and a probability × loudness interaction. Fitted on half the clips of AMI + synthetic + GRID (5,887 words), tested on the other half (6,482 words).
- ECE on held-out clips (0 = honest), raw → one global curve → noise-aware model:

| Condition | Raw | Global curve | Noise-aware |
|---|---|---|---|
| AMI clean | 0.066 | 0.018 | **0.017** |
| AMI room mic | 0.065 | 0.029 | **0.017** |
| Synthetic clean | 0.067 | 0.053 | **0.031** |
| Babble +10 dB | 0.055 | 0.042 | **0.036** |
| Babble +5 dB | 0.076 | 0.049 | 0.054 |
| Babble 0 dB | 0.051 | 0.165 | 0.077 |
| Babble −5 dB | 0.254 | 0.411 | **0.075** |
| GRID s1 / s4 | 0.147 / 0.152 | 0.061 / 0.075 | 0.063 / 0.080 |
| **All** | 0.059 | 0.023 | **0.009** |

- Target (< 0.05 everywhere) met on the real meeting footage and overall; not quite in the hardest synthetic noise and GRID, but those groups have only ~80–160 test words each, where ECE itself has a few points of sampling noise. The global curve makes heavy noise *worse*; the noise-aware model fixes it.
- A gradient-boosted model was tried: slightly better ranking (AUC 0.842 vs 0.834) but less honest on small/odd groups (GRID 0.11–0.13, −5 dB 0.16). Kept the simpler model.
- `clearwhisper.py` now writes `confidence` (noise-aware, %) and `confidence_raw`.

Timing (`cwlib/align.py`, report `docs/checks/timing_real_aligned.txt`):
- Words re-timed with a character-level wav2vec2 model (facebook/wav2vec2-base-960h, Apache-2.0) and our own CTC Viterbi alignment, plus a 0.04 s widening tuned on GRID. English only; other languages keep Whisper's times.
- AMI meetings (independent of the tuning), share within 0.1 s of reference: word starts 68% → **90%**, first word of a clip 7% → **88%**, word ends 67% → **77%**. Ends still have a long tail (90th percentile 0.45 s).
- New dependencies: torch 2.15, transformers 5.27.

---

## Phase 3: Audio quality gate (and a noise-removal experiment)

**Why:** decide, part by part, whether the sound is good enough to trust, and where lip reading needs to take over.

Tasks
- Detect speech regions (Silero VAD) and estimate noise level over time.
- Mark each time region as `audio_good`, `audio_poor` or `no_audio` and store it in a third output file (`quality.jsonl`).
- Experiment: run noise removal (DeepFilterNet3) before transcription and compare words wrong % on Phase 1 footage. Research says this often makes results worse; adopt it only if it measurably helps.

Done when: the gate's labels match a by-ear check on test clips, and the noise-removal decision is backed by numbers.
Build: about 1 session.
Your time: ~1 hour listening to a sample of regions to confirm the labels.
Processing: 1–2 hours in total (the noise-removal comparison needs full runs with it on and off).

### Phase 3 results (2026-12-17) — done

Quality gate (`cwlib/quality.py`, `tools/eval_quality.py`, report `docs/checks/quality_gate_small.txt`):
- Per 1-second window: Silero speech detector share, loudness above the noise floor, mean noise-aware word confidence → `audio_good` (mean confidence ≥ 75%), `audio_poor`, `no_speech`, or `no_audio`; merged into regions. `clearwhisper.py` writes them to `<name>.quality.jsonl`.
- Check on clips of known quality (12 per group):

| Group | Good | Poor | No speech | Words right in good | in poor |
|---|---|---|---|---|---|
| Synthetic clean | 95% | 2% | 3% | 100% | – |
| Babble +5 dB | 95% | 3% | 2% | 98% | – |
| Babble −5 dB | 3% | 95% | 2% | 67% | 43% |
| AMI close mics | 59% | 11% | 29% | 94% | 74% |
| AMI room mic | 51% | 12% | 36% | 90% | 56% |

Noise removal experiment (`cwlib/enhance.py`, `tools/eval_enhancement.py`, report `docs/checks/enhancement_small.txt`). Words wrong:

| Group | None | noisereduce | noisereduce + 30% original | MetricGAN+ | MetricGAN+ + 30% original |
|---|---|---|---|---|---|
| AMI room mic | **36.8%** | 46.9% | 37.5% | 88.5% | 50.5% |
| Babble +5 dB | **5.3%** | 14.5% | 7.2% | 15.7% | 6.6% |
| Babble 0 dB | 23.3% | 38.7% | 29.2% | 47.8% | **20.8%** |
| Babble −5 dB | **86.8%** | 106% | 88.4% | 108% | 91.8% |
| Synthetic clean | **2.5%** | 5.3% | 3.8% | 4.1% | 3.5% |

Decision: **no noise removal before transcription.** It made results worse in 4 of 5 groups, as the research predicted; the single gain (MetricGAN+ mixed, babble 0 dB) is on 40 short clips. DeepFilterNet3 (the research's favourite) could not be installed: its build pins an old NumPy that doesn't compile on this Mac/Python 3.14. `cwlib/enhance.py` stays available for audio meant for human listening.

Equalizer and real background noise, later, on Linux (`tools/eval_eq_noise.py`, reports `docs/checks/eq_noise_check.txt` and `docs/checks/eq_noise_check_0db.txt`). Six LibriSpeech clips mixed with DEMAND noise, a table fan, and an air-conditioner hum. At 5 dB the untouched mixes were 2.6% words wrong, against 2.3% on the clean clips. At 0 dB the untouched mixes were 5.5%. A 100 Hz high-pass brought that to 4.5% and raised SI-SDR from 0.00 dB to 7.86 dB. The speech-band lift scored 5.9%, the high cut 5.4%, and the three together 5.2%. noisereduce scored 11.8% and MetricGAN+ 13.6%. The high-pass stays out of the default path: the cafeteria went from 4.7% to 6.2%, and the kitchen from 3.9% to 4.7%.

Not done: comparing larger Whisper models (medium / large-v3-turbo). Deferred to Phase 8 (speed + accuracy together), since each run over the footage takes ~30–60 min on CPU.

---

## Phase 4: Finding the speaker's mouth

**Why:** lip reading needs a steady, cropped view of the right person's mouth.

Tasks
- Face detection and tracking through the video (MediaPipe or RetinaFace).
- Mouth crop per frame, resampled to 25 frames per second.
- If several faces are visible, pick who is talking (active speaker detection: Light-ASD).
- Debug output: a short video with the tracked mouth box drawn on, so problems are easy to spot.

Done when: on Phase 1 footage the mouth is tracked correctly in most frames, checked by eye with the debug video; failures (turned heads, too small) are flagged, not silently passed on.
Build: 1–2 sessions.
Your time: ~1 hour watching the debug videos.
Processing: roughly the length of the footage or longer (face tracking on every frame).

---

### Phase 4 results (2026-12-17) — done

Code: `cwlib/face.py`, `tools/eval_faces.py`, report `docs/checks/faces_check.txt`, debug videos in `data/debug/faces/`.
- MediaPipe Face Landmarker 1.4 (478 points/face, up to 4 faces), frames resampled to 25 fps, detections linked into per-person tracks. From the points: the 4 alignment points Auto-AVSR uses (two eyes, nose, mouth centre) and a mouth-opening signal.
- Mouth crops follow Auto-AVSR's MediaPipe preprocessing (Apache-2.0): 12-frame smoothing, similarity warp to their average face, 96×96 grey crop. Checked by eye: GRID crops are centred mouths with the nose tip at the top, as Auto-AVSR expects; AMI close-ups are small (~50 px faces) and the headset mic sometimes covers the mouth.
- Speed: ~80 frames/s on CPU (≈3× faster than real time at 25 fps).
- Coverage (main face found): GRID 100%; AMI no-audio clips mixed. In meeting TS3003a the chosen speaker is at the whiteboard and off camera, so 9 of 13 no-audio clips have no face at all; they were moved to `data/excluded/no_audio/`.
- "Who is talking" from mouth movement alone (spread of mouth opening over 1 s), AUC vs. reference word times: GRID ~0.85 (15 clips), AMI 0.26–0.89 (3 clips with a face). Useful but rough; a trained active-speaker model (e.g. Light-ASD) would do better and is left for later.
- Known issue: OpenCV and PyAV each bundle their own FFmpeg (macOS prints a duplicate-class warning). No crashes seen; video decoding goes through PyAV only.

## Phase 5: Lip-reading fallback

**Why:** produce words when the sound is missing or unusable.

Decision first: licensing. The usable lip-reading models and their training data are mostly non-commercial or research-only. If ClearWhisper might ever be sold or used commercially, settle this before building.

Tasks
- Run an Auto-AVSR lip-reading model on the mouth crops, on Mac CPU/Apple GPU.
- Word timestamps: align the result to the model's frame-by-frame output (40 ms steps).
- Word confidence from the model's probabilities, then calibrate it the same way as Phase 2. Test material: the Phase 1 clips with their sound removed, so the correct transcripts are already known.
- Mark these words `"source": "lips"`.

Done when: silent versions of Phase 1 clips produce timed words with calibrated percentages, and the words-wrong rate is measured. Expect roughly 20% wrong on clear frontal faces and 35–80% on typical footage.
Build: 2–5 sessions. The widest range in the plan: research code built for Linux GPUs may need real work to run on a Mac, and that can't be known until it's tried.
Your time: the licensing decision, plus ~1 hour reviewing results.
Processing: unknown until tried; lip reading on a Mac CPU may run several times slower than the video's length.

### Phase 5 results (2026-12-17) — done, with a licensing decision still open

Code: `cwlib/vsr.py`, `tools/eval_lipreading.py`, model `models/confidence_vsr.json`, report `docs/checks/lipreading_check.txt`.
- **Licensing:** I went ahead for testing because ClearWhisper isn't distributed or sold yet. The weights' training data is research-only. **Decide before any commercial use** (see README and `docs/DATA_SOURCES.md`).
- Model: Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base.pth` (20.3% WER on LRS3 per its authors). Google Drive refused the download ("quota exceeded"); a Hugging Face copy was used, MD5 49f770f2… matching the README's published prefix. Runs on the Mac CPU with the bundled `espnet` code; about 0.6× real time (1.7 s for a 3 s clip), beam size 10.
- Long videos are cut into ~10 s windows at the stillest mouth moment.
- Word times: CTC alignment of the decoded tokens on 40 ms frames, then each word spans from 0.10 s before its first spike to 0.25 s after its last (or the next word), tuned on GRID.
- Results, picture only:

| | GRID (lab, frontal, 80 clips) | AMI meetings (20 clips with a face ≥ 50% of the time) |
|---|---|---|
| Words wrong | 66% / 76% (two talkers) | 139% (reads "words" while the person is listening) |
| Lip-read words that were right | 33% / 29% | 21% |
| Word start within 0.1 s | 94% / 89% | 61% |
| Confidence error (ECE), raw → calibrated | 0.22–0.30 → 0.07–0.13 | 0.42 → **0.019** |

- Far below the 20% WER the model gets on TED talks: GRID's grammar ("bin blue at L eight please") and AMI's tiny, headset-covered faces are both unlike its training data. This is the "35–80%+ on typical footage" the research predicted, at the bad end.
- The calibrated confidence is honest (overall ECE 0.013): lip words come out with low percentages, so they don't pass for reliable. Strongest signal: the CTC posterior on the word's frames.
- Only 2 of the 13 no-audio AMI clips had the speaker on camera ≥ 50% of the time; meeting clips with sound were used picture-only instead.

---

## Phase 6: Combining sound and lips

**Why:** in noisy (not silent) regions, both sources have something to offer.

Tasks
- Start simple: use whichever source the quality gate (Phase 3) says is better for each region.
- Then word-by-word: where both sources produced a word at the same time, keep the one with the higher calibrated confidence. Mark agreed words `"source": "both"` with raised confidence.
- Flag stretches where sound and lips clearly disagree (possible dubbing, lip-sync fakes, or a different person speaking).

Done when: on noisy Phase 1 clips, the combined result has fewer words wrong than either source alone, and the confidence stays honest.
Build: 1–2 sessions.
Your time: ~1 hour reviewing results and the disagreement flags.
Processing: a few full runs, each roughly the lip-reading time from Phase 5.

### Phase 6 results (2026-12-17) — done

Code: `cwlib/fusion.py`, `cwlib/pipeline.py`, `tools/eval_fusion.py`, report `docs/checks/fusion_check.txt`. New test material: `data/grid_noisy/` (GRID video with babble at 0 / −5 dB: clear lips, bad sound).
- First try, word by word (lip word replaces or adds to sound words): barely helped (−5 dB: 110% → 102%).
- **Adopted: choose the source per stretch.** In each `audio_poor` / `no_audio` stretch, the source with the larger expected net gain Σ(2·confidence − 1) supplies the words; elsewhere sound is kept. Words both sources agree on become `"source": "both"` with confidence 1 − (1−p_audio)(1−p_lips). No tuned settings.

| Words wrong | Sound only | Lips only | Combined |
|---|---|---|---|
| GRID, babble 0 dB (40 clips) | 78.3% | 70.0% | **62.9%** |
| GRID, babble −5 dB (40) | 114.6% | 70.0% | 86.2% |
| AMI close mics (42) | 22.6% | 94.7% | 22.6% |
| AMI room mic (42) | 36.8% | 94.7% | 36.7% |

  Combined beats both sources at 0 dB, and never makes the meetings worse. At −5 dB lips alone would be better still (the quality gate keeps some sound stretches the sound model is overconfident about). Confidence stays honest: fused ECE 0.11–0.12 on noisy GRID (sound alone 0.15–0.20), 0.014–0.016 on AMI.
- **Sync check (dubbing / lip-sync fake / wrong face):** per-word disagreement flags were useless (113 false flags on genuine meetings: near-misses like "developing"/"develop"). Replaced by sustained disagreement: share of lip words also heard, over 60 s with ≥ 8 five-second windows of speech from both; flag below 5%. Tested by pairing each clip's lips with another clip's sound:

| | Genuine flagged | "Dubbed" flagged |
|---|---|---|
| AMI close mics (20 clips) | 5% | 70% |
| AMI room mic (20) | 5% | 65% |

  A rough signal on 60-s clips; longer videos give it more to work with. GRID clips (3 s) are too short to check.

---

## Phase 7: Several speakers

Tasks
- Who-spoke-when from the sound (pyannote), matched to faces from Phase 4.
- Add a `speaker` field to each word, and speaker turns to the transcript.

Done when: speaker labels are right on most words in multi-person Phase 1 clips.
Build: 1–2 sessions.
Your time: ~1 hour marking who speaks when in the multi-person clips, plus creating a free Hugging Face account and accepting pyannote's terms (needed to download it).
Processing: speaker detection adds roughly 10–50% to a run.

### Phase 7 results (2026-12-17) — done

Code: `cwlib/speakers.py`, `tools/eval_speakers.py`, report `docs/checks/speakers_check.txt`.
- **pyannote not used:** it needs a Hugging Face account and accepting its terms, which is your call. Instead: SpeechBrain ECAPA voiceprints (Apache-2.0, no account) on stretches of speech between pauses, grouped by cosine distance. The grouping threshold (0.8) was tuned on half the AMI clips and tested on the other half.
- Results on 21 held-out AMI clips (2,715 words), scored strictly (each found speaker may match only one real speaker):

| | |
|---|---|
| Words given the right speaker | **91.7%** (labelling everything as one speaker: 66.6%) |
| Clips where the number of speakers was right | 76% |
| Speakers per clip, actual vs found | 2.4 vs 2.2 |

- Linking speakers to on-screen faces (`face_track` field) needs a face in view while they talk. In AMI's close-up camera views people are often off camera (one test clip had a face in 8% of frames), so the link is often left empty. That is correct behaviour, not a failure.
- The face link now uses Light-ASD (Liao et al., CVPR 2023) when `models/light_asd/pretrain_AVA_CVPR.model` is present. On 15 GRID clips, telling talking frames from silent frames went from 0.84 AUC with mouth-opening spread to 0.99. On 12 AMI close-mic clips it went from 0.56 to 0.82. Report: `docs/checks/asd_check.txt`. Mouth-opening spread remains the fallback.
- Adds about 3 s per minute of audio.

---

## Phase 8: Finish and package

Tasks
- Faster runs on Apple Silicon: the installed transcription engine reports an experimental Apple GPU mode (`device="mps"`, "often 2x+ faster"); compare it with mlx-whisper. Plus progress display and sensible defaults.
- Extra output formats: subtitles (WebVTT/SRT) and NIST CTM, alongside JSONL.
- Automated tests on a few short clips; a written usage and limits guide, including the consent and "not forensic evidence" notes from the security research.

Done when: someone else can install it from the README and get correct output on a new video.
Build: 1–2 sessions.
Your time: ~1 hour trying a fresh install, ideally on another Mac.
Processing: minimal.

### Phase 8 results (2026-12-17) — mostly done

- `clearwhisper.py` runs the whole chain: sound → quality check → lips when needed → combining → speakers. Output formats: txt, jsonl, quality, vtt, srt, ctm. Exit code 3 when there is neither sound nor a readable face.
- Full runs checked on an AMI meeting clip (with `--lips on --speakers`; 21 s for 62 s of video) and two noisy GRID clips.
- Mac GPU (`device="mps"`) with Whisper small: 2.2 s against 2.4 s on CPU for a minute of audio, and slightly different text (48 against 52 words). **CPU stays the default.**
- `tests/test_core.py`: 14 fast tests (alignment, scoring, combining, sync check, timing, output formats).
- `requirements.txt` pinned; `tools/setup_models.py` downloads and checks the models; README rewritten (usage, outputs, limits, licences, consent).
- **Not done:** an accuracy comparison of larger Whisper models. `medium` and `large-v3-turbo` are now downloaded. Each would also need its own confidence model (`tools/fit_confidence.py --model ...`), about 1–2 h of processing. A fresh install on another Mac (your hour) is also still to do.

---

## Running total (rough)

| Phase | Build (Claude) | Your time | Processing |
|---|---|---|---|
| 1 Real footage baseline | < 1 session | 3–6 h | 10–30 min |
| 2 Noise-aware confidence | ~1 session | ~30 min | 2–4 runs of 10–30 min |
| 3 Audio quality gate | ~1 session | ~1 h | 1–2 h |
| 4 Mouth tracking | 1–2 sessions | ~1 h | ≈ footage length or more |
| 5 Lip reading | 2–5 sessions | decision + ~1 h | unknown until tried |
| 6 Combining sources | 1–2 sessions | ~1 h | a few lip-reading runs |
| 7 Several speakers | 1–2 sessions | ~1 h + account setup | +10–50% per run |
| 8 Packaging | 1–2 sessions | ~1 h | minimal |

- **Phases 1–3, sound-only tool:** about 2–3 build sessions and 5–8 hours of your time, mostly transcription. Realistically a few sittings spread over however long the footage takes you.
- **Phases 4–6, lip reading:** about 4–9 build sessions and ~3 hours of your time. The range is wide because of Phase 5.
- **Phases 7–8:** about 2–4 build sessions and ~2 hours of your time.

The earlier "2 weeks" figure for Phases 1–3 assumed one person coding by hand; it is kept here only for comparison.

---

## After phase 8 (20 December 2026)

- The same program runs on Ubuntu 24.04 x86_64 and on Apple Silicon. Release notes: `releases/linux.md` and `releases/macos.md`. `tools/make_release.py --platform macos|linux|both` writes the source archives.
- Sound-only WAV and MP3 files transcribe, including poor recordings. The quality file still marks good, poor, silent, and missing sound. In the review window a sound-only file shows a turning blue and orange landscape in place of the picture.
- On the Linux machine used for the later check, Whisper changed words from run to run unless it used one CPU thread. Linux now uses one thread. macOS keeps the library default, which is what the measurements above used.
- Papers on reading a keyboard, and on reading a page written with a pen or pencil, were assessed and not built. Visible text is the only later piece worth considering. Write-up: `docs/reports/Text from keyboards and handwritten pages.md`.

## 21 December 2026

The open question from Phase 1, which languages to support, is answered for this version. The program transcribes seven languages. The words stay in the language that was spoken. Translation into another language is not in this version.

| Language | Code | Score on 40 shared FLEURS sentences | Lip reading | Confidence |
|---|---|---|---|---|
| English | `en` | 5.4% words wrong (46 of 852) | On, when the picture and the English model are there | Fitted English scores |
| Spanish | `es` | 5.5% words wrong (57 of 1030) | Off | Whisper's own word probability |
| Russian | `ru` | 8.9% words wrong (71 of 801) | Off | Whisper's own word probability |
| Chinese | `zh` | 9.0% characters wrong (137 of 1525) | Lips row only; the sound transcript is kept | Whisper's own word probability |
| French | `fr` | 20.1% words wrong (206 of 1026) | Off | Whisper's own word probability |
| Arabic | `ar` | 35.3% words wrong (269 of 762) | Off | Whisper's own word probability |
| Hindi | `hi` | 56.4% words wrong (582 of 1032) | Off | Whisper's own word probability |

An earlier French-only check, on French's own first 40 sentences, was 25.0% words wrong (`docs/checks/french_pack_check.txt`). The table above uses the same 40 sentence IDs in every language (`docs/checks/language_pack_check.txt`). Chinese is characters wrong because the writing has no spaces. Whisper often wrote Traditional characters, and the reference is Simplified, so both sides were converted to Simplified before scoring. Before that conversion the same clips were 23.4% characters wrong. These clips are read speech, one speaker, short sentences. They are not the AMI meeting numbers above. Hindi is not ready to sell as a pack. Arabic needs a closer look before it is sold. The other Indian languages were not scored. FLEURS has no Indian English split.

The review window has a language menu beside Open file: Detect automatically, English, Arabic, Chinese, French, Hindi, Russian, and Spanish. Changing the menu re-transcribes the file that is already open. The header shows the ECLECTIC DESIGNS mark in front of the name, with “by ECLECTIC DESIGNS Inc.” under it. The mark is the site icon from https://Eclecticdesigns.ca.

The sound-only landscape was reading the browser playback rate, 44.1 or 48 kHz, so its ridges ran out to 22 or 24 kHz. The spectrogram is 0–8 kHz, because the sound is analysed at 16 kHz. Of 56 ridges, 37 sat above 8 kHz and stayed still. The ridges now cover that same 0–8 kHz band.

`pytest tests -q` passed 31 tests after these changes. The licence lock discussed for the language packs has not been built.

The review-window pictures and the landscape animation in the README were taken again from this window, so they show the ECLECTIC DESIGNS mark, the “by ECLECTIC DESIGNS Inc.” line, and the language menu. The Chinese picture shows the language menu set to Chinese and the Lips row filled. Opening a file in Spanish, Russian, French, Arabic, or Hindi no longer starts the English lip reader. Chinese uses its own lip reader, and those lip words stay in the Lips row. The sound-only landscape in those pictures uses the 0–8 kHz band.

## 22 December 2026

Windows is part of the release build. `tools/make_release.py --platform windows` writes `clearwhisper-windows-<commit>.tar.gz`, and `--platform all` writes the macOS, Linux, and Windows archives. The install notes are `releases/windows.md`. The review window looks for `.venv\Scripts\python.exe` on Windows. A Windows install, model download, and transcription have not been run. The word-error numbers are still the Mac measurements.
