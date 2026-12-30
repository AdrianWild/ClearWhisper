# Papers

This file lists the research behind ClearWhisper. The README carries the same three groups, written so the project can be read without opening the notes. The later ratings are in `docs/notes/research/face_to_text_papers.md` and `docs/notes/research/speech_papers_ratings.md`. Footage and weight files are in `docs/FOOTAGE.md`.

## In the program

| Paper or release | What ClearWhisper uses |
|---|---|
| Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, 2022. [arXiv 2212.04356](https://arxiv.org/abs/2212.04356). | Whisper, through faster-whisper. Word times start as Whisper's alignment. |
| Bain, Huh, Han, and Zisserman, *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*, Interspeech 2023. [arXiv 2303.00747](https://arxiv.org/abs/2303.00747). | English words are re-timed with wav2vec2 CTC forced alignment. The Viterbi step is implemented here, following WhisperX and the torchaudio forced-alignment tutorial. |
| Baevski, Zhou, Mohamed, and Auli, *wav2vec 2.0*, NeurIPS 2020. [arXiv 2006.11477](https://arxiv.org/abs/2006.11477). Checkpoint `facebook/wav2vec2-base-960h`. | The aligner. |
| Silero VAD, bundled with faster-whisper. | Speech detection inside Whisper, and the speech share in the quality gate. |
| Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, and Pantic, *Auto-AVSR*, ICASSP 2023. [arXiv 2303.14307](https://arxiv.org/abs/2303.14307). | The lip reader: 25 fps mouth crop, mean-face alignment, 40 ms CTC frames. Code is Apache-2.0. The weights inherit research-only training-data terms. See `docs/FOOTAGE.md`. |
| Desplanques, Thienpondt, and Demuynck, *ECAPA-TDNN*, Interspeech 2020. [arXiv 2005.07143](https://arxiv.org/abs/2005.07143). SpeechBrain `spkrec-ecapa-voxceleb`. | Speaker labels. pyannote was the first plan and was not used, because it needs a Hugging Face account and accepted terms. |
| Platt, *Probabilistic Outputs for Support Vector Machines*, 1999. | The early confidence correction. What shipped is a 10-feature logistic model fitted on AMI, GRID, and synthetic clips (`models/confidence_small.json`, `models/confidence_vsr.json`). |
| Carletta et al., *The AMI Meeting Corpus*, MLMI 2005. Cooke, Barker, Cunningham, and Shao, JASA 2006. IEEE 1969 Harvard sentences. | The test sets. The clips themselves are not in this repository. |
| Graves et al., *Connectionist Temporal Classification*, ICML 2006. | The alignment algorithm. The code follows the torchaudio tutorial rather than a separate CTC library. |
| Hu and Ramanan, *Finding Tiny Faces*, CVPR 2017, with Cheng et al., ACCV 2018, and Kumar et al., [arXiv 1907.13255](https://arxiv.org/abs/1907.13255). | Why the review window crops a region instead of upscaling a small face. Write-up: `docs/reports/Upscaling faces before lip reading.md`. |
| Liao et al., *A Light Weight Model for Active Speaker Detection*, CVPR 2023. | With `--speakers`, the face linked to a voice. On 15 GRID clips the talking/silent AUC rose from 0.84 to 0.99. On 12 AMI close-mic clips it rose from 0.56 to 0.82. Report: `docs/checks/asd_check.txt`. The mouth-opening rule remains the fallback when the weights are absent. |
| Gao and Grauman, *VisualVoice*, CVPR 2021. [arXiv 2101.03149](https://arxiv.org/abs/2101.03149). | `--separate` keeps the on-screen face's voice before Whisper. On 8 GRID mixtures, word error fell from 0.62 to 0.35. Off by default: on 4 AMI room-mic clips the full-meeting error went from 0.53 to 0.56, because those transcripts include other speakers. Weights are CC BY-NC. Report: `docs/checks/separation_check.txt`. Looking to Listen has no official weights. |

No open lip-reading repository that was found supplies per-word timestamps or a calibrated confidence. Both of those were written here and fitted on this project's clips.

## Read, and still usable

These were part of the design reading. They are not in the program. Each one is a real next step, with the limit that kept it out.

**Noisy speech, instead of a lip-reading fallback.** Shi, Hsu, and Mohamed, noise-robust AV-HuBERT, Interspeech 2022, [arXiv 2201.01763](https://arxiv.org/abs/2201.01763), and Whisper-Flamingo, Interspeech 2024, [arXiv 2406.10082](https://arxiv.org/abs/2406.10082). On clean speech the papers show almost no gain from video. At 0 dB babble they show a large one. mWhisper-Flamingo, [arXiv 2502.01547](https://arxiv.org/abs/2502.01547), trains one model so a missing stream degrades instead of failing. ClearWhisper's own GRID-plus-babble test only partly reproduced the published gain, and at −5 dB lips alone beat the stretch-level fusion. A joint model is the piece that could change that. It needs a GPU-class machine and does not emit timestamps or a calibrated confidence by itself.

**Pull one voice out of a mixture before transcribing.** Ephrat et al., *Looking to Listen at the Cocktail Party*, SIGGRAPH 2018, [arXiv 1804.03619](https://arxiv.org/abs/1804.03619). No official code or weights were released. VisualVoice, the later separator that does have weights, is in the program as `--separate`.

**Word voting.** Fiscus, *ROVER*, ASRU 1997, plus IBM stream-confidence estimation and Zeiler et al., ICASSP 2016. The design note lists voting as a later option. What shipped is one source per quality stretch. Whisper and the lip reader now keep alternate words. On 18 clips, 40 of 269 wrong words had the right word in those alternates (`docs/checks/nbest_check.txt`). Voting between them has not been fitted.

**Fill a gap from the sentence.** The write-up is `docs/reports/Sentence context for missing words.md`. The sentence corrector is not built. Whisper and the lip reader now keep alternate words (`docs/checks/nbest_check.txt`). On 18 clips, 15% of the wrong words had the right word in those alternates. A suggestion is stored only when a word's confidence is below 0.70 and the sound alternates and the lip words agree on one other word. That happened 3 times in 18 clips, too few to fit a confidence model (`docs/checks/nbest_choice.txt`). The transcript word is left as it was. The usable designs, in order:

- HyPoradise, [arXiv 2309.15701](https://arxiv.org/abs/2309.15701). Keep the N-best list. A reranker of the whole hypothesis barely helps. The correct token is often in the second hypothesis.
- LipGER, [arXiv 2406.04432](https://arxiv.org/abs/2406.04432). A corrector that also sees the mouth. Text-only correction can make a good transcript worse. Visual conditioning removed that regression in the paper.
- Read My Lips, [arXiv 2611.33117](https://arxiv.org/abs/2611.33117). The closest published system to this project. It recovered silenced spans more often than Auto-AVSR alone, and the language model hurt when the audio was only noisy. Context does not recover names, numbers, or unexpected words.
- Naderi et al., Interspeech 2024, [arXiv 2407.21414](https://arxiv.org/abs/2407.21414). Send a sentence to a corrector only when a word's confidence is low. On a strong Whisper model, correcting everything made the transcript worse.

Any of these has to keep the original word and its confidence, tag the replacement as context-filled, and fit a separate calibrator. No paper in the notes re-calibrates per-word confidence after an LLM rewrite.

**A larger Whisper.** `medium` and `large-v3` are supported by the command line. Confidence models exist only for `small`. Using a larger model means fitting a new `models/confidence_<size>.json` on the same clips. That is a small project, and it does not need a new architecture.

**pyannote speaker diarisation.** Stronger overlap handling than the ECAPA clustering used here. It needs a Hugging Face account and accepted model terms. Worth it for meetings where two people talk at once. It does not replace the face link.

**Text that is visible in the picture.** Read on 20 December 2026. None of this is in the program. The usable case is text already on screen: a slide, a sign, a typed page, or a handwritten page held up to the camera. The write-up is `docs/reports/Text from keyboards and handwritten pages.md`.

- TrOCR, Li et al., AAAI 2023, [arXiv 2109.10282](https://arxiv.org/abs/2109.10282). Case-sensitive character error on scanned IAM lines: 4.22% small, 3.42% base, 2.89% large. Those scores are clean line crops.
- GNHK, Lee, Chung, and Lee, ICDAR 2021. Camera photos of English handwriting. On already-cropped words, 86.1% character accuracy and 50.2% whole-word accuracy.
- ICDAR 2021 Scene Video Text Spotting, [arXiv 2107.11919](https://arxiv.org/abs/2107.11919). Finding text in a frame can exceed 0.8 F-score. Tracking and reading it through the clip mostly stays below 0.55.
- PaddleOCR PP-OCRv5 mobile recogniser. Listed line accuracy 85.25%, model size 7.5 MB. Printed text only.

If this is built, the words belong on their own Text row, timed to the frames where the text is visible. They should not be folded into the spoken transcript. Pencil was not scored separately from pen in the papers found here. A faint, small, or blurred page should be marked unread.

**Speech with music playing.** Read on 21 December 2026. Reference cancellation is in the program when a second file is supplied: the song or playback capture, or a same-time recording of background or atmosphere noise. A separator that works from the mixture alone is not in the program. The earlier noise checks used babble, the AMI room microphone, DEMAND noise, a fan, and a hum.

- Ichikawa and Nishimura, Interspeech 2005, [doi 10.21437/Interspeech.2005-734](https://doi.org/10.21437/Interspeech.2005-734). The car radio or CD supplies the reference. On the digit task, word error with music was 9.8% after spectral subtraction, 2.4% after a conventional echo canceller, and 1.2% with their method. Without music it was 0.8%.
- Pichevar, Wung, Giacobello, and Atkins, 2014, [arXiv 1405.1379](https://arxiv.org/abs/1405.1379). A music playback device cancels its own output from the microphone. Phone accuracy on noisy TIMIT was 10.1% unigram and 15.7% bigram with no front end. With the front end, music-noise phone accuracy was 22.2% and 36.3%. Real four-word commands at −35 to −30 dB speech-to-music scored 70% to 80%.
- Woo, Mimura, Yoshii, and Kawahara, 2020, [arXiv 2008.12048](https://arxiv.org/abs/2008.12048). Speech is separated from background music when only the mixture is present. On Japanese animation speech mixed with music, a clean recognizer scored 73.0% word error, a recognizer trained on the mixtures scored 22.2%, and joint separation plus recognition scored 15.5%.
- Bai et al., JRSV, 2024, [arXiv 2404.11275](https://arxiv.org/abs/2404.11275). Speech and singing are separated from background music, then recognized. Against the best cascade system, character error fell by 41% for speech and 57% for singing.

Canceling a song needs the playback signal. A downloaded copy of the same song is a different waveform after the room, the delay, and the volume. The review window asks for that second file under Advanced. The command line takes `--reference`. On one synthetic clip, scored three times, an equal-level music mix was 1 of 21 words wrong and the cancelled sound was 0 of 21. A same-time background-noise mix was 2, 2, and 1 of 21, and the cancelled sound was 0 of 21. A song that was not in the recording, and a background-noise recording from another run, were left unused. Summary: `docs/checks/reference_cancel_check.txt`. A separator that works from the mixture alone still needs a word-error test on these clips, because the earlier denoising runs raised Whisper's word error.

## Checked, and left out

- Denoising before Whisper. Fu et al., *MetricGAN+*, Interspeech 2021, was run. DeepFilterNet, [arXiv 2110.05588](https://arxiv.org/abs/2110.05588) and [arXiv 2305.08227](https://arxiv.org/abs/2305.08227), would not build on the development Mac. A December 2025 study, [arXiv 2512.17562](https://arxiv.org/abs/2512.17562), predicted that enhancement would raise word error. The local MetricGAN+ and noisereduce runs did. Enhancement stays off for transcription.
- A single global confidence curve. Whisper's probabilities get worse as noise increases, [arXiv 2509.07195](https://arxiv.org/abs/2509.07195). One Platt curve was not enough. The shipped model uses clip loudness and speech share as extra features. Laptev and Ginsburg, [arXiv 2212.08703](https://arxiv.org/abs/2212.08703), and *Adopting Whisper for Confidence Estimation*, [arXiv 2502.13446](https://arxiv.org/abs/2502.13446), were the alternatives not built.
- Face upscalers. A local test and the tiny-face papers above. Cropping the head works. Enlarging a small face does not.
- Lip-to-speech, then transcribe the synthetic audio. LipVoicer, [arXiv 2306.03258](https://arxiv.org/abs/2306.03258), transcribed worse than the lip reader it was built on. When the sound is absent, read the lips to text.
- LLM lip-reading decoders (VSP-LLM, Llama-AVSR, FLARE, USR). The notes put their in-the-wild word error around 34–80%, and the gains over a strong Conformer were mostly lexical. Too large for the machine this was built on, and not better than Auto-AVSR on ordinary footage.
- Text-only LLM correction of meetings, dialects, and languages other than English. On AMI-like speech it tidies repetitions and changes words. On Cantonese, Hindi, and accented English the cited correctors often raised the error. Do not add a general "clean up the transcript" pass.
- Recovering typed or written words when the text is not in the recording. Zhang et al., ACSAC 2019, [doi 10.1145/3359789.3359816](https://doi.org/10.1145/3359789.3359816), read keystrokes from close keyboard sound: 7.41% character error for a known typist and 15.41% for an unknown typist. Yang et al., USENIX Security 2023, read keystrokes from a camera on the hands: 6.0% word error at about 0.8 m, and 20.7% mean word error across 16 people. WordRecorder, IEEE INFOCOM 2018, read words from pen sound with a smartwatch on the writing wrist: 81% word accuracy for a trained writer. Pentelligence, CHI 2018, [doi 10.1145/3173574.3173705](https://doi.org/10.1145/3173574.3173705), needs a special pen. Kamkar's DEF CON 32 laser microphone into Keytap3, and GAZEploit, CCS 2024, [doi 10.1145/3658644.3690285](https://doi.org/10.1145/3658644.3690285), need a laser or a VR avatar. ClearWhisper's recordings are speech and faces. Write-up: `docs/reports/Text from keyboards and handwritten pages.md`.

## Face-to-text papers read on 29 December 2026

The write-up is `docs/notes/research/face_to_text_papers.md`. The papers read cover pose-invariant word lip reading, cross-modal distillation, sentence lip reading, audiovisual fusion, Mandarin lip reading, and the Romanian, Bengali, and Tibetan word sets. None of those models has been run on the ClearWhisper clips. The published LRS2 visual word errors that can be compared are 48.86%, 51.3%, and 67.2%. A 35.4% LRS2 claim in Fenghour et al. has no public weights and was not reproduced. The TASLP 2020 Mandarin paper was read from the full text on 30 December 2026. It predicts visual features from audio. The Tibetan dataset paper is still not assessed from the full text.

## Lip, translation, and enhancement papers saved on 30 December 2026

The ratings are in `docs/notes/research/speech_papers_ratings.md`. None of those models has been run on the ClearWhisper clips. The best sentence lip-reading number in that batch is 40.1% word error on LRS2, which does not beat the lip reader already in use.

## Upscaling and sentence-context papers read on 30 December 2026

Sixteen upscaling and face-restoration papers are rated in `docs/notes/research/upscaling_papers.md`. None measures lip-reading word error. Eight report picture quality only. Eight measure face detection, recognition, identity, or landmarks after enlargement or restoration. Nothing in that batch is a reason to enlarge a face before lip reading.

Twenty-one sentence-context papers are rated in `docs/notes/research/sentence_context_papers.md`. The one high rating is the noisy lip-reading comparison already noted above, read again from the full text. The language-model papers can lower error on their own sets. They do not keep the original word or its confidence. Context still should not rewrite a word by default.

## Why the output is not forensic evidence

Agarwal, Farid, Fried, and Agrawala, *Detecting Deep-Fake Videos from Phoneme-Viseme Mismatches*, CVPRW 2020, and Boháček and Farid, *Lost in Translation*, CVPRW 2024, are why sound-versus-lips disagreement is reported. The check that shipped is a 60-second agreement score, because per-word flags were too noisy on AMI. *Adversarial Attacks Against LipNet*, IEEE SPW 2020, is why the README says the transcript can be fooled on purpose.
