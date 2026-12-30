# Speech Papers ratings, 30 December 2026

Sixty papers are rated here. Fifty-nine are in the table below. The other is Su, Liu, Wang, and Yang, *Cross-Domain Deep Visual Feature Generation for Mandarin Audio-Visual Speech Recognition*, TASLP 2020. The full text of that paper was read on 30 December 2026, and the rating stays Low. *Investigations on the Optimal Estimation of Speech Envelopes for the Two-Stage Speech Enhancement* was also read, and it is listed under papers not in the set. The Tibetan lip-reading dataset paper, DOI 10.1109/ICICSP50920.2020.9231973, was not assessed from the full text.

Scores below are the papers' own numbers. None of these models has been run on the ClearWhisper clips. A rating is the value of the paper to this tool: writing a transcript from sound, lips, or both.

- **High** means a sentence result on an open lip-reading or audio-visual set that is worth comparing with the lip reader already in use.
- **Medium** means a useful method, language, or translation result that is not ready to replace a current model.
- **Low** means the paper does not change the transcript. That includes speech enhancement scored only by listening quality, special sensors, closed word lists, and reviews.

ClearWhisper already leaves denoising off for transcription, because the local MetricGAN+ and noise-reduction runs raised Whisper's word error. A higher PESQ score does not change that.

## What is worth keeping

The strongest sentence lip-reading result in this batch is Li, Gao, Zhu, and others, *Improving Speech Recognition Performance in Noisy Environments by Enhancing Lip Reading Accuracy*. On LRS2 the visual-only model is 40.1% word error. The same paper's audio-visual model is 2.8% on clean LRS2, the same as its baseline, and 22.4% at 0 dB babble. Auto-AVSR, already used here, is the lip reader to beat. This paper does not beat it, and no weights were checked. Rating: high, as a comparison, not as a replacement.

The viseme paper reports 9.9% word error on LRS2 when the visemes are already 100% correct, and 20.4% word error when the visemes come from the classifier in the earlier study. That is a decoder test, not a lip reader. Rating: medium.

The ICU lip reader reports 6.3% word error on a closed clinical sentence set. GRID in the same paper is 4.6%. Those scores do not transfer to ordinary footage. Rating: medium.

SEAMLESSM4T translates speech and text for up to about 100 languages. ClearWhisper already writes an English line with NLLB. The models are public for non-commercial use. Rating: medium.

The Tibetan-Chinese speech-to-speech paper reports BLEU 26.46. It translates Tibetan speech. It does not read lips. Rating: medium.

## Papers in the set

| Paper | What it does | Published result | Value |
|---|---|---|---|
| Liu and others, wearable lip language interface, Science Advances 2024 | Lip sentences from wearable motion sensors, not a camera | 92.0% accuracy on 93 English sentences, 7 people | Low. ClearWhisper reads a camera mouth crop. |
| Li and others, facial feature and lip movement speech separation, Sensors 2023 | Separates a speaker with face and lip video | About 4 dB SDR gain | Medium. Useful only when two voices overlap and a face is visible. Not run here. |
| Zeng and others, feature integration network for multi-channel enhancement, Sensors 2024 | Multi-microphone denoising | SPA-DNS PESQ 3.62, STOI 0.965 | Low. Needs several microphones. No word-error score. |
| Hierarchical VAD and speech enhancement, 2014 | Voice activity detection plus a Wiener filter | VAD accuracy 75.3% average | Low. |
| Hybrid speech enhancement for voice assistance, Sensors 2021 | Denoising before a medical speech recognizer | Reports a lower word error after enhancement | Low. The recognizer is not Whisper, and local denoising raised Whisper error. |
| Phoneme-scale assessment of multichannel enhancement, Trends in Hearing 2024 | Compares FasNet, MVDR, and Tango by phoneme | Plosives suffer more than nasals | Low. Evaluation paper. No model to run. |
| A priori SNR and noise estimation, 2016 | Classical single-channel enhancement | Segmental SNR and composite quality | Low. |
| Dual-microphone enhancement with a bone-conduction sensor, Sensors 2020 | Wearable two-mic plus bone sensor | PESQ and STOI | Low. Needs that hardware. |
| Dual-microphone sidelobe canceller with bone conduction, Sensors 2021 | Same hardware family | PESQ and STOI | Low. |
| Laser speckle speech reconstruction, Sensors 2023 | Rebuilds speech from laser images of a vibrating object | Sine-wave reconstruction accuracy | Low. Not a camera or a microphone recording. |
| Adaptive Wiener filter with a fuzzy wavelet network, 2022 | Classical denoising | Small SDR and STOI gains | Low. |
| Viseme-to-word conversion for lipreading, Sensors 2021 | Turns visemes into LRS2 and LRS3 words | LRS2 word error 9.9% when visemes are perfect; 20.4% and word accuracy 79.6% from the earlier viseme classifier | Medium. The hard step, reading visemes from the mouth, is assumed solved. |
| Biomimetic target speech enhancement, Biomimetics 2026 | Separates one talker from competing speech | Mean SIR gain 1.67 dB | Low. Listening score only. |
| Audio-visual speech and gesture recognition, Sensors 2023 | One LRW word from sound and lips, plus gestures | LRW audio-visual accuracy 98.76% | Low. Word classifier, not a sentence. |
| Causal speech enhancement with a weighted loss, PLOS One 2023 | Single-channel denoising | STOI and PESQ gains | Low. |
| C-EMDNet speech enhancement, Sensors 2026 | Denoising after mode decomposition | VoiceBank-DEMAND PESQ and SI-SDR | Low. |
| CGA-MGAN speech enhancement, Entropy 2023 | Metric GAN denoising | PESQ 3.47, STOI 0.96 | Low. Same family as MetricGAN+, already tested. |
| CNN multi-channel enhancement with wavelets, PeerJ 2024 | Multi-channel denoising | PESQ on TIMIT noise | Low. |
| CST complex sparse transformer, Sensors 2023 | Low-SNR denoising | PESQ and STOI from −15 dB to 0 dB | Low. |
| Deep causal enhancement and recognition, PLOS One 2023 | LSTM denoising, then recognition | Average word error 15.13% in noise | Low. Not Whisper, and not tested on these clips. |
| Fiber acoustic sensor enhancement, Sensors 2023 | Denoising for a fiber-optic sensor | PESQ 3.148 | Low. Special sensor. |
| Real-time enhancement and dereverberation, Sensors 2025 | Extends DeepFilterNet for late reverb | Two-step dereverb raises the paper's PESQ ratio | Medium. DeepFilterNet is already known here. Enhancement stays off for transcription. |
| End-to-end waveform enhancement, Sensors 2022 | Compact waveform denoisers | PESQ and STOI | Low. |
| Joint enhancement and recognition, Scientific Reports 2025 | Trains denoising with a recognizer | Joint training cuts character error from 32.99% to 13.52%; noisy AISHELL-1 stays above 50% | Low. Not Whisper. |
| Lip-reading cloud speech architecture, Sensors 2022 | Adds lip reading to cloud command APIs | Average API accuracy up 14.42% on voice commands | Low. Closed commands. |
| Multi-view sentence lipreading, Sensors 2022 | OuluVS2 phrases at 0, 30, 45, and 60 degrees | Reports character accuracy on a 10-phrase set | Medium. Pose matters, but the set is 10 phrases. |
| Mixed networks for reverberant enhancement, Biomimetics 2020 | Dereverberation | PESQ | Low. |
| Transfer learning in denoising autoencoders, 2020 | Faster training of a denoiser | PESQ changes of a few hundredths | Low. |
| FAV-DenoiseNet, Sensors 2026 | Audio-visual denoising | VoxCeleb2 PESQ 2.805; GRID PESQ 3.157 | Low for transcription. Listening only. |
| Online multi-microphone covariance estimation, Sensors 2023 | Multi-mic enhancement | Small PESQ and SI-SDR gains | Low. |
| Dual-path amplitude and complex enhancement, Entropy 2023 | Single-channel denoising | PESQ and MOS | Low. |
| Lip reading accuracy for noisy recognition, Sensors 2023 | LRS2 lip reading and audio-visual fusion | Visual 40.1% word error; audio-visual 2.8% clean and 22.4% at 0 dB | High as a comparison. Not better than the lip reader already in use. |
| FA-GAN lip-to-speech, Scientific Reports 2024 | Turns lips into speech, then scores that speech | CN-CVS word error 43.19%; GRID word error 12.67% | Low. Lip-to-speech then ASR is worse than reading lips to text. |
| Event-camera isolated sounds, Frontiers 2023 | 15 Japanese sounds from an event camera | Best event accuracy 0.528 at 60 fps; fusion 0.532 | Low. Needs an event camera. |
| SEAMLESSM4T, Nature 2025 | Speech and text translation | Up to 8% higher BLEU on speech-to-text than the cascaded systems it compares | Medium. Non-commercial. ClearWhisper already uses NLLB for the English line. |
| Relative dynamic features for word lipreading, Sensors 2022 | One word | LRW 88.52%; LRW-1000 58.17% | Low. Word classifier. |
| ALSOS lip reading, Journal of Imaging 2021 | One word | LRW 87.01% | Low. Word classifier. |
| Urdu alphabet lip reading, Scientific Reports 2026 | Urdu letters | 81.97% on unseen data | Low. Letters, not sentences. |
| Multiple CNN sentence lipreading, Sensors 2022 | GRID sentences | Unseen-speaker GRID word error 5.059% | Low. GRID is a closed laboratory grammar. |
| Mixed time and frequency GAN enhancement, Scientific Reports 2024 | Single-channel denoising | PESQ | Low. |
| Model-informed dereverberation, Sensors 2026 | Room-aware dereverb | SNR +6.4 dB, PESQ +1.2, STOI +0.13 | Low. No word-error score. |
| Multichannel enhancement for recognition, PeerJ review | Literature review | No new model | Low. |
| Audio-visual recognition in the wild, Sensors 2023 | LRS2 and LRS3 | LRS2 visual 55.0% word error; clean audio-visual 7.1%; noisy audio-visual 23.7% | Medium. Sentence audio-visual, but weaker than current models. |
| Noise-robust audio-visual aquarium commands, Sensors 2022 | Closed commands for a virtual aquarium | Command scores near 1.0 on its own word lists | Low. |
| Pre-image iterations for enhancement, 2015 | Kernel PCA denoising | PESQ | Low. |
| Dual-channel postfilter, Sensors 2024 | Two-mic postfilter | PESQ and segmental SNR | Low. |
| Sixty years of monaural enhancement, Trends in Hearing 2023 | Review | No new model | Low. Useful background only. |
| Dual-microphone localization and enhancement, Sensors 2022 | Two-mic location and separation | PESQ | Low. |
| Autoencoder enhancement for remote Arabic recognition, 2020 | Denoising before an HMM Arabic recognizer | Accuracy gain about 3.17 points | Low. Not Whisper. |
| Multiple propagation through one network, Sensors 2022 | Runs a denoiser more than once | Extra SI-SDR and STOI | Low. |
| CGAN with channel attention, PLOS One 2026 | Waveform denoising | VoiceBank PESQ 3.018, STOI 0.954 | Low. |
| Mobile dual-mic enhancement, Sensors 2018 | Phone noise cancel | PESQ 3.78 in its test | Low. |
| LSTM features and adaptive Wiener filter, 2022 | Classical denoising | PESQ 2.17 at 0 dB | Low. |
| Spiking enhancement networks, Frontiers 2025 | Denoising on spiking hardware | STOI comparable to the ordinary networks | Low. |
| Throat and acoustic paired speech, Scientific Data 2026 | Korean throat-mic dataset | Throat mic alone: 92.2% word error; acoustic mic: 35.3% | Low. ClearWhisper does not use a throat mic. The set is public. |
| Tibetan-Chinese speech-to-speech, Scientific Reports 2025 | Translates Tibetan speech to Chinese speech | BLEU 26.46, MOS 3.28 | Medium. Translation, not lip reading. |
| Joint enhancement and intent classification, Sensors 2022 | Denoising plus command intent | Intent accuracy | Low. |
| Two-stage ICU lip reading, Scientific Reports 2023 | Silent ICU sentences | Word error 6.3% on the ICU set | Medium. Closed clinical sentences. |
| Gabor lip features, Entropy 2020 | GRID sentences from hand features | Overlapping speakers about 78% to 86% accuracy; unseen speakers much lower | Low. |
| Su, Liu, Wang, and Yang, Mandarin visual feature generation, TASLP 2020 | Builds visual features from audio, then recognizes Mandarin | GALE broadcast character error 8.0% with generated visual features, against 8.5% for audio only, with no significant difference. Telephone character error 33.0%, against 36.3% for audio only. | Low. The full text was read. The test audio has no face. |

## Not in the set

| Paper | Value |
|---|---|
| Investigations on the Optimal Estimation of Speech Envelopes for the Two-Stage Speech Enhancement, Sensors 2023. | Low. Envelope denoising. No word-error score for Whisper. |
| Construction of word level Tibetan Lip Reading Dataset, ICICSP 2020. Full text not assessed. | Not rated. The abstract describes a 50-word Tibetan set. |

## What this changes

Nothing in this batch replaces Auto-AVSR or Whisper. The best open sentence lip-reading number here is 40.1% word error on LRS2, and that model has not been run on the ClearWhisper clips. Enhancement papers stay unused for transcription. The papers that remain useful are the LRS2 lip-reading comparison, the pose and ICU lip-reading notes, SEAMLESSM4T, and the Tibetan-Chinese translator.
