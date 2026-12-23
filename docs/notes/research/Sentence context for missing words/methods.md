# Methods: using sentence context (LMs, grammar, LLMs) to recover or correct uncertain ASR / lip-reading words

Scope: technique families and the general evidence for them (not language-specific). Research date: 2026-12-17. "Rel." means relative WER reduction. Items marked **[CW]** bear directly on a per-word-confidence pipeline like ClearWhisper (Whisper + Auto-AVSR).

---

## 1. N-best / lattice rescoring and external-LM fusion (n-gram, neural LM, shallow/deep/cold fusion)

### Takeaway
Fusing an external LM into decoding, or rescoring with one, gives steady but modest gains on clean speech (around 5–10% rel.). Shallow fusion is the simplest and usually the best first-pass method. The bigger finding is that rescoring is capped by the N-best "oracle": the right word must already be in the list. Generative correction (section 3) gets past that cap, because the discarded hypotheses hold many of the correct tokens.

### Cited Findings
- Toshniwal et al. (IEEE SLT 2018) compared shallow, deep and cold fusion in encoder-decoder ASR. Shallow fusion did best across the datasets for first-pass decoding. Cold fusion had a lower oracle error rate and did best after second-pass rescoring on Google voice search — [Google Research](https://research.google/pubs/a-comparison-of-techniques-for-language-model-integration-in-encoder-decoder-speech-recognition/); [arXiv 1807.10857](https://arxiv.org/pdf/1807.10857)
- Approximate numbers from a secondary slide deck that reproduces the paper (not checked against the PDF): voice search, LAS baseline ~5.6 → shallow fusion 5.3, deep fusion 5.5. Switchboard, baseline 17.1 → shallow fusion ~15.6, deep and cold fusion ~16.3. Deep fusion gave little gain at Google data scale — [Heidelberg course slides](https://www.cl.uni-heidelberg.de/courses/ws19/seq2seq/cold_fusion.pdf)
- HyPoradise (NeurIPS 2023 Datasets & Benchmarks) measured how much information rescoring throws away on LibriSpeech. The 2nd-ranked hypothesis had a lower WER than the 1st 14% of the time. When the 1st hypothesis had a wrong token, the correct token appeared in the 2nd hypothesis 34% of the time — [HyPoradise arXiv 2309.15701](https://arxiv.org/abs/2309.15701)
- In HyPoradise Table 2 (Whisper hypotheses), an in-domain LM reranker (LM_rank) gave only small gains: WSJ 4.5→4.3, ATIS 8.3→6.9, CHiME-4 11.1→11.0, TED-LIUM-3 8.5→8.0, LRS2 10.1→9.6. On CV-accent it made things worse (14.8→16.0) — [HyPoradise](https://arxiv.org/abs/2309.15701)
- In the same table, the N-best oracle (o_nb, the best of the 5 hypotheses) was 4.1 / 5.2 / 9.1 / 3.0 / 11.4 / 12.6 / 6.9 / 21.8 for WSJ / ATIS / CHiME-4 / TED / CV-accent / SWBD / LRS2 / CORAAL. The compositional oracle (o_cp, the best output that can be built from all tokens in the list) was much lower: 1.2 / 1.1 / 2.8 / 0.7 / 7.9 / 4.2 / 2.6 / 10.7. No reranker can beat o_nb; token-level recombination can — [HyPoradise](https://arxiv.org/abs/2309.15701)
- Lip reading: the commonly cited Auto-AVSR visual-only (VSR) WER on LRS3 is 19.1% (3,448 h of training data) and 33.0% (818 h). A 2026 diffusion-LLM VSR paper reaches 19.4% with 433 h and uses LM-based reranking of length-guided candidates — [arXiv 2605.28456](https://arxiv.org/pdf/2605.28456)
- "From Hype to Insight" (2025) found that a Llama-2-13B VSR model reaches 24.7% WER on LRS3 and 47.0% on WildVSR, and argued that the gains from LLM integration in VSR are smaller than claimed. It leaves out results from models that use LM rescoring — [arXiv 2509.14880](https://arxiv.org/html/2509.14880v1)
- Mature open tooling exists: pyctcdecode is a CTC beam-search decoder with KenLM n-gram support and hotword boosting (`hotword_weight`, example value 10). The `alpha`/`beta` LM weights must be tuned on a validation set — [pyctcdecode PyPI](https://pypi.org/project/pyctcdecode); [HF blog: wav2vec2 + n-gram](https://huggingface.co/blog/wav2vec2-with-ngram); [NVIDIA NeMo n-gram fusion docs](https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/legacy_language_modeling_and_customization.html)

### Inferences
- **[CW]** For Whisper, which is an attention encoder-decoder model with a strong built-in LM, adding an external n-gram LM is unlikely to help much on general speech. The gap between o_nb and o_cp shows that the useful context signal comes from combining tokens across hypotheses, not from reranking whole sentences. ClearWhisper should keep the N-best list (or per-word alternatives) from both Whisper and Auto-AVSR rather than only the 1-best.
- **[CW]** Rescoring has an honesty advantage: it can only choose among words the recognizer actually proposed, so it cannot invent a word with no acoustic or visual support.

### Gaps
- I could not verify the Toshniwal numbers from the primary PDF; they come from a secondary slide deck.
- I found no clean, recent ablation of external-LM shallow fusion on top of Auto-AVSR VSR or AVSR that separates the gain in noisy and clean conditions.

---

## 2. Confidence-guided correction (mask low-confidence words and refill them; restrict edits to uncertain spans)

### Takeaway
Using ASR confidence to decide *what* to correct is the most important safeguard for LLM or MLM correction. It stops correction from damaging good transcripts. Several setups work: gating whole sentences, gating on the lowest-confidence word, or feeding confidence into the corrector. Simply telling an LLM "only fix these flagged words" did *worse* than sentence-level gating in one study. Non-autoregressive correctors (FastCorrect) give 8–14% rel. at low latency, mainly on Mandarin.

### Cited Findings
- **Naderi et al. (Idiap, Interspeech 2024)** used few-shot GPT-3.5/GPT-4 correction of Whisper output on LibriSpeech and compared three confidence filters: sentence-level (threshold 0.95), lowest-word (threshold 0.7), and "correct only the flagged words". The word-specific variant was the *worst* of the three. Word confidence was the average of token probabilities, taken from whisper-timestamped — [arXiv 2407.21414](https://arxiv.org/html/2407.21414v1); [Idiap PDF](https://publications.idiap.ch/attachments/papers/2024/Naderi_INTERSPEECH_2024.pdf)
  - Whisper Tiny, test-clean 8.13 → 6.55 (GPT-3.5) / 5.65 (GPT-4), lowest-word filter. Test-other 17.45 → 15.49 / 13.65.
  - Whisper Medium, test-clean 4.27 → 3.42 / 3.54. Test-other 8.20 → 6.67 / 6.97.
  - **Whisper Large-v3, test-clean 2.78 → 2.86 / 3.21 (worse). Test-other 4.82 → 4.91 / 4.93 (worse), even with filtering.** Without filtering, GPT-3.5 on dev-clean took Large-v3 from 3.11 to 3.34.
  - Gains were smaller on the harder "other" sets, which suggests the LLM struggles when there are many errors. LLM edits sometimes lowered WER while raising CER.
- **Confidence-Guided Error Correction for Disordered Speech (arXiv 2509.25048, 2025; listed as ICASSP 2026)** feeds word-level confidence into LLM correction prompts. It reports 10% rel. WER reduction over naive LLM correction on SAP spontaneous speech and 47% on TORGO. Naive LLM correction of Parakeet output on TORGO *raised* WER from 10.83% to 20.01%. On Whisper output, naive correction took SAP-shared from 13.10 to 4.19 and SAP-unshared from 18.0 to 17.72 — [arXiv 2509.25048](https://arxiv.org/html/2509.25048v1)
- **Masked-LM refill of low-confidence CTC tokens:** low-confidence words in greedy CTC output are masked and refilled by a *phone-conditioned* masked LM, because a plain MLM ignores the acoustics — [arXiv 2209.04062 "Non-autoregressive Error Correction for CTC-based ASR"](https://ar5iv.labs.arxiv.org/html/2209.04062)
- **RED-ACE (2022)** adds an ASR-confidence embedding (binned) to BERT for *error detection*, i.e. tagging which words are wrong rather than correcting them — [arXiv 2203.07172](https://arxiv.org/pdf/2203.07172)
- **FastCorrect (NeurIPS 2021, Microsoft)** is a non-autoregressive corrector using edit alignment. It runs 6–9x faster than an autoregressive corrector with similar accuracy (8–14% rel. WER reduction on AISHELL-1 and an internal set). A standard NMT non-autoregressive model *increased* WER. FastCorrect 2 uses multiple beam candidates and adds 3.2% / 2.6% rel. over FastCorrect (in-house / AISHELL-1) — [arXiv 2105.03842](https://arxiv.org/abs/2105.03842); [Microsoft Research blog](https://www.microsoft.com/en-us/research/articles/fastcorrect-the-fast-error-correction-model-for-speech-recognition/)
- A 2025 survey of "non-intrusive ASR refinement" covers decoders that take ASR output with low-confidence tokens masked, and SoftCorrect-style soft error detection — [arXiv 2508.07285](https://arxiv.org/pdf/2508.07285)

### Inferences
- **[CW]** ClearWhisper's calibrated per-word confidence is exactly the input these methods need. The strongest supported design is:
  1. Gate correction (only send sentences whose minimum word confidence falls below a threshold tuned on held-out data).
  2. Give the corrector the confidence values and the alternatives (N-best and lip-reading hypotheses), not just a mask.
  3. Do not ask an LLM to fill masked slots with no acoustic or visual conditioning.
- **[CW]** The benefit shrinks as the base recognizer gets stronger. On Whisper Large-v3 on clean audio, LLM correction made results *worse* even with confidence gating. Expect gains mainly in the low-confidence, noisy segments that ClearWhisper targets.

### Gaps
- I found no direct head-to-head of "mask with [MASK] and refill with BERT/RoBERTa" against acoustic-conditioned refill on a public English benchmark with WER numbers in the sources I fetched.
- I did not retrieve the absolute WER tables of the CTC masked-LM paper (2209.04062).

---

## 3. LLM generative error correction (GER): HyPoradise, Whispering-LLaMA, RobustGER, LipGER, AV variants

### Takeaway
Fine-tuned LLM correction over N-best lists can beat the reranking oracle. It gives large relative gains in domain-shifted or noisy conditions: up to ~77% rel. on ATIS, ~54% under noise (RobustGER), and up to 49% with lip conditioning (LipGER). It often fails or hurts in four situations:
- when the base WER is already low;
- on long-form or high-variance utterances;
- when used zero-shot;
- when the audio is so corrupted that no hypothesis carries the right words.

Adding visual or acoustic conditioning consistently beats text-only GER.

### Cited Findings
- **HyPoradise (Chen et al., NeurIPS 2023 D&B):** 334K+ N-best/transcript pairs. Fine-tuned LLaMA-13B with LoRA (H2T-LoRA) on Whisper hypotheses — [arXiv 2309.15701](https://arxiv.org/abs/2309.15701)
  - Results (baseline → H2T-LoRA LLaMA, rel.): WSJ 4.5→2.2 (−51%), ATIS 8.3→1.9 (−77%), CHiME-4 11.1→6.6 (−41%), TED-LIUM-3 8.5→4.6 (−46%), CV-accent 14.8→11.0 (−26%), SwitchBoard 15.7→14.1 (−10%), LRS2 10.1→8.8 (−13%), CORAAL 21.4→19.2 (−10%).
  - On CHiME-4 (noise) and CV-accent, H2T-LoRA beat o_nb, so it did better than any reranker could.
  - **Failures:** full fine-tuning (H2T-ft) overfit and did *not* help on CORAAL (long-form) or SwitchBoard (varied lengths), e.g. SWBD 15.7→18.4 with H2T-ft LLaMA. On LibriSpeech, with a 1.8% WavLM baseline, there was little room to correct. **Zero-shot** LLaMA-13B correction did not improve CHiME-4 or CV-accent and was unstable (std >10% absolute WER) on other sets. Zero-shot T5 (0.75B) failed outright.
  - Positive anecdote: the LLM correctly produced "Sinopec" from hypotheses "xinnepec/xinepec" plus context, a token absent from every hypothesis. This shows LLMs can recover out-of-list words, which is also how they can fabricate.
  - The authors list token-level ASR confidence as future work to add to GER inputs.
- **Whispering-LLaMA (Radhakrishnan et al., EMNLP 2023)** fuses Whisper encoder cross-attention features into LLaMA via adapters, so the corrector "hears" the audio. It reports 37.66% rel. WER improvement. Sources disagree on whether that is relative to the 1-best N-best output or to the "n-best oracle" — [ACL Anthology 2023.emnlp-main.618](https://aclanthology.org/2023.emnlp-main.618); [arXiv 2310.06434](https://arxiv.org/abs/2310.06434v1)
- **RobustGER (Hu et al., ICLR 2024, "LLMs are Efficient Learners of Noise-Robust Speech Recognition"):** it builds a "language-space noise embedding" from N-best *diversity* (more disagreement means more noise), plus audio-to-text knowledge distillation via mutual information. The Robust HyPoradise dataset has 113K pairs. It reports up to 53.9% WER correction improvement with limited training data — [arXiv 2401.10446](https://arxiv.org/abs/2401.10446v1); [GitHub](https://github.com/YUCHEN005/RobustGER)
- **LipGER (Ghosh et al., Interspeech 2024)** conditions LLM GER on lip motion via adapters. It also introduces the LipHyp dataset and reports 1.1–49.2% rel. improvement. WER figures (baseline / text-only GER / LipGER), from Table 1 — [arXiv 2406.04432](https://arxiv.org/html/2406.04432v1); [GitHub](https://github.com/Sreyan88/LipGER):
  - Whisper, LRS3 real: 19.0 / 15.5 / 14.6. LRS3 simulated noise: 30.9 / 20.2 / 16.1. LRS2 simulated noise: 74.2 / 48.2 / 42.8.
  - Auto-AVSR, LRS3 simulated noise: 16.9 / 16.0 / 12.2. Facestar real: 20.5 / 18.1 / 14.2. EasyCom real (very hard): 79.6 / 68.0 / 63.9. LRS3 real: 1.2 / 1.1 / 1.1 (no room to improve).
  - **Text-only GER can hurt:** WavLM on LRS2 real went 5.9→7.0, and on LRS2 simulated noise 19.1→21.7. The visual conditioning removes the regression (5.4, 17.0).
  - The paper's own failure case comes from "a lack of sufficient contextual cues" in the hypotheses. In a cross-dataset table, plain Auto-AVSR (10.3) beat LipGER (12.2) on LRS3, which contradicts the claim that LipGER beats all baselines.
- **"Two Heads Are Better Than One: AV speech error correction with dual hypotheses" (arXiv 2510.13281, 2025)** notes that GER is bottlenecked when the source audio is so corrupted that the hypotheses are too wrong to correct. It motivates using separate audio and visual hypothesis lists — [arXiv 2510.13281](https://arxiv.org/pdf/2510.13281) (abstract-level only)
- **Read My Lips / RML (Razlighi et al., arXiv 2611.33117, 24 Nov 2026)** combines a lip reader (Auto-AVSR or USR 2.0) N-best list, Whisper-large-v3 on the audible context, a fine-tuned LM ("<inpaint>" task for silenced spans), and an AV speech generator. Selection uses minimum Bayes risk weighted by *evidence scores*: log p(y | real audio or lips) minus log p(y | silence or frozen-mouth baseline). Uninformative modalities therefore get roughly zero weight. Key numbers — [arXiv 2611.33117](https://arxiv.org/abs/2611.33117v1):
  - Silenced spans of 1–10 words: exact span recovery was 30.7% for Auto-AVSR alone vs 39.3% for RML (Auto-AVSR), and 35.8% for USR 2.0 vs 43.8% for RML (USR 2.0). For 7–10 missing words, the full pipeline recovers 42% more spans than the lip reader.
  - Noisy speech (babble −5/−10 dB, sound effects, competing talker): WER fell from 69.0% (noisy input) to 25.5%. For comparison, Auto-AVSR AV scored 61.0% and USR 2.0 AV 29.0%.
  - Hard-to-read lips (side views, occlusion, animation): silenced exact recovery 25.9% vs 8.6% for Auto-AVSR. Noisy WER 29.6% vs 54.1% for the damaged input.
  - **LM context helps silenced spans but hurts noisy speech.** Without the LM (R→G), the pipeline did better on noisy speech, where the audio still carries most of the words. Adaptive selection averaged 23.1% WER, against 26.4% (R→G), 26.8% (R→L→G), 40.8% (generator alone) and 49.1% (lip reader alone).
  - The authors state that "context alone is unreliable for names, numbers, or unexpected expressions" and that LLMs "may favor plausible words over what was actually articulated".
- **Zero-shot commercial LLMs on strong ASR:** a benchmark table of GPT-4o-mini and Gemini 1.5 Flash correction showed near-zero or negative change for strong Whisper models (Whisper-medium FLEURS 5.86→5.87). Another work concluded that GPT-4o is ineffective for direct correction because of hallucination — [arXiv 2507.16456](https://arxiv.org/html/2507.16456v1); [arXiv 2505.24347 "Fewer Hallucinations, More Verification"](https://arxiv.org/html/2505.24347v3) (from search snippets; tables not checked)
- Medical transcription study: explicit "correct this" prompts led to over-correction, and the authors found that silently amending only conspicuous errors works best — [arXiv 2402.07658](https://arxiv.org/pdf/2402.07658)

### Inferences
- **[CW]** For ClearWhisper the closest research designs are LipGER, RML and "Two Heads". All three condition correction on lips and/or audio and combine *both* the Whisper and Auto-AVSR hypothesis lists. Text-only LLM correction is the riskiest variant: it caused regressions in several of the studies above.
- **[CW]** RobustGER's idea of using N-best diversity as a noise signal is cheap, and it is a natural extra feature for ClearWhisper's confidence calibrator.
- **[CW]** RML's "evidence score" (likelihood under the real input minus likelihood under a null input) is a principled way to measure whether a context-filled word is *supported by the signal* or only by the LM. ClearWhisper could store this as a per-word "evidence vs prior" breakdown.
- Expected gains: large (25–50% rel.) when the base WER is ~15–75% because of noise or a domain shift; near zero or negative when the base WER is under ~3%.

### Gaps
- I could not get per-dataset absolute WERs for Whispering-LLaMA, or the exact baseline behind its 37.66%.
- The full results of "Two Heads" (2510.13281) and "Fewer Hallucinations" (2505.24347) were not fetched.
- GenTranslate is outside this scope (it targets speech translation) and was not researched.

---

## 4. Speech / text inpainting and missing-word prediction (audio dropped or masked)

### Takeaway
Filling whole missing words is feasible but much harder than correcting noisy ones. In the best 2026 system (RML), even with lips plus context, only ~39–44% of silenced spans are recovered exactly. Most older speech-inpainting systems assume the missing text is *given* and only generate the audio, so they do not answer "what was said". Context alone without visual or acoustic support is unreliable for names, numbers and unexpected words.

### Cited Findings
- SpeechPainter (Google, Interspeech 2022) does text-conditioned speech inpainting of gaps up to ~1 s, given the transcript. It was proposed for packet-loss and noise repair — [arXiv 2202.07273](https://arxiv.org/pdf/2202.07273)
- Unconditional packet-loss concealment is practical only for gaps under ~250 ms. A previous text-based method handles gaps up to ~750 ms — [SpeechPainter](https://arxiv.org/pdf/2202.07273)
- Many text-conditioned inpainting methods condition on the *ground-truth* missing text, which limits them in real use where the missing words are unknown. A 2026 EMNLP Findings paper instead treats inpainting as conditional generation with a large audio language model, using lecture slide text as the cue — [ACL Anthology 2026.findings-emnlp.2130](https://aclanthology.org/2026.findings-emnlp.2130.pdf)
- A self-supervised-model inpainting study (2024/2025) compares against a text-informed baseline (ASR followed by zero-shot TTS) — [arXiv 2405.20101](https://arxiv.org/html/2405.20101v2)
- Diffusion-based inpainting for transient noise (2025) uses LM-derived phoneme or text guidance for gaps that can last several seconds — [arXiv 2508.08890](https://arxiv.org/html/2508.08890)
- RML numbers (section 3): exact recovery of silenced 1–10-word spans was 39–44% with lips plus context, 30–36% with lip readers alone, and 25.9% on hard-to-read lips. Speech editors given RML's LM transcript and the span location (F5-TTS, AlignDiT) reached ~36% — [arXiv 2611.33117](https://arxiv.org/abs/2611.33117v1)

### Inferences
- **[CW]** A word with *no* audio and *no* readable lips, recovered only from sentence context, should be shown as a guess with low confidence. The best published multimodal system gets fewer than half of such spans exactly right, and context-only recovery is worse.

### Gaps
- I found no recent English benchmark that isolates *text-only* (LM-only) cloze recovery of words dropped from ASR transcripts and reports its accuracy.

---

## 5. Human perception upper bounds: phonemic restoration, cloze predictability, context benefit in noise

### Takeaway
Humans "restore" missing sounds from context (Warren 1970). Restoration is stronger when a noise fills the gap than when it is silent, and later context can drive it too. Context-based restoration is perceptually compelling, but that does not make it accurate. In natural text, highly predictable words are rare.

### Cited Findings
- Warren (1970, *Science*), "Perceptual restoration of missing speech sounds": a cough replaced a phoneme in "The state governors met with their respective legislatures convening in the capital city", and listeners reported hearing the missing sound — [Warren PDF (MIT course archive)](https://web.mit.edu/9.35/www/archives/2020/auditory/papers/Warren_PhonemicRestoration.pdf); [Wikipedia](https://www.wikipedia.org/wiki/Phonemic_restoration_effect)
- Warren & Obusek (1971): coughs, tones and buzzes were about equally effective, and all better than a silent gap. Restoration can be driven by *subsequent* context as well as prior context — [Springer (Perception & Psychophysics)](https://link.springer.com/content/pdf/10.3758%2FBF03203268.pdf)
- ERP evidence: brain responses to coughs replacing high- vs low-probability phonemes differ early — [PMC2963680](https://pmc.ncbi.nlm.nih.gov/articles/PMC2963680)
- Cloze norms (Provo Corpus, Luke & Christianson 2018): 55 passages, 2,746 words, about 40 cloze responses per word. Cloze probability is the proportion of people who produce the exact word — [Behavior Research Methods](https://link.springer.com/content/pdf/10.3758/s13428-017-0908-4.pdf)
- In a naturalistic reading study, highly predictable words were rare: ~5% of content words ("Limits on lexical prediction during reading", Luke & Christianson) — [Illinois PDF](https://education.illinois.edu/docs/default-source/edpsy-documents/limits-on-lexical-prediction-during-reading.pdf?sfvrsn=0)
- LM surprisal now predicts reading behaviour better than human cloze surprisal ("Clozing the Gap", 2026) — [arXiv 2601.09886](https://arxiv.org/html/2601.09886v1)
- The SPIN test (Kalikow, Stevens & Elliott 1977, JASA 61:1337–1351) contrasts high-predictability and low-predictability sentence-final words to measure listeners' use of context. Listeners score higher on high-predictability items — [Springer (Spanish SPIN)](https://link.springer.com/article/10.3758/s13428-011-0063-2); [PMC3515065](https://pmc.ncbi.nlm.nih.gov/articles/PMC3515065)
- Boothroyd & Nittrouer (1988, JASA) formalized the context effect as a "k-factor" for how much context improves word recognition — [PDF](https://jontalle.web.engr.illinois.edu/uploads/537.F18/\\Papers/BoothroydNittrouer88.pdf) (title/existence only; numbers not extracted)

### Inferences
- **[CW]** Upper bound: if only ~5% of content words in natural text are highly predictable (cloze), then context alone can confidently recover only a small fraction of truly missing *content* words. Function words and fixed phrases are much easier. Context is therefore much better at *choosing between* acoustically or visually plausible candidates than at producing a word from nothing.
- Phonemic restoration shows that humans also confidently "hear" words that were never there. That is the human version of LLM hallucination, and a reason to label filled-in words separately in the UI.

### Gaps
- I could not verify the exact high- vs low-predictability score gap from the original SPIN paper, or k-factor values.
- No sourced figure for the overall proportion of a sentence that can be recovered from context alone.

---

## 6. Keeping confidence honest after correction

### Takeaway
I found **no published method that re-calibrates per-word confidence *after* LLM or GER correction**. The literature uses confidence *before* correction, to gate or guide it, and measures success by WER alone. Separately, Whisper's raw confidence is known to be over-confident in noise and needs calibration. A corrected word therefore has no trustworthy probability unless the pipeline computes one itself.

### Cited Findings
- Literature search: work on confidence + correction uses confidence to gate or steer the LLM (Naderi 2024; Confidence-Guided EC 2025). I found no study estimating the reliability of the *corrected* word — [arXiv 2407.21414](https://arxiv.org/html/2407.21414v1); [arXiv 2509.25048](https://arxiv.org/html/2509.25048v1)
- Whisper becomes over-confident as additive noise increases. Training-free entropy-based word confidence and calibration methods are studied in "Identifying and Calibrating Overconfidence in Noisy Speech Recognition" (2025) — [arXiv 2509.07195](https://arxiv.org/html/2509.07195v1)
- "Adopting Whisper for Confidence Estimation" (2025) fine-tunes Whisper end-to-end to output word-level confidence instead of using a separate estimator — [arXiv 2502.13446](https://ar5iv.labs.arxiv.org/html/2502.13446)
- Beam-search information (N-best agreement) improves E2E confidence estimation (2026) — [arXiv 2607.29299](https://arxiv.org/pdf/2607.29299)
- Evaluating word-level confidence for E2E ASR (2021) uses NCE, AUC and ECE-style metrics — [arXiv 2101.05525](https://arxiv.org/pdf/2101.05525)
- Evaluation caveats:
  - WER alone hides changes in meaning. LLM edits can lower WER while raising CER (Naderi 2024).
  - Intelligibility metrics built on phonetic, semantic and NLI comparisons have been proposed to align ASR evaluation with human judgment — [arXiv 2506.16528](https://arxiv.org/pdf/2506.16528)
  - HyPoradise itself notes that WER may be too coarse-grained — [arXiv 2309.15701](https://arxiv.org/abs/2309.15701)
- RML's evidence scores (log-likelihood gain over a null input per modality) give a principled measure of how much signal backs a chosen transcript — [arXiv 2611.33117](https://arxiv.org/abs/2611.33117v1)

### Inferences
- **[CW]** Recommended practice, my synthesis (no single paper does all of this):
  1. Never overwrite the original word or confidence. Store both, plus a `source` tag (acoustic / visual / AV-fused / context-filled).
  2. Give context-filled words a separately calibrated confidence. Fit it on held-out data with known ground truth, using features such as original word confidence, N-best agreement, LM probability, acoustic/visual re-score of the new word (forced alignment or CTC score), and whether the word appeared in any hypothesis.
  3. Re-score the corrected word acoustically and visually (an evidence score in the RML style). Treat edits that the signal does not support as guesses.
  4. Report ECE or reliability diagrams *separately* for corrected and uncorrected words, along with WER. Track an "introduced-error rate": how often correct words become wrong.
  5. Treat names, numbers and rare words as high-risk: RML names these categories, and the Sinopec example shows both how LLMs recover such words and how they can fabricate them.

### Gaps
- No empirical results on calibration (ECE) of LLM-corrected words.
- No published rate of introduced errors (correct → wrong) per method in the sources I fetched, except indirectly through WER increases.

---

## 7. Practical open-source tools usable on a Mac, and costs

### Takeaway
Everything needed for the main families runs locally:
- KenLM + pyctcdecode for CTC rescoring with hotwords;
- open GER code (HyPoradise / RobustGER / LipGER repos, which use LLaMA-class models with LoRA);
- confidence gating via per-token Whisper probabilities.

Few sources gave Mac-specific benchmarks or costs.

### Cited Findings
- pyctcdecode: Python CTC beam search with KenLM n-gram support and hotwords. It works with wav2vec2 and NeMo CTC models. The README reports it is faster and more accurate than a C++ decoder at beam width ≥10 — [PyPI](https://pypi.org/project/pyctcdecode); [HF blog](https://huggingface.co/blog/wav2vec2-with-ngram)
- NeMo exposes pyctcdecode hotwords with a default weight of 10.0 — [NVIDIA NeMo docs](https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/legacy_language_modeling_and_customization.html)
- whisper-timestamped gives word confidences (averaged token probabilities), which Naderi et al. used for gating — [Idiap Interspeech 2024 PDF](https://publications.idiap.ch/attachments/papers/2024/Naderi_INTERSPEECH_2024.pdf)
- Open GER code and data: RobustGER ([GitHub](https://github.com/YUCHEN005/RobustGER)), LipGER with a checkpoint and fine-tuning/inference scripts ([GitHub](https://github.com/Sreyan88/LipGER)), and Whispering-LLaMA (code and models open-sourced per the authors: [arXiv 2310.06434](https://arxiv.org/abs/2310.06434v1)).
- HyPoradise used LLaMA-13B + LoRA as its best setup. T5-large (0.75B) was too weak for zero-shot correction — [arXiv 2309.15701](https://arxiv.org/abs/2309.15701)
- FastCorrect is 6–9x faster than autoregressive correction, which matters for long videos — [arXiv 2105.03842](https://arxiv.org/abs/2105.03842)

### Inferences
- **[CW]** Pyctcdecode/KenLM applies to CTC outputs (Auto-AVSR has a CTC branch, but Whisper is not CTC), so for Whisper the practical levers are:
  - N-best via beam search;
  - `initial_prompt` with domain words, which works like a soft hotword list;
  - confidence-gated local LLM correction (e.g. a 7–13B model under llama.cpp/MLX) that sees both the Whisper and Auto-AVSR hypotheses.
- Whisper `initial_prompt` behaviour and its hallucination risk were not researched here (no source fetched).

### Gaps
- No sourced Mac (Apple Silicon) latency or memory figures for GER with 7–13B models.
- No sourced evaluation of Whisper `initial_prompt` as a context or hotword mechanism.
