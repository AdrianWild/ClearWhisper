# Sentence context for recovering missed or uncertain words in the languages of China (Mandarin, Cantonese, Wu, Min, Hakka, Sichuanese)

Researched 2026-12-17. Scope: what is known about using sentence context and language models (LMs) to restore words that a recognizer (audio ASR or visual lip reading) dropped or was unsure of, for Chinese varieties. Numbers are character error rate (CER, %) unless stated otherwise. Evidence is solid for Mandarin, moderate for Cantonese and Wu (from 2025-26 corpora), and thin for Hokkien, Hakka and Sichuanese.

## Q1. Which properties of Chinese help or hinder recovery from context (tones, homophony, segmentation, CER, grammar)?

### Takeaway
Chinese differs from English in one main way. Because Mandarin has very few distinct syllables, a recognizer often gets the *sound* right and the *character* wrong. Missing tone (noise, whispering, lip reading) makes this ambiguity much worse. Sentence context is therefore the main tool for choosing among homophones, and it works best when the corrector is also given the pronunciation (Pinyin). Chinese is written without spaces, so evaluation and confidence scoring are done per character (CER), not per word.

### Cited Findings
- Modern Standard Chinese has about 1,300 distinct syllables when tone is counted (Duanmu 2014) and about 400 without tone (T'sou 1976). Removing tone collapses the inventory roughly threefold. — [Duanmu 2014, "Syllable structure and homophone"](https://public.websites.umich.edu/~duanmu/2014TCPHomophone.pdf); counts as summarised in search results. Note: the two figures come from different studies and are approximate.
- A corpus study (Huff, Oxford thesis) reports about 3.2 homophones per *tonally specified* syllable. Most Mandarin morphemes have homophones even with tone specified, and homophony clusters unevenly. The syllable yì has 149 characters in the Cihai dictionary. — [Huff, "A study of Mandarin homophony" (Oxford)](https://ora.ox.ac.uk/objects/uuid:1b0bcc47-dd35-4108-9219-6616f82973ae)
- Modern Chinese words average about two syllables, which is why syllable-level homophony rarely confuses people in practice. Word and phrase context resolves most of it. — [Wikipedia: Homophonic puns in Standard Chinese](https://Www.Wikipedia.org/wiki/Homophonic_puns_in_Standard_Chinese)
- In Mandarin ASR output, the *Pinyin* of a wrong character is often still correct. With a Whisper-derived Mandarin model, the Pinyin error rate is far below the CER: AISHELL-1 1.46% Pinyin error vs 5.84% CER; KeSpeech (accented/dialectal) 11.03% vs 29.83%. The authors name homophones, heteronyms, and shared initials and finals as the main error sources. — [Tang et al., arXiv 2407.01909, Jul 2024](https://arxiv.org/html/2407.01909v1)
- In Mandarin lip reading (CMLR), most remaining errors are homophones or characters that share a final with the correct one. The CSSMCM model predicts tone explicitly because tone adds ambiguity that English lip reading does not face. — [Zhao, Xu & Song, arXiv 1908.04917, 2019](https://arxiv.org/pdf/1908.04917)
- A 2025 Mandarin visual speech recognition paper describes Mandarin as "particularly challenging due to severe viseme ambiguity and pervasive homophones". Its Pinyin branch predicts *toneless* units, which in effect treats tone as unrecoverable from the lips. — [Sun et al., VALLR-Pin, arXiv 2512.20032, Dec 2025](https://arxiv.org/html/2512.20032v1)
- CER (substitutions + deletions + insertions over the number of reference characters) is the standard metric for Chinese ASR and VSR, for example in the CNVSRC challenge. — [CNVSRC as summarised in search results; see arXiv 2406.10313](https://www.arxiv.org/pdf/2406.10313)
- Cantonese has six tones and accent-driven variation. Tone-correction methods built for Mandarin "often simplify tonal complexity", so they transfer poorly to Cantonese. — [Chen et al., CantoASR, arXiv 2511.04139, Nov 2025](https://arxiv.org/pdf/2511.04139)
- Taiwanese Hokkien has extensive tone sandhi. A 2026 paper adds tone error rate and syllable error rate as diagnostic metrics alongside CER. — [T-SANDHI, arXiv 2609.18194](https://arxiv.org/pdf/2609.18194)

### Inferences
- **For ClearWhisper:** when the audio is poor or only video is available, a Mandarin word slot should usually be modelled as "known toneless syllable(s), unknown character(s)", not as "unknown". Context can then choose among a small set of homophones. This is a more constrained problem than English gap-filling, where a missing word may have no phonetic anchor at all.
- Score confidence per character, then group characters into words for display. Two-character words are the natural unit for context. A single uncertain character inside a common two-character word is usually easy to recover; an isolated monosyllable or a proper name is not.
- Pro-drop (omitted subjects and objects), topic-prominent word order, classifiers and sentence-final particles (吗/呢/吧/了/啊) have consequences for recovery. These are my linguistic inferences; I found no ASR paper measuring them. Classifiers (个/只/条/张) are strongly predicted by the following noun, so context should recover them well. Sentence-final particles are short, lightly stressed and often lose their tone, so audio is weak on them. They carry little meaning but change sentence type, and an LM guesses them poorly. Dropped arguments mean the LM must *not* insert pronouns that were never spoken.

### Gaps
- I found no quantitative study isolating how well LMs recover classifiers, sentence-final particles or pro-drop slots in ASR output.
- Soft-Masked BERT and other Chinese spelling-correction work were not fetched; their numbers come from text typos, not ASR, so they are not reported here.

## Q2. Mandarin: how much do LM and context-based correction reduce CER in ASR and lip reading?

### Takeaway
Context correction helps Mandarin, but the gains are modest on clean read speech and small or negative on noisy, meeting or dialect speech unless the corrector also receives pronunciation or audio evidence. In ChineseHP, fine-tuned LLM correction cut AISHELL-1 CER from 5.84 to 4.74 when Pinyin was included. Text-only fine-tuning made the noisy and dialect sets *worse*. Lip reading starts from far higher CER (about 24-40%), and only a fine-tuned LLM helped. A zero-shot LLM slightly hurt.

### Cited Findings
- **ChineseHP benchmark** (Tang, Wang, Huang, Shang; arXiv 2407.01909, 2 Jul 2024). It has 724K hypothesis-transcription pairs: top-10 hypotheses from Belle-distilwhisper-large-v2-zh on AISHELL-1 (clean read speech), WenetSpeech (multi-domain, noisy), AISHELL-4 (meetings, overlapping speech) and KeSpeech (accents and dialects). CER with a LoRA-fine-tuned ChatGLM3-6B corrector: — [arXiv 2407.01909](https://arxiv.org/html/2407.01909v1)
  - Baseline: AISHELL-1 5.84 / WenetSpeech test_net 11.62 / WenetSpeech test_meeting 16.03 / AISHELL-4 25.19 / KeSpeech 29.81
  - 5-best text: 5.14 / 13.27 / 17.30 / 27.40 / 31.12. Clean speech improved; every noisy and dialect set got worse.
  - 5-best text + Pinyin: **4.74** / 12.28 / 16.33 / 25.61 / **28.73**. This is the best result on AISHELL-1 and KeSpeech, yet the noisy sets still do not beat the baseline.
  - 1-best text only: 6.88 / 14.36 / 18.25 / 28.09 / 33.25, worse everywhere. 1-best + Pinyin: 6.26 / 14.06 / 17.94 / 27.61 / 31.20.
  - Oracle best hypothesis in the N-best list: 3.49 / 8.48 / 12.76 / 20.06 / 25.49. The correct answer is often in the list, but the LM fails to pick it out.
  - Zero-shot GPT-3.5 on about 2,000 sampled pairs per set: adding Pinyin helped, the gain grew with Pinyin accuracy, and the effect was largest with a single hypothesis. Results were reported only as relative reduction plots.
  - Hallucination: the text-only corrector produced 92.86% CER on one KeSpeech accented utterance by rewriting it. Pinyin constraints reduced this kind of rewriting. The authors limited evaluation to utterances under 100 characters because of hallucination, and they describe gains on "more intricate settings" as minimal.
- **PERL** (Pinyin-enhanced N-best rephrasing) reports a 29.11% relative CER reduction on AISHELL-1 and about 70% on domain-specific sets. — [arXiv 2412.03230](https://arxiv.org/abs/2412.03230v1) (abstract only; absolute CERs not verified)
- **"LLM should understand Pinyin"** (PY-GEC; Li et al., Huawei, arXiv 2409.13262, Sep 2024) uses multitask training: direct correction, Pinyin-aware correction, and text-to-Pinyin / Pinyin-to-text conversion. It was tested on Whisper-Small and Whisper-Large-v2 output for AISHELL-1 and Common Voice and consistently beat text-only correction. — [arXiv 2409.13262](https://arxiv.org/abs/2409.13262)
- **ASR-EC** (HKUST, Wei & Wang, arXiv 2412.03075) is a Chinese ASR error-correction set comparing prompting, fine-tuning and multimodal (audio-aware) correction. Multimodal augmentation worked best. — [arXiv 2412.03075](https://export.arxiv.org/pdf/2412.03075) (abstract-level)
- **FastCorrect** (Leng et al., NeurIPS 2021) is a non-autoregressive corrector using edit alignment. It reports about 6-9x faster inference than autoregressive correction with comparable accuracy on AISHELL-1 and an internal dataset. FastCorrect 2 uses multiple ASR candidates and further improves on AISHELL-1. — [arXiv 2105.03842](https://ar5iv.labs.arxiv.org/html/2105.03842); [MSR blog](https://www.microsoft.com/en-us/research/articles/fastcorrect-the-fast-error-correction-model-for-speech-recognition/). The exact AISHELL CER before and after was not verified (search summaries were inconsistent); check Table 2 of the paper.
- **Strong 2025-26 Mandarin ASR baselines** leave little for a post-hoc LM to fix. On the KeSpeech test set, FireRedASR-LLM reaches 3.56% CER and FireRedASR-AED 4.48%, against a previous open-source best of 6.70% (Jan 2025). — [arXiv 2501.14350](https://arxiv.org/pdf/2501.14350). (Note: the ChineseHP KeSpeech 29.8% comes from a much weaker distilled Whisper.)
- **Lip reading, CMLR** (sentence-level, from CCTV news): CSSMCM reaches 32.48% CER, with explicit tone prediction. — [Zhao et al. 2019](https://arxiv.org/pdf/1908.04917) (figure from search snippet)
- **Lip reading, CNVSRC-Multi.Eval** (VALLR-Pin, Dec 2025): official baselines 58.77 (2023), 52.42 (2024) and 31.91 (2025). Character-only model 30.87; VALLR-Pin with Pinyin plus LLM refinement 28.39, or 24.10 in the open-track setting. On a self-collected set: 40.21 → 38.60 → 35.49 / 32.22. Ablation (dataset unnamed): adding the Pinyin decoder 38.60 → 37.23; zero-shot LLM refinement **worsened** this to 37.86; fine-tuned LLM refinement 35.49, about 1.7 points better. — [arXiv 2512.20032](https://arxiv.org/html/2512.20032v1)
- **LRW-1000** is a word-level Mandarin lip-reading set (about 718K samples, 1,000 classes), so sentence context does not apply. — [arXiv 1810.06990](https://arxiv.org/abs/1810.06990v2)

### Inferences
- Pinyin-to-character conversion is the right analogy: when the toneless or toned syllables are trusted, an LM picks characters very accurately. The proven recipe is: (1) keep N-best lists or lattices, (2) pass pronunciation (Pinyin) to the corrector, (3) constrain edits to phonetically close candidates. Free-form LLM rewriting of a single best hypothesis has repeatedly made Mandarin output worse.
- Calibrated confidence should be lowered whenever the LLM changes a character with no acoustic or visual support. The ChineseHP hallucination case and the zero-shot VSR result both show that unconstrained correction produces confidently wrong text.
- With modern ASR (FireRedASR, Qwen3-ASR, SenseVoice) clean Mandarin is already at about 1-5% CER. Context correction pays off most in exactly the noisy, meeting and lip-reading cases, where it is also most fragile.

### Gaps
- I found no direct 2025-26 GER (generative error recovery) result on WenetSpeech or KeSpeech using a frontier LLM (for example GPT-4-class) with audio constraints, beyond ChineseHP's GPT-3.5 study.
- I found no measurement of how much an external LM helps on CMLR specifically (CER with vs without LM).
- I did not find "noisy Mandarin" (added-noise) GER studies giving CER versus SNR.

## Q3. Dialects and other varieties: resources, Whisper performance, and the risk of LMs "correcting" dialect into Mandarin

### Takeaway
Out-of-the-box Whisper is weak on Cantonese and very poor on Wu (about 78-80% CER for Whisper-medium). Dialect-specific corpora from 2025-26 (WenetSpeech-Yue, WenetSpeech-Wu, WenetSpeech-Chuan) bring CER down to about 4-15%. For Cantonese, *text-only* LLM correctors are harmful: GPT-4o, Llama-3 and Gemini push CER to 27-60% from a fine-tuned ASR baseline of about 15.6%. Audio-conditioned, tone-aware correction does help (to 11.2%). Evidence for Min/Hokkien, Hakka and Sichuanese context-correction is thin.

### Cited Findings
**Cantonese (Yue)**
- **CantoASR** (Chen et al., arXiv 2511.04139, Nov 2025), CER on Common Voice Cantonese / MCE / MDCC / average: Whisper-large zero-shot 21.21 / 19.82 / 22.53 / 21.24 → LoRA-fine-tuned Whisper 15.22 / 14.73 / 16.84 / 15.64 → + non-fine-tuned audio LLM corrector 16.83 / 15.74 / 17.95 / 16.86 (*worse*) → + fine-tuned LLM 11.22 / 10.83 / 12.64 / 11.55 → + small Cantonese LLM for meaning-level checks 10.81 / 10.52 / 12.13 / 11.19. The final Cantonese-LLM stage is credited with "correcting homophones and place-name errors". — [arXiv 2511.04139](https://arxiv.org/pdf/2511.04139)
  - Text-only correctors over the same N-best lists, overall CER: GPT-4o 27.3, gpt-oss about 26-28, Llama-3-8B 55.8, Gemini-2.5-Pro 59.0. The authors read this as limited robustness to Cantonese tonal ambiguity. All are far worse than the uncorrected 15.6. Audio-conditioned Qwen2-Audio-7B reached 14.5 overall.
  - Using more hypotheses helps: 12.13 (1-best) → 10.81 / 10.52 (5 / 10-best) on Common Voice. Restricting output to the N-best list cut CER by 6-10% relative, and restricting it to the ASR lattice cut it by up to 15.5% relative, compared with free decoding.
- **WenetSpeech-Yue** (arXiv 2509.03959, Sep 2025; AAAI) is a 21,800 h Cantonese corpus. Results from the repo table (metric not stated on the page, presumably CER/MER), columns Dialogue / Reading / yue / HK / MDCC / Daily_Use / Commands / WSYue-eval Short / Long: — [WenetSpeech-Yue README](https://raw.githubusercontent.com/ASLP-lab/WenetSpeech-Yue/main/README.md); [paper](https://arxiv.org/html/2509.03959v2)
  - Whisper-large-v3: 45.09 / 15.46 / 12.85 / 16.36 / 14.63 / 17.84 / 20.70 / 12.95 / 26.86
  - Whisper-medium: 75.50 / 68.69 / 59.44 / 62.50 / 62.31 / 64.41 / 80.41 / 80.82 / 50.96
  - Paraformer (FunASR model, Mandarin-oriented): 83.22 / 51.97 / 70.16 / … / 89.00
  - SenseVoice-small: 21.08 / 6.52 / 8.05 / 7.34 / 6.34 / 5.74 / 6.65 / 6.69 / 9.95
  - Conformer-LLM-Yue (best): 17.22 / 6.21 / 6.23 / 9.52 / 4.35 / 4.57 / 6.98 / 4.73 / 7.91
- Common Voice 15: Whisper-large-v3 *WER* is about 15.9 for Hong Kong Cantonese and 10.9 for Mainland Cantonese, against 12.8 Mainland Mandarin, 8.2 Taiwan Mandarin and 9.3 English. — [arXiv 2609.04232](https://arxiv.org/pdf/2609.04232) (figures from search snippet)
- Fine-tuned community Whisper models report 7.93 CER (no punctuation) and 9.72 (with punctuation) on Common Voice 16 yue (Whisper-small), and 6.73 on Common Voice zh-HK (large-v2). Punctuation and normalization change the scores substantially. — [alvanlii/whisper-small-cantonese](https://huggingface.co/alvanlii/whisper-small-cantonese); [simonl0909/whisper-large-v2-cantonese](https://huggingface.co/simonl0909/whisper-large-v2-cantonese). A vendor card claims 9.62 vs 44.11 for zero-shot Whisper-large-v3 on Common Voice 25 (unverified). — [BuzzASR](https://huggingface.co/BuzzASR/cantonese)

**Wu (Shanghainese, Suzhounese)**
- **WenetSpeech-Wu** (arXiv 2601.11027, Jan 2026): about 8,000 h across eight Wu sub-dialects, 62.9% Shanghainese and 23.1% Suzhounese. Before it, the only open Shanghainese ASR data was MagicData-Shanghai at 4.19 h, and other Wu sub-dialects had none. On the benchmark (9.75 h of Shanghainese, Suzhounese and code-mixed Mandarin), Whisper-medium scores 79.31 / 83.94 / 78.24 CER (Dialogue / Reading / benchmark) against 14.19 / 11.09 / 14.33 after Wu fine-tuning. Step-Audio2-Wu-ASR reaches 7.86 against 24.13 for commercial Qwen3-ASR. — [arXiv 2601.11027](https://arxiv.org/html/2601.11027v1); [HF dataset](https://huggingface.co/datasets/qiyejunyang/WenetSpeech-Wu)
- Dolphin-CN-Dialect reports Wu-subset CER of 9.49 against 20.43 for SenseVoice-S and 42.43 for Paraformer_zh. Mandarin-centric models degrade badly on Wu. — [arXiv 2605.08961](https://arxiv.org/pdf/2605.08961) (search snippet)

**Sichuanese / Southwestern Mandarin, and KeSpeech**
- **WenetSpeech-Chuan** (arXiv 2509.18004, Sep 2025) is a 10,000 h Sichuan-Chongqing ("Chuan-Yu") corpus. I did not extract its CER numbers. — [arXiv 2509.18004](https://arxiv.org/abs/2509.18004v1)
- **KeSpeech** (NeurIPS 2021 Datasets track): 1,542 h from 27,237 speakers in 34 cities, covering Mandarin plus eight Mandarin subdialects (including Beijing, Ji-Lu, Jiang-Huai, Jiao-Liao and Southwestern). — [KeSpeech paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/0336dcbab05b9d5ad24f4333c7658a0e-Paper-round2.pdf). Modern full-test CERs: FireRedASR-LLM 3.56 ([arXiv 2501.14350](https://arxiv.org/pdf/2501.14350)); Qwen3-ASR-1.7B 5.17 and Qwen3.5-Omni-Plus 3.12 per the Xing-Audio report ([arXiv 2612.14389](https://arxiv.org/pdf/2612.14389), snippet). LLM correction on KeSpeech gained only 29.81 → 28.73 in ChineseHP (see Q2).

**Min (Taiwanese Hokkien) and Hakka**
- **CLiFT-ASR** (arXiv 2511.06860 / ROCLING 2025) trains on TAT-MOE in two stages: Tai-lo romanization for sound and tone, then Han characters for vocabulary and syntax. It reports a 24.88% relative CER reduction over strong baselines. The transcripts mix Han characters and romanization. — [arXiv 2511.06860](https://arxiv.org/pdf/2511.06860)
- A Taiwanese-drama corpus contributed to ML-SUPERB was transcribed in Tai-lo rather than Han characters because the Ministry of Education's recommended character set is not used consistently by speakers. This means Han-character LM text for Hokkien is inconsistent. — [arXiv 2312.06668](https://arxiv.org/pdf/2312.06668v1)
- Breeze Taigi (arXiv 2603.19259) is a Taiwanese Hokkien ASR/TTS benchmark scored by CER after normalization. — [arXiv 2603.19259](https://arxiv.org/pdf/2603.19259)
- Fine-tuned Whisper systems for Taiwanese Hakka (FSR-2025) report about 7-16% CER, with a base model at about 23% on one test set. — [ROCLING 2025 papers](https://aclanthology.org/anthology-files/pdf/rocling/2025.rocling-main.54.pdf) (snippet-level)

### Inferences
- **Writing system:** a Cantonese speaker's words can be written as colloquial written Cantonese (佢哋, 唔係, 嘅) or as Standard Written Chinese (他們, 不是, 的). An LM trained mostly on Mandarin text will push output toward the Mandarin form, and against a verbatim Cantonese reference that counts as an error. The text-only LLM results above (CER 27-59% against a 15.6 baseline) fit this pattern, though CantoASR attributes them to tonal ambiguity rather than explicitly to conversion into Mandarin. ClearWhisper should decide the target orthography for each variety and constrain the corrector to it.
- **Wu and Hokkien:** text is scarce and orthography is unstable, so an LM's context cannot be trusted to choose characters. Correction should be phonetically constrained (romanization or N-best), and confidence should stay low where the LM overrode the acoustics.
- **Whisper:** for dialects, the choice of base recognizer matters more than context correction. Dialect-trained models such as SenseVoice, the WenetSpeech-Yue/Wu models and Dolphin cut CER by 2-10x relative to Whisper-medium, far more than any LM post-correction reported.

### Gaps
- I found no paper that explicitly measures LLMs "Mandarinizing" Cantonese or Wu output (for example, counting SWC substitutions). The risk is inferred from orthography differences and the poor text-only results.
- I found no context-correction (GER) study for Wu, Hokkien, Hakka or Sichuanese. Only base ASR results exist.
- I found no lip-reading data or results for any non-Mandarin Chinese variety.
- I did not extract WenetSpeech-Chuan CER results, or the per-subset KeSpeech CERs (for example Southwestern Mandarin).

## Q4. Human perception: tone in noise and how much Mandarin listeners gain from context

### Takeaway
Mandarin listeners understand speech with flattened pitch (no tones) almost perfectly in quiet, because context makes up for the missing tones. In noise or competing speech, losing pitch costs much more, and this cost is larger for tonal than for non-tonal languages. Context and pitch interact: meaningful sentences protect intelligibility when pitch is flattened, while word lists collapse.

### Cited Findings
- Zhou et al. 2017 (Front. Psychol. 8:1090): Mandarin sentences, normal vs semantically empty word-list sentences, natural vs flattened F0 (pitch), quiet vs competing-speech interference at +5 dB SNR. Proportion of words correctly reported: — [Zhou et al. 2017](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.01090/pdf)
  - Middle-school children, quiet: natural-F0 sentences 0.97, natural-F0 word lists 0.90, flat-F0 sentences 0.92, flat-F0 word lists 0.77.
  - Middle-school children, +5 dB: 0.89 / 0.72 / 0.75 / **0.54**.
  - Elementary-school children, quiet: 0.94 / 0.84 / 0.82 / 0.66. At +5 dB: 0.83 / 0.63 / 0.54 / **0.39**.
  - With pitch flattened in noise, sentence context is worth about 21 points for older children (0.75 vs 0.54) and 15 points for younger ones (0.54 vs 0.39). Older children used context to compensate for flat F0; younger ones did not.
- The same paper reviews earlier adult work. Flattening or inverting F0 lowers intelligibility more in adverse backgrounds than in quiet, "the detrimental effect, however, is more serious for a tonal language" (Binns & Culling 2007; Miller et al. 2010; Patel, Xu & Wang 2010). Altered F0 hurts low-predictability or word-list sentences more than high-predictability ones (Wang et al. 2013; Chen et al. 2014). — [Zhou et al. 2017, Discussion](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.01090/pdf)
- Other studies, from search snippets only: listeners recognised tone-modified synthesized Mandarin sentences almost perfectly in quiet, but performance "declined substantially in noise" ([PMC4905971](https://pmc.ncbi.nlm.nih.gov/articles/PMC4905971), not fetched because of a bot check). Isolated-word tone perception is fairly robust to babble and speech-shaped noise ([Frontiers 2016](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.00908/pdf)). L1 listeners use both bottom-up F0 and top-down semantic cues, while L2 learners rely mainly on semantics ([GWU 2026](https://eall.columbian.gwu.edu/sites/g/files/zaxdzs6041/files/2026-04/19002.pdf)).
- Mandarin clinical sentence tests include Fu's MSP corpus (10 lists × 10 sentences, 7 monosyllabic words each) and the Mandarin HINT (MHINT). Performance was significantly poorer on MHINT than on MSP sentences at normal speaking rate. I found no Mandarin SPIN-style test with high- and low-predictability sentence-final words. — [PMC9190152 / related search results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9190152)

### Inferences
- Humans mirror the machine findings. When tone information is lost (noise, whispering, or lip reading, where tone is nearly invisible), Mandarin relies heavily on sentence context. Context recovers much of the loss for meaningful sentences, but little for lists, names and numbers. ClearWhisper should flag low-context content (names, numbers, short isolated utterances) for lower confidence.

### Gaps
- I found no Mandarin SPIN or R-SPIN analogue with published high- versus low-predictability benefit, and therefore no direct comparison of the size of the context benefit against the English SPIN.
- I found no perception data for Cantonese, Wu or Hokkien listeners on tone loss versus context.

## Q5. Is context recovery easier or harder than in English? (numbers)

### Takeaway
No study directly compares the two. The indirect evidence points both ways. Recovery is *easier* in that most Mandarin errors keep the right sound, so context only needs to choose among homophones (Pinyin error 1.46% vs CER 5.84%). It is *harder* in that removing tone multiplies the ambiguity, and text-only LLM correction is more prone to harmful rewrites in Chinese, especially dialects.

### Cited Findings
- In ChineseHP, Pinyin error rate vs CER: 1.46 vs 5.84 (AISHELL-1) and 11.03 vs 29.83 (KeSpeech). About 75% of clean-speech character errors and about 63% of dialect-speech errors are homophone or near-homophone errors that pronunciation-aware context could in principle fix. — [arXiv 2407.01909](https://arxiv.org/html/2407.01909v1) (percentages are my arithmetic from their table)
- Flattening F0 hurts tonal languages more than non-tonal ones in adverse listening conditions. — [Zhou et al. 2017, citing Binns & Culling 2007, Patel et al. 2010](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.01090/pdf)
- Whisper-large-v3 on Common Voice 15: English WER 9.3 vs Mainland Mandarin 12.8 and Hong Kong Cantonese 15.9. The Chinese figures are word-level after segmentation, so they are not strictly comparable. — [arXiv 2609.04232](https://arxiv.org/pdf/2609.04232)
- Text-only LLM correction degraded Cantonese CER (GPT-4o 27.3 vs 15.6 uncorrected) and noisy Mandarin (WenetSpeech 11.62 → 13.27 with text-only fine-tuning). — [arXiv 2511.04139](https://arxiv.org/pdf/2511.04139); [arXiv 2407.01909](https://arxiv.org/html/2407.01909v1)

### Inferences
- **Practical rule:** in Chinese, let context decide *which character* among phonetically consistent candidates. Do not let it decide *what was said* without acoustic or visual support. Confidence should reflect whether the syllable, the tone, or only the character was uncertain.

### Gaps
- I found no controlled cross-language study, with the same model, noise and protocol, comparing English WER and Mandarin CER gains from GER.
