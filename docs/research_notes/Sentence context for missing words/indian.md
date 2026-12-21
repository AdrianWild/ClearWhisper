# Sentence context for recovering missed or uncertain words: main languages of India (Hindi, other Indic languages, Indian English, Hinglish)

Scope note: these notes come from about 16 search and fetch calls made in Dec 2026. Three primary papers were read in full text: IndicWav2Vec (Javed et al., AAAI 2022), Vistaar/IndicWhisper (Bhogale et al., Interspeech 2023) and Kumar et al. (EACL 2026). Other items rest on abstracts, blog posts or search snippets, and are marked as such. Evidence is strongest for Hindi. It is moderate for Tamil, Telugu, Marathi, Gujarati and Malayalam (from ASR benchmarks and subword-LM papers). It is thin for Bengali, Urdu, Punjabi and Kannada on context-based correction specifically. Evidence is very thin for Indian-language lip reading and for Indian-language speech-in-noise predictability tests.

## 1. Language properties that help or hinder context-based recovery (SOV, morphology, agglutination, scripts, subword vs word units)

### Takeaway
Rich inflection and agglutination in Indian languages, strongest in the Dravidian languages, inflate the vocabulary. As a result, word-level LMs and lexicons suffer from out-of-vocabulary (OOV) words. Context models built on subwords, syllables or bytes recover far more than word n-grams in Tamil, Kannada and Malayalam. For Hindi, the bigger levers are a domain-matched lexicon and character-level fixes such as segmentation, compounds, transliteration and rare characters.

### Cited Findings
- The IndicWav2Vec authors state that "the rich inflectional/agglutinative nature of Indian languages results in larger vocabulary sizes, presenting challenges to incorporating language models." They also note that most Indic scripts have larger character sets than English. — [Javed et al., "Towards Building ASR Systems for the Next Billion Users", AAAI 2022 / arXiv 2111.03945](https://arxiv.org/pdf/2111.03945.pdf)
- **Tamil (IISc, 2022).** Moving from word units to subword units from manually built dictionaries, with a DNN acoustic model, cut WER from 24.70% (word baseline) to 12.31%. OOV fell from 10.73% to 1.68%, and the remaining OOVs were mostly proper nouns and rare words. Subword n-gram order mattered: 3-gram gave 18.04% WER and 6-gram gave 12.31%. Long-range context helps once the unit is small enough. (Numbers from search snippet and abstract.) — [Subword Dictionary Learning and Segmentation Techniques for ASR in Tamil and Kannada, arXiv 2207.13331](https://arxiv.org/pdf/2207.13331); [Knowledge-driven Subword Grammar Modeling for ASR in Tamil and Kannada, arXiv 2207.13333](https://arxiv.org/pdf/2207.13333)
- **Malayalam, syllable subwords (2023).** Word models won on a low-OOV test set (9.8% vs 12% WER). Syllable tokens improved WER by about 10% on medium-OOV sets and about 7% on large-OOV sets. (Snippet.) — [Syllable Subword Tokens for Open Vocabulary Speech Recognition in Malayalam, arXiv 2301.06736](https://arxiv.org/pdf/2301.06736)
- **Malayalam, hybrid syllable-BPE tokens.** S-BPE LM tokens reached 10.6% WER, a 16.8% improvement over a word-level baseline. Raising n-gram order beyond 3 gave little WER benefit for a large growth in model size. (Snippet.) — [Manohar et al., EURASIP JASMP, Nov 2023](https://link.springer.com/article/10.1186/s13636-023-00313-7)
- **Hindi.** The error categories a corrector fixes, and also introduces, are character- and segmentation-level. The authors fine-tuned mT5 on IndicConformer and IndicWav2Vec output for the Lahaja Hindi set. Counts are given as incorrect-to-correct / correct-to-incorrect:
  - word segmentation: 224 / 216
  - compound words: 75 / 74
  - English words: 637 / 283
  - Hindi numbers: 36 / 24
  - "underrepresented character" errors: 2254 / 1129

  For ByT5, segmentation was 241 / 253 (net harmful). ByT5 (byte-level) was better at transliteration, numerals and compound splits, while mT5 (SentencePiece) handled broader semantic inconsistencies. — [Kumar, Krishna, Ramakrishnan, Jyothi, "Post-ASR Correction in Hindi", EACL 2026 short, pp. 636–645](https://aclanthology.org/2026.eacl-short.45/)
- **Script and normalization artefacts distort the metrics themselves.** Manohar, Pillai and Sherly (EMNLP 2024) argue that standard multilingual text normalization (e.g., Whisper's) is "fundamentally flawed when applied to Indic scripts" and makes Indic WER look better than it really is. Abstract only: the per-language before/after numbers were not retrieved. A 2026 paper evaluates WER while accepting alternative vowel and diacritic forms, such as the Hindi nukta and the Tamil pulli. — [What is lost in Normalization?, arXiv 2409.02449](https://arxiv.org/abs/2409.02449); [arXiv 2603.00941](https://arxiv.org/html/2603.00941v1)
- **Wrong-script output is a real failure mode.** In multilingual fine-tuning with a single softmax, Marathi WER rose from 12.2 to 30.3 on MUCS because "for many sentences the model outputs Odia characters instead of Devanagari." A per-language output layer (multi-softmax) fixed this, bringing WER back to 11.7. — [Javed et al. 2022, Table 6](https://arxiv.org/pdf/2111.03945.pdf)

### Inferences
- In ClearWhisper, any context-based gap filler or LM rescorer for Dravidian languages should work on subwords, syllables or characters/bytes, not whole words. A missing "word" in Tamil or Malayalam is often a stem plus a chain of suffixes. Context can usually predict the case or tense suffix (agreement, postposition) better than the content stem.
- Hindi and Urdu, Bengali, Marathi, Gujarati and Punjabi are SOV with postpositions, and the verb and its auxiliary come last ("... gayā hai", "... ke liye"). Gaps in function words and postpositions (kā/ke/kī, ne, ko, se, mẽ, par) and in sentence-final auxiliaries should be highly predictable from context, because of gender/number agreement and fixed collocations. Content nouns, which come early under a free word order, are much less predictable. This is reasoning from linguistic structure; I found no paper that measures it per part of speech for Indic ASR.
- Free word order (scrambling) weakens left-to-right n-gram prediction compared with English. Bidirectional or masked models that see the final verb should help more than left-only LMs. This is an inference; I found no direct ASR measurement.
- Confidence calibration should treat segmentation and spacing differences, and nukta/diacritic variants, separately from genuine lexical errors. Otherwise WER-based calibration targets will be noisy.

### Gaps
- I found no study isolating how much SOV or free word order specifically reduces LM benefit in Indic ASR.
- I found no Bengali, Urdu or Punjabi subword-vs-word LM comparisons in this pass.
- For Kannada, the papers cover it (arXiv 2207.13331/13333), but its specific WER numbers were not retrieved.

## 2. Reported results of LM rescoring and context-based error correction (IndicWav2Vec+KenLM, IndicWhisper/Vistaar, IndicConformer, LLM/GER-style, spelling correction) and Whisper error rates

### Takeaway
The clearest evidence is for n-gram LMs plus a lexicon in CTC decoding (IndicWav2Vec):
- **Large WER cuts.** Absolute WER fell by roughly 5–14 points across Indic languages. LMs matter most when acoustic training data is scarce (about 48% relative WER reduction with 1 h of fine-tuning data, about 21% with 40 h).
- **LLM correction.** Prompted LLM correction of Hindi ASR often makes WER worse. Small fine-tuned seq2seq correctors give modest gains of about 1.5–5 absolute WER.

Zero-shot OpenAI Whisper is poor on most Indic languages. IndicWhisper (fine-tuned) gets 13.8 average WER on Hindi but 25–32 on Tamil and Malayalam.

### Cited Findings
**IndicWav2Vec + KenLM, from Javed et al. 2022, Table 3.** Acoustic-only WER is row M3. Rows M5 and M6 add a 6-gram KenLM trained on IndicCorp plus transcripts, with an augmented 180K-word lexicon. Row M7 adds Transformer-LM rescoring.

| Benchmark | Language | Acoustic only (M3) | + LM, task lexicon (M5) | + augmented lexicon (M6) | + rescoring (M7) |
|---|---|---|---|---|---|
| MUCS | Hindi | 16.0 | 14.7 | 10.5 | 9.5 |
| MUCS | Marathi | 19.3 | 13.8 | 12.2 | 11.7 |
| MUCS | Telugu | 29.3 | 20.5 | 15.2 | 15.1 |
| MUCS | Tamil | 27.3 | 25.0 | 20.0 | 19.5 |
| MUCS | Gujarati | 26.2 | 17.2 | 14.8 | 14.3 |
| MUCS | Odia | 25.6 | 17.2 | 21.9 | 20.6 |
| MSR | Tamil | 22.1 | 13.6 | 15.1 | 14.8 |
| MSR | Telugu | 22.9 | 11.0 | 12.4 | 12.0 |
| OpenSLR | Bengali | 16.6 | 13.6 | 10.6 | 10.5 |

  - An LM trained on large generic text beat one trained only on task transcripts.
  - Transformer-LM rescoring of beams added an average of about 0.6 WER.
  - An oracle test-set lexicon gave a further 3.8 WER on average (max 6.5 Sinhala, min 1.9 Hindi). The authors conclude that "the right lexicon for the target domain can significantly help."
  - Augmenting the lexicon hurt on MSR. The authors attribute this to the organisers' lexicon already containing test words.
  - Source: [Javed et al., AAAI 2022](https://arxiv.org/pdf/2111.03945.pdf); [AAAI version](https://ojs.aaai.org/index.php/AAAI/article/view/21327/21076)

**LM benefit is larger when acoustic data is scarce (Table 5, ta/gu/te averages).**
  - 1 h of fine-tuning: 39.1 → 20.3 WER (−48.2%).
  - 40 h of fine-tuning: 22.0 → 13.8 WER (−21.4%).
  - The authors' advice: "build better LMs using (relatively) easily available raw text corpora." — [Javed et al. 2022](https://arxiv.org/pdf/2111.03945.pdf)

**A separate 2022 paper (later withdrawn by its author, v3)** reported about 36% average WER reduction from LM decoding of wav2vec2 models across 18 Indic languages. Treat with caution. — [arXiv 2203.16595](https://arxiv.org/abs/2203.16595)

**Vistaar / IndicWhisper (Interspeech 2023).** Whisper-medium was fine-tuned on 10.7K h across 12 languages. It had the lowest WER on 39 of 59 benchmarks, with an average 4.1-point WER reduction.

Average WER across Vistaar benchmarks, from Table 4:

| Language | IndicWhisper | IndicWav2Vec | Google STT |
|---|---|---|---|
| Bengali | 20.1 | 24.0 | 26.7 |
| Gujarati | 22.8 | 23.4 | 36.5 |
| Hindi | 13.8 | 21.0 | 23.9 |
| Kannada | 18.3 | 22.3 | 31.5 |
| Malayalam | 32.3 | 45.7 | 47.9 |
| Marathi | 18.2 | 25.0 | 26.5 |
| Odia | 27.4 | 30.6 | 103.6 |
| Punjabi | 20.5 | 21.9 | 32.0 |
| Sanskrit | 48.0 | 40.2 | 104.3 |
| Tamil | 25.3 | 34.4 | 33.6 |
| Telugu | 28.8 | 30.2 | 42.4 |
| Urdu | 19.4 | 25.1 | 23.3 |

  - On the Hindi table, IndicWhisper averaged 13.6. Azure averaged 20.0.
  - Hardest Hindi set: Gramvaani (telephone speech, regional Hindi varieties). IndicWhisper scored 24.9–26.8, Google 59.9.
  - The authors recommend generic acoustic models "combined with domain-specialized language models" as future work. No external LM is used with IndicWhisper in the paper.
  - Sources: [Bhogale et al., Vistaar, arXiv 2305.15386](https://arxiv.org/pdf/2305.15386); [GitHub](https://github.com/AI4Bharat/vistaar)

**Whisper zero-shot on Indic languages.**
  - Whisper-small WER: Hindi 86.9%, Tamil 93.3%, Malayalam 287.4%. The Malayalam figure is driven by insertions, i.e. hallucinated text (snippet). — [arXiv 2409.02449](https://arxiv.org/pdf/2409.02449)
  - Adalat AI's Vividh-ASR (blog, May 15 2026, Interspeech 2026) reports zero-shot WER "routinely exceeds 100%" for Malayalam and "sometimes" for Hindi.
  - Fine-tuned Whisper-medium in the same study: Hindi 15.73 global WER, against IndicWhisper 25.01 and Vaani large-v3 21.05. Malayalam 39.64, against IndicWhisper 47.96.
  - They also report "studio bias": fine-tuned models degrade on harder, non-studio tiers.
  - Source: [Vividh-ASR blog, Hugging Face](https://huggingface.co/blog/adalat-ai/vividh-benchmark)
  - Dolphin paper tables (dataset attribution ambiguous in the snippet) list Whisper large-v3 at Hindi ≈45.4, Tamil ≈85.6, Telugu ≈94.6 WER. — [Dolphin, arXiv 2503.20212](https://arxiv.org/pdf/2503.20212)

**Lahaja Hindi (12.5 h, 132 speakers, 83 districts; read, extempore and conversational speech).**

| Model | WER | CER |
|---|---|---|
| IndicConformer | 18.0 | 6.5 |
| IndicWav2Vec | 28.6 | 10.5 |
| IndicWhisper | 32.2 | 19.9 |
| SeamlessM4T | 52.6 | 29.9 |

  — [Kumar et al., EACL 2026, App. D](https://aclanthology.org/2026.eacl-short.45/)

**Post-ASR correction in Hindi (EACL 2026). This is the closest thing to a Hindi GER study.**
  - Fine-tuned mT5-base on IndicConformer hypotheses: 18.02 → 16.17 WER (best; multi-ASR plus out-of-domain training).
  - Fine-tuned models on IndicWav2Vec hypotheses: 28.6 → about 22.3–23.0 WER.
  - LLaMA-3 fine-tuned with only in-domain data made things much worse (about 76 WER).
  - GPT-4o-mini prompting (in-context learning):

| Shots | IndicWav2Vec hypotheses | IndicConformer hypotheses |
|---|---|---|
| Zero-shot | 28.60 → 31.77 (worse) | 18.02 → 25.14 (worse) |
| 5-shot, similarity-selected | 28.60 → 27.14 | 18.02 → 20.89 (still worse) |

  - Zero-shot WER across LLaMA sizes (1B → 70B) followed an n-shape: mid-sized models (3–10B) were worst.
  - The failure modes they name:
    - over-correction ("edit beyond necessity") with plausible but lexically misaligned substitutions
    - over-generalization compared with the local fixes of fine-tuned models
    - out-of-domain drift away from in-domain word choices
  - A pilot feeding 5 hypotheses (n-best) to ByT5 gave a WER of 45, so multi-hypothesis input did not help without targeted modelling.
  - Out-of-domain correction training was best mixed in-domain:OOD at 3:7 per batch.
  - Marathi on IndicTTS: hypothesis WER 25.55 → mT5-base 25.12. ByT5 made it worse (26.32 / 26.02).
  - Telugu on IndicTTS: 23.28 → 22.05 (mT5-base). Gains on these two languages are small.
  - Source: [Kumar et al., EACL 2026](https://aclanthology.org/2026.eacl-short.45/); [code](https://github.com/cyfer0618/Post-ASR-Correction-in-Hindi)

**Other 2025–2026 Indic correction work.** Not read in full; titles and snippets only.
  - A graph-based phonetic correction method that needs no retraining of the ASR system or LLM, evaluated on English, Telugu, Spanish and Hindi (ACL 2026 Industry).
  - LLM disfluency-aware correction for Hindi, Bengali and Marathi (ACL 2026 Long).
  - A study of GER in low-resource languages (arXiv 2511.20120).
  - Sources: [ACL 2026 industry.151](https://aclanthology.org/2026.acl-industry.151.pdf); [ACL 2026 long.2137](https://aclanthology.org/2026.acl-long.2137.pdf); [arXiv 2511.20120](https://arxiv.org/html/2511.20120v1); [Mind the Pause, arXiv 2605.12242](https://arxiv.org/pdf/2605.12242)

### Inferences
- For ClearWhisper on Indian languages, the safest "context recovery" is constrained:
  - rescoring Whisper or other n-best/beam alternatives with a domain-matched LM
  - fills restricted to acoustically or visually plausible candidates

  Free-form LLM rewriting is riskier: the only controlled Hindi study shows zero-shot GPT-4o-mini increases WER on a strong ASR baseline (18.0 → 25.1).
- Gains from context shrink as the base ASR gets better. Correction helped IndicWav2Vec (28.6) much more than IndicConformer (18.0). Hindi gained least from the n-gram LM alone (16.0 → 14.7) while Telugu and Gujarati gained 9–12 points. More context benefit is likely for weaker-resourced languages, and in noisy segments.
- Zero-shot Whisper insertions and hallucinations in Malayalam and Hindi mean low-confidence spans may be fabricated text, not just missing words. Calibration should flag insertions, not only substitutions.
- Using a fine-tuned Indic Whisper (IndicWhisper, Vividh-style fine-tunes) or IndicConformer as the audio backbone probably matters more than any context layer for these languages.

### Gaps
- No full per-language before/after LM table for IndicConformer or IndicVoices was retrieved. The IndicVoices and Kathbath LM ablations were not found in this pass.
- No published Hindi or Indic paper was found using an LLM to fill in specifically masked or low-confidence words, as opposed to whole-sentence correction.
- Shrutilipi, Kathbath and IndicVoices appear here only as datasets. No context-specific results were found for them.

## 3. Code-switching (Hinglish, Tanglish, Indian English): how LMs handle it; risk of correcting into one language or the wrong script

### Takeaway
Code-switched Indian speech has a built-in script ambiguity: English words can be written in Latin script or in Devanagari, and Hindi can be written in Roman script. This inflates WER and gives a correction model an easy way to "fix" correct words into the other script or language. Challenge-era systems reached about 21–28% WER on Hindi-English and Bengali-English. LM help depends on having code-mixed text.

### Cited Findings
- **MUCS 2021 (Interspeech 2021) code-switching subtask.** Baseline WER was 30.73% and 32.45% for the two subtasks (Hindi-English and Bengali-English). The third-place system used a Conformer acoustic model plus an n-gram LM fine-tuned on limited code-switched data, and reported relative WER gains of 14.1% (Hindi-English) and 27.1% (Bengali-English). (Snippets; official leaderboard not retrieved.) — [Hussein et al., arXiv 2106.05885](https://arxiv.org/abs/2106.05885); [Diwan et al., MUCS overview, arXiv 2104.00235](https://arxiv.org/pdf/2104.00235); [Interspeech 2021 DOI](https://www.doi.org/10.21437/INTERSPEECH.2021-1339)
- One MUCS team built an augmented LM that added English words present in one language's transcripts but missing from the other's. They suggested that translating English transcripts could further improve the LM. — [Sayint.ai MUCS 2021 slides](https://navana-tech.github.io/MUCS2021/assets/speaker-slides/participants-slides/SayintMUCS2021.pdf)
- A later wav2vec 2.0 study reports 21.77 WER for Hindi-English and 28.27 for Bengali-English. It introduces transliterated WER (T-WER), which accepts an English word in either Latin or native script, because training data contain both forms. — [Code Switched and Code Mixed Speech Recognition for Indic languages, arXiv 2203.16578](https://arxiv.org/pdf/2203.16578)
- SN-WER (MeLLM 2026) maps hypotheses into a canonical script before scoring and recommends reporting it alongside standard WER, because script choice is still part of output quality. (Snippet.) — [ACL Anthology 2026.mellm-1.24](https://aclanthology.org/2026.mellm-1.24.pdf)
- Example of script mismatch: a 2026 system reports 77.36% WER on Hindi-English, but notes that much of this comes from Devanagari references being scored against Latin-script output. — [REMORA, arXiv 2611.28026](https://arxiv.org/pdf/2611.28026)
- Bilingual human transcribers told to use Devanagari for Hindi and Latin for English still produce "numerous inconsistencies." Indic-to-Latin transliteration is non-unique. (Patent text.) — [USPTO 11417322](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11417322)
- English words were the largest error class touched by the Hindi mT5 corrector: 637 fixed, 283 broken, 3180 unchanged. Correcting English insertions inside Hindi is double-edged. — [Kumar et al., EACL 2026](https://aclanthology.org/2026.eacl-short.45/)
- A dual-script end-to-end framework for multilingual and code-switching ASR exists as one modelling answer (not read in detail). — [arXiv 2106.01400](https://arxiv.org/pdf/2106.01400)

### Inferences
- ClearWhisper should fix a script convention per output, for example "English words in Latin script, Hindi in Devanagari". It should score and calibrate confidence after script normalization. Otherwise a correct English loanword rendered in Devanagari will look like an error, and a context model may "correct" it.
- Monolingual Hindi LMs (or Whisper's language-ID forcing a single language) are likely to pull English words into Hindi transliterations or Hindi near-homophones, and the reverse. Gap-filling candidates should be allowed from both languages.
- I found no Tamil-English ("Tanglish") or Telugu-English ASR LM results in this pass.

### Gaps
- Official MUCS 2021 per-team WERs, and the magnitude of LM-only gains on code-switched data, were not retrieved.
- No direct study found of LLM correction pushing Hinglish into monolingual Hindi or English. The risk is inferred from the error analysis and script papers above.
- No results found for Indian English accent-specific LM rescoring.

## 4. Lip reading / visual speech recognition for Indian languages

### Takeaway
Evidence is very thin. The only Indian-language visual datasets found are small: vVISWa, an isolated-word set for Marathi, Hindi and English with 10 speakers, and a small Hindi paragraph corpus. I found no large-scale Hindi or Indic sentence-level lip-reading benchmark with LM results.

### Cited Findings
- vVISWa ("Visual Vocabulary of Independent Standard Words") contains isolated Marathi, Hindi and English words from 10 speakers, each word repeated 10 times. Accuracy was not retrieved. — [arXiv 1407.1165](https://arxiv.org/pdf/1407.1165)
- A small Hindi corpus: participants read a 10-sentence, 58-word Hindi paragraph under varied conditions (about 2019). — [ADCAIJ 2019](https://revistas.usal.es/index.php/2255-2863/article/download/ADCAIJ2019831326/22309/)
- For comparison, the large lip-reading benchmarks are English (GRID, LRS3) or Mandarin (LRW-1000, word-level). — [LRW-1000, arXiv 1810.06990](https://arxiv.org/pdf/1810.06990); [LRS3, arXiv 1809.00496](https://arxiv.org/pdf/1809.00496)

### Inferences
- For Indian languages, ClearWhisper's lip-reading channel will likely have to rely on cross-lingual or English-trained VSR models. Its outputs will then be most useful as constraints on a small candidate set (e.g., bilabial vs non-bilabial, open vs closed vowels), not as standalone word predictions.
- Retroflex vs dental contrasts (ṭ/t, ḍ/d) and aspiration (k/kh, p/ph) are central in Indic phonology but largely invisible on the lips. This is a phonetic inference, not a measured result. Language context, not vision, must resolve these.

### Gaps
- No Hindi or Indic sentence-level lip-reading dataset or WER result was found. It is possible one appeared in 2025–2026 that this search missed. A targeted follow-up on "Indian lip reading in the wild" or audio-visual Hindi corpora is warranted.

## 5. Human perception: Indian-language speech-in-noise with high/low predictability sentences

### Takeaway
Indian audiology has many speech-in-noise tests: Kannada QuickSIN, a Malayalam sentence-in-noise test, and multi-Dravidian nonsense-word lists. However, I found no Hindi or other Indian-language analogue of SPIN or R-SPIN that measures the context benefit of high- vs low-predictability sentences.

### Cited Findings
- A Kannada study contrasted semantic and phonetic scoring with Kannada stories at quiet, 0 dB and −4 dB SNR, and found younger adults outperformed older adults. It describes low-predictive nonsense sentences vs meaningful sentences as alternative test designs. — [Audiology Research / avr.tums.ac.ir 1389](https://avr.tums.ac.ir/index.php/avr/article/view/1389/621)
- Kannada norms for syllables, words and sentences in babble note that perception is shaped by "contextual, semantic and syntactic constraints". — [PMC10646145](https://pmc.ncbi.nlm.nih.gov/articles/PMC10646145)
- A Malayalam sentence-in-noise test was standardized (Prasad, Jain & Ghosh, 2017) and was used with 10-sentence lists in three noise types. — [Journal of Hearing Science, Malayalam SPIN in young adults](https://journalofhearingscience.com/SPEECH-PERCEPTION-IN-NOISE-IN-MALAYALAM-SPEAKING-YOUNG-ADULTS-WITH-NORMAL-HEARING,191377,0,2.html)
- Nonsense CVCV lists built from phonemes shared across Kannada, Malayalam, Telugu, Tulu and Tamil had ICC reliability of 0.56–0.83. These are designed to remove context. — [avr.tums.ac.ir 1453](https://avr.tums.ac.ir/index.php/avr/article/view/1453)
- Native-language babble masked differently from non-native babble for Kannada and Malayalam listeners (2014). — [PMC4627136](https://pmc.ncbi.nlm.nih.gov/articles/PMC4627136)
- Kannada QuickSIN was used clinically (SNR-50) in a 2026 Audiology and Neurotology study. — [Karger](https://karger.com/aud/article-pdf/31/3/218/4505274/000550913.pdf)

### Inferences
- The existence of both "meaningful sentence" and "nonsense or low-predictive" test variants in Kannada and Malayalam implies that clinicians expect a context benefit. However, I found no quantified size of the Indian-language context benefit. English SPIN-type figures would have to be borrowed, with caution.

### Gaps
- No Hindi SPIN or R-SPIN equivalent with HP/LP sentence pairs was found. No numbers for the size of context benefit in any Indian language were found.

## 6. Low-resource issues: text scarcity, dialect mismatch, risk of "correcting" dialect into the standard language

### Takeaway
Text for LMs is the cheapest lever: generic IndicCorp text plus an augmented lexicon gave large gains. But domain and dialect mismatch is the dominant failure. Hindi WER roughly doubles on regional-variety telephone speech (Gramvaani), and both LLM and fine-tuned correctors drift away from in-domain word choices when trained or prompted out of domain. That is exactly the "correct the dialect into standard Hindi" risk.

### Cited Findings
- An LM trained on IndicCorp (large generic text) beat an LM trained on task transcripts alone (Table 3, rows M4 vs M5). A domain-right lexicon gives large further gains (oracle lexicon: +3.8 WER on average). — [Javed et al. 2022](https://arxiv.org/pdf/2111.03945.pdf)
- Hindi Vistaar: Gramvaani (spontaneous telephone speech "in regional variations of Hindi") gave the worst Hindi WER for every system. IndicWhisper scored 26.8 there against 7.6–15.0 on the other Hindi sets; Google scored 59.9. — [Vistaar, Table 3](https://arxiv.org/pdf/2305.15386); [Gram Vaani challenge, Interspeech 2022, cited therein]
- A Maithili and Bhojpuri wav2vec2 + 5-gram KenLM study reported WER after decoding of 12.2 (Maithili) and 29.7 (Bhojpuri). No pre-LM baseline appeared in the snippet. — (search snippet; source not opened; see [arXiv 2203.16823](https://arxiv.org/pdf/2203.16823) as the likely origin, unverified)
- The Hindi correction study found that larger LLMs "exhibit stronger out-of-domain drift, amplifying corrections that move the output away from in-domain lexical choices." Correctors trained only on out-of-domain data (Shrutilipi radio speech) were worse than in-domain ones: mT5 on IndicConformer scored 22.19 vs 17.50. — [Kumar et al., EACL 2026](https://aclanthology.org/2026.eacl-short.45/)
- Vividh-ASR describes "studio bias": Whisper fine-tuned on clean read speech degrades on harder, real-world tiers. — [Vividh-ASR blog, May 2026](https://huggingface.co/blog/adalat-ai/vividh-benchmark)
- The EACL authors describe Hindi as low-resource for ASR because of limited annotated data, regional variation, code-mixing and orthographic diversity. — [Kumar et al., EACL 2026](https://aclanthology.org/2026.eacl-short.45/)

### Inferences
- Bhojpuri, Awadhi, Maithili, Haryanvi and similar varieties have their own pronouns, verb endings and auxiliaries. A Standard-Hindi LM will assign these low probability, and a context corrector will tend to "fix" them into standard forms (for example, dialectal verb endings rewritten to standard Hindi "hai"). For ClearWhisper this should be treated as a calibration hazard. Context-based fills should be down-weighted, and flagged rather than applied, when the speaker's variety differs from the LM's training text. This is an inference; no direct measurement was found.
- Domain-adaptive LMs or lexicons built from video metadata, titles or subtitles are probably the cheapest, safest context gain for Indian-language video. This follows from the lexicon findings.

### Gaps
- No paper was found that directly quantifies dialect-to-standard over-correction by an LM or LLM for Bhojpuri or other Hindi-belt varieties.
- Text-corpus sizes per language (IndicCorp v2, Sangraha) were not retrieved in this pass.
