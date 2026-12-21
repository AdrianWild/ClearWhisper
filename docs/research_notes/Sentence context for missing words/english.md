# Sentence context for recovering missing / low-confidence words: English-specific evidence

Compiled 2026-12-17. Scope: English-language properties, English benchmark results, word-class effects, human speech-in-noise ceilings, dialect risks, and LLM-correction risks. General methods (LM rescoring, masked-LM filling, LLM generative error correction) are covered by another researcher. Research budget was limited to about 20 tool calls, so several numeric questions are listed under Gaps rather than answered.

## 1. English properties that help or limit context-based recovery

### Takeaway
English text is highly redundant: about 1 bit per letter, or roughly 75% redundancy, with long context. In principle this leaves a lot of room for context to fill gaps. But naturally occurring words are rarely highly predictable from context (only about 5% of content words in the Provo norms), and the words ASR finds hardest (short, turn-initial, discourse markers, pairs that are both acoustically and LM-confusable) are exactly the ones where context gives the most ambiguous signal.

### Cited Findings
- Shannon's human-prediction experiment estimated English entropy at 0.6–1.3 bits per character. Long-range statistics (up to ~100 letters) reduce it to roughly 1 bit/letter, a redundancy of about 75%. — [Shannon 1951, Bell Labs record](https://www.nokia.com/bell-labs/publications-and-media/publications/prediction-and-entropy-of-printed-english/); [Shannon 1951 PDF (UCI)](https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/shannon1951prediction.pdf); bounds as summarised in [Cambridge paper](https://www.dpmms.cam.ac.uk/~ik355/PAPERS/english.pdf)
- Later estimates of the same quantity: Cover and King's gambling method gave 1.25–1.35 bits/char; Teahan and Cleary's compression method gave 1.46 bits/char. — [Cambridge paper](https://www.dpmms.cam.ac.uk/~ik355/PAPERS/english.pdf); [Mahoney entropy summary](https://cs.fit.edu/~mmahoney/dissertation/entropy1.html)
- Provo Corpus (Luke & Christianson, Behavior Research Methods, online 2017, often cited as 2018): cloze norms for all 2,689 words in 55 naturally occurring passages, about 40 responses per word from 478 subjects. Unlike older norms that covered only content words, it covers function words too, along with measures of morpho-syntactic and semantic predictability. — [Luke & Christianson, BRM](https://link.springer.com/content/pdf/10.3758/s13428-017-0908-4.pdf); [Clozing the Gap, arXiv 2601.09886](https://arxiv.org/html/2601.09886)
- Highly predictable words are rare in natural text: only 5% of content words in the Provo passages were highly predictable. — [Luke & Christianson, "Limits on lexical prediction during reading"](https://education.illinois.edu/docs/default-source/edpsy-documents/limits-on-lexical-prediction-during-reading.pdf?sfvrsn=0)
- A 2026 paper reports that language-model surprisal outperforms human cloze surprisal for predicting reading behaviour on Provo. This suggests LM predictability estimates for English are at least as informative as human cloze. — [Clozing the Gap, arXiv 2601.09886](https://arxiv.org/html/2601.09886)
- Goldwater, Jurafsky & Manning studied English conversational speech with two recognizers (ACL 2008; extended in Speech Communication 2010) and found more errors on:
  - shorter words (fewer phones);
  - words with extreme prosody;
  - turn-initial words and discourse markers;
  - words before disfluent interruption points;
  - "doubly confusable" pairs, which sound alike AND have similar LM probability.
  Speaker identity also caused large variance in error rates. — [ACL Anthology P08-1044](https://aclanthology.org/P08-1044/); [Speech Communication version (Stanford PDF)](https://nlp.stanford.edu/~manning/papers/goldwater10.pdf)

### Inferences
- Homophones such as there/their/they're, to/too/two and its/it's are "doubly confusable" only when the LM also finds them equally likely. Because English word order is fixed (SVO), syntax usually separates them ("their" comes before a noun, "there" before is/are). So syntax-based disambiguation of homophones should be relatively reliable. The cases that remain hard are those where both readings are grammatical.
- Function words are short and frequent, so they are acoustically fragile but syntactically constrained. Context can often restore the *category* of a dropped function word (some determiner or preposition must go here), but not always the exact token (a/the, in/on/at). Content words carry more information and are rarely highly predictable (5% in Provo), so context alone rarely recovers them confidently.
- Contractions (it's / it is, we'd / we would) are a normalisation problem as much as a recognition problem. A context model may "correct" a contraction that is actually right, so WER scoring should normalise contractions.

### Gaps
- I did not find a direct published comparison of ASR error rates for function words vs content words, or of context-recovery success by part of speech. The Goldwater et al. results support the short-word and discourse-marker effect, but I did not verify a function-vs-content breakdown in the text I accessed.
- I did not retrieve per-class Provo statistics (for example, mean cloze for function words vs content words). The paper reports them, but I did not extract the numbers.
- I did not retrieve word-level perplexity figures for English conversational speech (AMI or Switchboard) under modern LMs.

## 2. Results of context-based correction on English benchmarks

### Takeaway
LLM correction over Whisper N-best lists gives large WER reductions where the audio is noisy or domain-specific:
- CHiME-4: 11.1 → 6.6
- TED-LIUM 3: 8.5 → 4.6
- LRS2: 10.1 → 6.6
- ATIS: 8.3 → 1.7

It gives almost nothing, or makes things worse, on clean read speech (LibriSpeech), conversational telephone speech (Switchboard 15.7 → 14.1 at best), and African American English (CORAAL 21.4 → 19.2 at best, with some methods worse than baseline). Lip-reading WER is still about 19–27% on LRS3, and LLM decoders help it only modestly.

### Cited Findings
- **HyPoradise (Chen et al., NeurIPS 2023 Datasets & Benchmarks).** WER% on Whisper N-best (5-best) hypotheses. — [HyPoradise arXiv 2309.15701](https://arxiv.org/html/2309.15701v1)

  | Dataset | Baseline | LM rerank | Best H2T-LoRA | n-best oracle | compositional oracle |
  |---|---|---|---|---|---|
  | WSJ | 4.5 | 4.3 | 2.2 (LLaMA, −51%) | 4.1 | 1.2 |
  | ATIS | 8.3 | 6.9 | 1.7 (T5, −79.5%) | 5.2 | 1.1 |
  | CHiME-4 (noisy) | 11.1 | 11.0 | 6.6 (LLaMA, −40.5%) | 9.1 | 2.8 |
  | TED-LIUM 3 | 8.5 | 8.0 | 4.6 (LLaMA, −45.9%) | 3.0 | 0.7 |
  | CommonVoice (accented) | 14.8 | 16.0 | 11.0 (−25.7%) | 11.4 | 7.9 |
  | Switchboard (conversational) | 15.7 | 15.4 | 14.1 (LLaMA, −10.2%) | 12.6 | 4.2 |
  | LRS2 (BBC audio) | 10.1 | 9.6 | 6.6 (T5, −34.7%) | 6.9 | 2.6 |
  | CORAAL (African American English) | 21.4 | 21.4 | 19.2 (LLaMA, −10.3%) | 21.8 | 10.7 |
  | LibriSpeech test-clean | 1.8 | 1.8 | 1.7 | 1.0 | 0.6 |
  | LibriSpeech test-other | 3.7 | 3.7 | 3.8 (worse) | 2.7 | 1.6 |

  - Full fine-tuning (H2T-ft) made results worse than baseline on Switchboard (LLaMA 18.4), CORAAL (23.1 and 22.9) and CommonVoice (LLaMA 15.5). The authors attribute the CORAAL result to over-fitting and long-form speech.
  - The ranking of fine-tuning methods across datasets comes from the same table.
- **HyPoradise, zero-/few-shot GPT-3.5 correction of WavLM output** (no fine-tuning). — [HyPoradise](https://arxiv.org/html/2309.15701v1)
  - Gains are modest but consistent: CHiME-4 bus 18.8 → 17.6 (0-shot) → 15.9 (10-shot); CHiME-4 cafe 16.1 → 13.2 (10-shot).
  - Accented CommonVoice: Indian English (CV-in) 28.6 → 24.4 (10-shot); Singapore English (CV-sg) 26.4 → 26.5 (0-shot, slightly worse) → 23.7 (10-shot).
- **Qualitative HyPoradise cases.** — [HyPoradise](https://arxiv.org/html/2309.15701v1)
  - Successes: on WSJ the LLM merged "petro chemical" into "petrochemical" and recovered the unseen company name "Sinopec". LLMs can also add tokens that appear in none of the N-best hypotheses.
  - Failures: on LibriSpeech test-other it changed "ward" to "warde" and dropped a correct initial "Think". The authors note that acoustic information is needed to prevent such over-corrections.
- **Interspeech 2024 (Naderi et al.).** Post-hoc LLM correction of ASR transcripts can damage transcripts that are already accurate. They propose confidence-based filtering so the LLM only corrects low-confidence outputs, and find that this helps mainly for "less competitive" ASR systems. (I could not extract the numeric tables.) — [arXiv 2407.21414](https://arxiv.org/abs/2407.21414)
- **Whisper size vs LLM correction.** One study found that GPT-4 beat GPT-3.5 only when correcting Whisper Tiny, with no added WER gain for Medium or Large. LLM corrections sometimes reduced WER while increasing CER. — reported in search summary of [ASR Error Correction using LLMs, arXiv 2409.09554](https://ar5iv.labs.arxiv.org/html/2409.09554) (secondary; verify)
- **AMI meetings.** A 2026 journal paper ran Pyannote + Whisper + a constrained open-weight LLM on AMI. Unconstrained LLM post-processing reduced repetitions but "often compromises lexical fidelity". The authors' conservative validation step addresses this trade-off. (I did not extract the numeric WER/cpWER.) — [Future Generation Computer Systems 2026, S0167739X26002827](https://www.iris.unisa.it/retrieve/4256f0e6-bbc4-4c15-aced-dd32e2d78a60/1-s2.0-S0167739X26002827-main.pdf)
- **Lip reading, LRS3.** Auto-AVSR reports 19.1% visual-only WER (with an external LM in decoding), 1.0% audio-only and 0.9% audio-visual WER. An earlier release reported 20.3% VSR WER. — [Auto-AVSR README (HF)](https://huggingface.co/spaces/mpc001/auto_avsr/blob/09481f3879d2c73a05cadc3ccf9b387dc44d6bff/README.md); [Auto-AVSR paper arXiv 2303.14307](https://arxiv.org/html/2303.14307v3); [Fast Conformer AVSR comparison, arXiv 2405.12983](https://arxiv.org/pdf/2405.12983)
- **VSP-LLM (visual encoder + LLM, KAIST, 2024).** — [VSP-LLM arXiv 2402.15151](https://arxiv.org/pdf/2402.15151); [Jain & Harte arXiv 2509.14880](https://arxiv.org/pdf/2509.14880); [Diffusion LLMs for VSR, arXiv 2605.28456](https://arxiv.org/pdf/2605.28456)
  - Re-reported LRS3 WER: 26.7% (trained on 433 h LRS3) and 24.7% (13B, LRS2+LRS3, 657 h).
  - A 2026 paper reports that VSP-LLM lowers LRS3 WER from 28.6% (AV-HuBERT) to 25.4%, but barely changes the in-the-wild WildVSR set (51.7 → 51.6).
  - Jain & Harte (2025) explicitly question the hype around LLM integration in VSR ("From Hype to Insight").
- **LipGER (Ghosh et al., Interspeech 2024).** An LLM does generative error correction over audio N-best lists, conditioned on lip motion. Reported WER improvements range from 1.1% to 49.2% relative across four English datasets under synthetic and real noise. The authors also release the LipHyp dataset. — [LipGER arXiv 2406.04432](https://arxiv.org/abs/2406.04432); [ISCA archive](https://www.isca-archive.org/interspeech_2024/ghosh24b_interspeech.html)
- **AVGER (Liu et al., 2025).** Audio-visual generative error correction. Claims a 24% WER reduction vs mainstream AVSR systems on LRS3. — [arXiv 2501.04038](https://arxiv.org/html/2501.04038v1)

### Inferences
- English context helps most where errors come from acoustic noise in otherwise well-formed, topical language (CHiME-4, TED, LRS2, ATIS). It helps least for:
  - spontaneous conversation such as Switchboard, where disfluencies, backchannels and fragments are themselves "ungrammatical" and an LLM tends to tidy them up;
  - dialectal speech such as CORAAL.

  AMI meetings are spontaneous, multi-party conversation, so expect Switchboard/CORAAL-like small gains rather than CHiME-4-like large gains, especially for far-field (SDM) audio. The AMI-pipeline paper's "lexical fidelity" warning is consistent with this.
- The gap between the n-best oracle and the compositional oracle (for example Switchboard 12.6 vs 4.2) shows that most correct words are *present somewhere* in the hypotheses. Selecting among candidates (constrained by acoustic and visual evidence) is therefore safer than free generation.
- Lip-reading-only WER of 19–27% on LRS3, and about 50% in the wild, means visual evidence is a weak standalone source. Its value for ClearWhisper is as a constraint that disambiguates among LM/audio candidates (as in LipGER/AVGER), not as an independent transcript.

### Gaps
- I found no paper reporting LLM/GER WER before and after on AMI IHM and SDM with Whisper. The GenSEC challenge (SLT 2024) and NeMo/ESPnet AMI baselines were not checked.
- No CHiME-6 or CHiME-7/8 (DASR) LLM-correction numbers were retrieved.
- The exact LM-fusion gain for Auto-AVSR VSR (with vs without LM) was not verified from the primary table.

## 3. Which word classes context recovers well vs badly

### Takeaway
Direct evidence is thin. Available evidence suggests context reliably restores spelling and compounding, collocations and in-domain terms when the right token is in the N-best list. It is weak for:
- rare named entities missing from the hypotheses (sometimes recovered from world knowledge, sometimes hallucinated);
- turn-initial words and discourse markers;
- low-predictability content words.

### Cited Findings
- Short words, turn-initial words, discourse markers, and doubly confusable words have elevated ASR error rates in English conversational speech. — [Goldwater et al. 2008](https://aclanthology.org/P08-1044/)
- An LLM fixed a compound ("petro chemical" → "petrochemical") and a rare entity ("Sinopec"), but also corrupted a proper name ("ward" → "warde") and deleted a correct sentence-initial word ("Think"). — [HyPoradise](https://arxiv.org/html/2309.15701v1)
- Rare-word GER: prompt-only and N-best baselines gave only modest improvements in WER, CER and recall for rare words. — [arXiv 2505.17410](https://arxiv.org/pdf/2505.17410)
- Only 5% of content words in natural English passages are highly predictable from preceding context. — [Luke & Christianson](https://education.illinois.edu/docs/default-source/edpsy-documents/limits-on-lexical-prediction-during-reading.pdf?sfvrsn=0)

### Inferences
- For ClearWhisper's confidence output, words filled in purely from context should carry low calibrated confidence. This applies especially to content words, numbers and names, because human and LM predictability for these is low. Restored function words that syntax forces (for example a determiner before a noun) can have higher confidence about the slot than about the exact token.

### Gaps
- I found no study quantifying context-recovery accuracy for numbers or digits in English ASR.
- I found no POS-stratified analysis of LLM-GER corrections.

## 4. Human ceiling: English speech-in-noise perception with context

### Takeaway
The SPIN test (Kalikow, Stevens & Elliott 1977) and its revision R-SPIN (Bilger et al. 1984) contrast high-predictability (HP) and low-predictability (LP) sentence-final words in babble noise. Listeners consistently recognise HP words better, and older listeners rely on context more. But "high-predictability" items are less predictable than assumed: only about half of the R-SPIN HP items are rated as highly predictable by older adults, and fewer by younger adults.

### Cited Findings
- SPIN design: Kalikow, Stevens & Elliott (1977), JASA 61(5):1337–1351, "Development of a test of speech intelligibility in noise using sentence materials with controlled word predictability". Eight lists of equal intelligibility, each with 25 HP and 25 LP sentences, presented in babble. The test is used clinically to measure how well a listener exploits context in noise. — [Springer BRM summary](https://link.springer.com/article/10.3758/s13428-011-0063-2); [Nottingham Hearing Sciences blog](https://nottingham.ac.uk/research/groups/hs-predict/blogs/used-to-be-a-dime-now-a-dollar.aspx)
- Predictability problems with R-SPiN (JSLHR 2024):
  - Only about half of the 200 "high-context" R-SPiN items were rated highly predictable by older adults, and fewer by younger adults.
  - Many items were completed with the target word by fewer than 67% of participants.
  - US respondents matched the targets more often than others, i.e. the norms depend on culture and dialect.
  — [JSLHR 2024, 10.1044/2024_JSLHR-23-00615](https://pubs.asha.org/doi/10.1044/2024_JSLHR-23-00615); [Nottingham blog](https://nottingham.ac.uk/research/groups/hs-predict/blogs/used-to-be-a-dime-now-a-dollar.aspx)
- Older listeners, both presbycusic and near-normal hearing, gained more from supportive context than young listeners across SNR-varied babble conditions. — [PubMed 7860836](https://pubmed.ncbi.nlm.nih.gov/7860836/) (as summarised in search results)
- Dubno, Ahlstrom & Horwitz (2000, JASA 107(1):538–546) found better keyword recognition for HP than LP sentences in both young and aged normal-hearing listeners. — [MUSC profile / citation](https://profiles.musc.edu/display/53604); [PMC4610295](https://pmc.ncbi.nlm.nih.gov/articles/PMC4610295)
- 2025 JSLHR: semantic context amplified the benefit from speech "glimpses", but not more so in older adults. Context benefit depends on the degraded word's position in the sentence. — [JSLHR 2025, 10.1044/2025_JSLHR-24-00588](https://pubs.asha.org/doi/pdf/10.1044/2025_JSLHR-24-00588)
- Classic analysis of context effects as a multiplier on recognition probability: Boothroyd & Nittrouer (1988), JASA. — [Boothroyd & Nittrouer 1988 PDF](https://jontalle.web.engr.illinois.edu/uploads/537.F18/\\Papers/BoothroydNittrouer88.pdf)

### Inferences
- Humans demonstrate that sentence context rescues words mostly at intermediate SNRs, where partial acoustic evidence exists. When the acoustic evidence is absent, recovery depends on the word being genuinely predictable, which is uncommon in natural English (see Provo). This supports ClearWhisper's design of fusing partial audio and visual evidence with context, rather than filling words from context alone.
- Because norms vary by culture and dialect (the US vs non-US R-SPiN match rates), an LM's notion of "predictable" will also be dialect-biased.

### Gaps
- I could not retrieve the original numeric HP vs LP percent-correct values at specific SNRs (Kalikow 1977; Bilger 1984; Dubno 2000). The original papers need to be consulted. I did not verify the commonly quoted pattern that HP-LP differences peak around 0 dB signal-to-babble ratio, so it is not stated as fact.

## 5. Dialect and accent disparities in English, and LM "mis-correction"

### Takeaway
English ASR is markedly worse for non-standard varieties:
- In Koenecke et al. (2020), five commercial systems averaged WER 0.35 for Black speakers vs 0.19 for white speakers.
- In HyPoradise, Whisper scored 21.4% WER on CORAAL (African American English) vs 1.8–4.5% on read Standard English.
- GPT-3.5 baselines were 24–29% WER on Indian, Singapore, African and Australian accented CommonVoice.

LLM correction helps accented and dialect speech less (CORAAL −10% at best, worse with full fine-tuning). Instruction-tuned LLMs systematically prefer Standard American English continuations even when the context is AAE, with negative concord the strongest trigger. This is direct evidence of the risk that they "correct" dialect grammar.

### Cited Findings
- **Koenecke et al., PNAS 117(14):7684–7689 (2020).** Amazon, Apple, Google, IBM and Microsoft ASR (tested in 2019) on 19.8 h of matched audio averaged WER 0.35 for Black speakers vs 0.19 for white speakers. Black men had WER 0.41. Over 20% of Black speakers' snippets were "unusable" (WER ≥ 0.5) vs under 2% for white speakers. The authors attribute the gap mainly to acoustic-model rather than language-model differences. (The last point is from the paper; the search summary confirmed the main numbers only.) — [PNAS via PMC7149386](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149386); [Stanford News](https://news.stanford.edu/stories/2020/03/automated-speech-recognition-less-accurate-blacks); [5harad PDF](https://5harad.com/papers/asr-disparities.pdf)
- **Whisper + LLM correction on dialect and accents (HyPoradise).** — [HyPoradise](https://arxiv.org/html/2309.15701v1)
  - CORAAL (AAE): baseline 21.4, H2T-ft 23.1 and 22.9 (worse), H2T-LoRA 19.2 at best.
  - The n-best oracle (21.8) is *worse* than 1-best. The N-best list contains few useful alternatives, so the errors are systematic, not random.
  - Accented CommonVoice with GPT-3.5 ICL: Indian English 28.6 → 24.4 (10-shot); Singapore English 26.4 → 26.5 (0-shot, worse) → 23.7.
- **LLMs and AAE (Wu et al., arXiv 2607.06845, 2026).**
  - Six instruction-tuned open LLMs (14B–70B) consistently prefer Standard American English continuations even when the context is AAE.
  - Syntactic features are the strongest bias triggers, especially negative concord ("ain't nobody").
  - Mitigation by activation steering gave about twice the dialect-matched improvement of the best baseline (prompting, context-aware decoding, LoRA).
  - The authors release the Real-AAE corpus: 17,479 triplets, with native-speaker meaning agreement of 91.3%.

  — [arXiv 2607.06845](https://arxiv.org/abs/2607.06845)
- **Sociophonetic follow-up on the Pacific Northwest English Corpus (2025).** Restates the 35% vs 19% disparity and analyses commercial ASR racial bias sociophonetically. — [arXiv 2510.22495](https://arxiv.org/html/2510.22495v1)

### Inferences
- For ClearWhisper on AMI, many speakers are non-native or regional British English speakers, so the same dynamic applies. A context model trained mostly on standard written English will assign low probability to legitimate non-standard constructions and may push corrections toward the standard form. Safeguards:
  - Gate corrections by acoustic and visual confidence.
  - Never let the LM override high-confidence acoustic evidence.
  - Report LM-filled words separately.

### Gaps
- I found no study measuring how often ASR-correction LLMs specifically normalise AAE features such as habitual "be" or copula deletion in transcripts. The Wu et al. study is about text continuation, not ASR correction.
- I found no evidence for Scottish English or Indian English beyond the CommonVoice accent numbers.

## 6. Risks: LLM correction rewriting meaning and hallucination

### Takeaway
On English benchmarks, LLM correction can:
- make accurate transcripts worse (LibriSpeech test-other 3.7 → 3.8–3.9);
- insert words the speaker never said;
- reduce "lexical fidelity" on AMI meetings.

Separately, Whisper itself hallucinated content in about 1% of 2023 transcriptions, and 38% of those hallucinations contained explicitly harmful content. Hallucinations were more likely when the audio had long non-vocal stretches, which are common in meetings.

### Cited Findings
- **"Careless Whisper" (Koenecke et al., ACM FAccT 2024; arXiv Feb 2024).** — [arXiv 2402.08021](https://arxiv.org/abs/2402.08021); [Cornell Chronicle](https://www.news.cornell.edu/stories/2024/06/ai-speech-text-can-hallucinate-violent-language)
  - About 1% of Whisper transcriptions (mid-2023 API) contained hallucinated phrases or sentences absent from the audio.
  - 38% of those included explicit harms (violence, invented personal information, false authority).
  - Hallucinations disproportionately affected speakers with longer non-vocal durations (people with aphasia).
  - OpenAI's model has since improved and the rate has fallen, according to Koenecke.
- The 1% rate is per segment. A Language Log commentator calculates that a 100-segment recording would have only about a 37% chance of containing no hallucination. This is the blogger's arithmetic, not the paper's. The same post notes the authors found no comparable hallucinations in Google's ASR in 2023. — [Language Log](https://languagelog.ldc.upenn.edu/nll/?p=66682)
- LLM GER over-corrects already-accurate ASR output, sometimes increasing WER. Confidence-guided prompting and confidence filtering are the proposed mitigations. — [Naderi et al., Interspeech 2024, arXiv 2407.21414](https://arxiv.org/abs/2407.21414); [Confidence-Guided Error Correction, arXiv 2509.25048](https://arxiv.org/html/2509.25048v1)
- An LLM corrector can insert words the speaker did not say, which matters when transcripts serve as records such as meeting minutes. — [Ask, Don't Guess, arXiv 2610.24809](https://arxiv.org/pdf/2610.24809)
- On AMI, unconstrained LLM post-processing reduced repetitions but often compromised lexical fidelity. — [FGCS 2026](https://www.iris.unisa.it/retrieve/4256f0e6-bbc4-4c15-aced-dd32e2d78a60/1-s2.0-S0167739X26002827-main.pdf)
- HyPoradise example: a correct word was deleted and a proper name was respelled. — [HyPoradise](https://arxiv.org/html/2309.15701v1)

### Inferences
- In ClearWhisper, the word-level confidence should explicitly separate three sources:
  1. words with acoustic support;
  2. words with visual (lip) support;
  3. words inferred only from context.

  The third category should be calibrated against held-out AMI data. Benchmark evidence suggests its precision is far lower than that of acoustically supported words, especially in conversational and dialect speech.
- Long silences and crosstalk in AMI are exactly the conditions under which Whisper hallucinates. Voice activity detection gating and visual speech activity, such as lip motion, can serve as a hallucination check.

### Gaps
- I found no published hallucination *rate* for LLM-based GER on English benchmarks (as opposed to WER deltas).
- I found no up-to-date (2025–2026) measurement of Whisper large-v3 or turbo hallucination rates on AMI.
