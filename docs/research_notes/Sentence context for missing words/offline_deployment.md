# Offline / Air-Gapped Deployment of Context-Based ASR Error Correction (English, Chinese varieties, Indian languages)

Scope: the local and offline side only. That means runtimes, offline install practice, candidate models and licences, speech-side models, hardware and speed, licensing and security for air-gapped use, and published on-device correction work. Accuracy and per-language evidence are covered by other researchers. Research date: 2026-12-17. Search-tool budget was limited (about 20 calls), so several items are flagged as unverified.

---

## 1. Local runtimes and offline install practice

### Takeaway
llama.cpp/GGUF (and Ollama, which wraps it) and Apple's MLX/mlx-lm are the practical runtimes on an Apple Silicon Mac. llama.cpp also covers plain x86 CPU on Linux and Windows. Hugging Face tooling can be forced fully offline with `HF_HUB_OFFLINE=1`, which also disables telemetry. Ollama has a documented `OLLAMA_NO_CLOUD=1` switch, but its desktop app's update checks are only documented by third parties.

### Cited Findings
- llama.cpp keeps an official community benchmark thread, "Performance of llama.cpp on Apple Silicon M-series" (GitHub Discussion #4167). It reports prompt processing (PP512) and generation (TG128) for Llama-2-7B in F16, Q8_0 and Q4_0 on Metal, using baseline build 8e672ef (build 1550, 21 Nov 2023). — [llama.cpp Discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)
- Memory bandwidth is the main predictor of generation speed on Apple Silicon, and the #4167 table bears this out (TG scales with GB/s). — [llama.cpp #4167](https://github.com/ggml-org/llama.cpp/discussions/4167); [Medium analysis (secondary)](https://medium.com/@andreask_75652/thoughts-on-apple-silicon-performance-for-local-llms-3ef0a50e08bd)
- **MLX vs llama.cpp:** no controlled head-to-head was found. The secondary reports conflict:
  - One M4 Max test of Qwen3.5-35B-A3B had mlx-lm at 131.8 tok/s against 72 tok/s for raw llama.cpp, but with mismatched quantisations.
  - An M4 24 GB Mac mini running Qwen3.5-9B 4-bit had mlx-lm at 21.3 tok/s against 17.1 tok/s for Ollama's GGUF path. In one run, Ollama's default tag reached 27.3.
  - A gist on Qwen3-30B-A3B MoE found Ollama faster than MLX at short prompts (about 91 vs 68 tok/s).
  - All of these are blog or gist sources, not peer-reviewed. — [terminalbytes 2026 comparison](https://terminalbytes.com/ollama-vs-llama-cpp-vs-mlx-mac-2026/); [computingforgeeks](https://computingforgeeks.com/ollama-lm-studio-mlx-mac/); [gist awni](https://gist.github.com/awni/c1790e4c3a39be6e8f1c4afd42423d2d); [towardsai "MLX 3x faster until 40k context"](https://pub.towardsai.net/apples-mlx-runs-local-llms-3x-faster-than-llama-cpp-until-your-context-hits-40k-715ec441afbb)
- vLLM has no native Metal backend on Apple Silicon (only the community projects vllm-metal and vllm-mlx exist), so vLLM is a Linux/CUDA option. — [markaicode (secondary)](https://markaicode.com/benchmarks/vllm-qwen-3-m4-max-throughput-benchmark/)
- **Hugging Face offline mode:**
  - `HF_HUB_OFFLINE=1` stops all HTTP calls and uses only cached files. HfApi calls raise `OfflineModeIsEnabled`.
  - Telemetry is also disabled whenever `HF_HUB_OFFLINE=1` is set. `HF_HUB_DISABLE_TELEMETRY=1` (or `DO_NOT_TRACK`) disables telemetry across transformers, diffusers and gradio.
  - True values are "1", "ON", "YES" or "TRUE", case-insensitive.
  - — [huggingface_hub env-var docs v1.1.1](https://huggingface.co/docs/huggingface_hub/v1.1.1/en/package_reference/environment_variables)
- `HF_HUB_OFFLINE` falls back to the legacy `TRANSFORMERS_OFFLINE`. The variables are read at import time, so they must be set before importing. This comes from a third-party mirror of `constants.py` and DeepWiki, so verify it against the current source. — [constants.py mirror](https://huggingface.co/spaces/yangheng/Super-Resolution-Anime-Diffusion/blob/main/huggingface_hub/constants.py); [DeepWiki](https://deepwiki.com/huggingface/huggingface_hub/10-configuration-and-environment-variables)
- **Ollama:** the official FAQ documents disabling cloud features with `OLLAMA_NO_CLOUD=1` or `"disable_ollama_cloud": true` in `~/.ollama/server.json`, which removes cloud models and web search. — [Ollama FAQ](https://docs.ollama.com/faq)
- A third-party audit (July 2026) reports that the Ollama desktop tray app checks ollama.com for updates about hourly, while the Linux/CLI build has no updater. Its suggested workaround is headless `ollama serve` or a firewall rule. **Unverified** against Ollama's source. — [d-central.tech telemetry audit](https://d-central.tech/local-ai-telemetry-audit/)
- The usual air-gapped Ollama procedure is to copy the installer and the `~/.ollama` model directory to the target machine. Every model update then becomes a manual transfer. — [positioniseverything guide (secondary)](https://www.positioniseverything.net/using-ollama-offline-safe-model-updates-air-gapped-imports-and-rollback/)
- Open WebUI documents an offline mode and `ENABLE_VERSION_UPDATE_CHECK`. This shows what a documented phone-home control looks like. — [Open WebUI offline mode](https://docs.openwebui.com/tutorials/maintenance/offline-mode.md)
- **KenLM:**
  - Builds with CMake on Linux, OS X, Cygwin and MinGW.
  - `lmplz` estimation runs on disk "using an amount of memory that you specify".
  - The Python module installs with `pip install https://github.com/kpu/kenlm/archive/master.zip`, and `MAX_ORDER` sets the maximum n-gram order.
  - The repo lists both LGPL-2.1 and GPL-3.0 licence files and does not say which covers what.
  - — [kpu/kenlm GitHub](https://github.com/kpu/kenlm)

### Inferences
- **Recommended offline pattern for ClearWhisper:**
  1. On a connected machine, `pip download -r requirements.txt -d wheelhouse/` for each target platform and Python version. Then `pip install --no-index --find-links wheelhouse/` on the air-gapped box.
  2. Fetch models with `huggingface-cli download <repo> --revision <commit-sha>`, pinning the commit hash.
  3. Record SHA-256 for every weight file, and check it with `shasum -a 256` before use. The Hub shows LFS SHA-256 per file.
  4. Set `HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` in the process environment before any import.
  5. Load models by local path.
  These are standard pip and huggingface_hub practices. I did not fetch the specific doc pages for `pip download` or `huggingface-cli download`, so cite the official pip and huggingface_hub docs when writing this up.
- KenLM's `pip install` from a GitHub zip needs network access and a compiler. For air-gapped installs, build a wheel ahead of time per platform and put it in the wheelhouse.
- llama.cpp (via `llama-cpp-python` or the `llama-server` binary) is the most portable single runtime across macOS, Linux and Windows CPU. MLX is Mac-only but may be faster on M-series. A thin abstraction that supports both is sensible.
- CTranslate2 is already a dependency through faster-whisper. It also runs some decoder LLMs and encoder models (it supports Llama/Mistral/Qwen-style and BERT architectures). This was **not verified** in this session, so check the CTranslate2 "supported models" doc for the current list.

### Gaps
- No primary source fetched for ONNX Runtime GenAI or CTranslate2 LLM support lists and speeds.
- Ollama's update-check behaviour is not confirmed from official docs or source.
- LM Studio telemetry was not checked.
- No mlx-lm vs llama.cpp benchmark with matched quantisation on a base M-series chip was found.

---

## 2. Candidate open-weight models: sizes and licences

### Takeaway
- **Qwen3, dense 0.6B to 32B, Apache-2.0, 119 languages and dialects:** the strongest single multilingual family for Chinese plus English plus Indic in a permissive licence.
- **Indic-specific options:** Sarvam-M (24B, Apache-2.0, but too large for most laptops) and Sarvam-1 (about 2B, **non-commercial**).
- **Masked LMs for word filling:** IndicBERT v2 (MIT, 24 languages) and MuRIL (17 Indian languages plus transliterated text, Apache-2.0 per mirror).
- **Cantonese:** Qwen2.5-based fine-tunes exist (hon9kon9ize CantoneseLLM, YueTung).

### Cited Findings
- **Qwen3**
  - Dense models are 0.6B, 1.7B, 4B, 8B, 14B and 32B. MoE models are 30B-A3B and 235B-A22B. All are Apache-2.0.
  - Language support grew from 29 (Qwen2.5) to 119 languages and dialects.
  - Context is 32K for the 0.6B, 1.7B and 4B models and 128K for the larger ones.
  - — [Qwen3 blog](https://qwenlm.github.io/blog/qwen3/); [Qwen3 Technical Report arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [Alibaba announcement](https://www.alibabagroup.com/document-1853940226976645120)
- **Sarvam-1**
  - Text described as "a 2-billion parameter language model", though the Hub metadata shows "3B params" (BF16 safetensors).
  - Covers 10 Indic languages (bn, gu, hi, kn, ml, mr, or, pa, ta, te) plus English. **Urdu is not included.**
  - Tokenizer fertility is 1.4–2.1, which the card says is 2–4x more efficient than existing multilingual models.
  - It is a base text-completion model, not a chat model.
  - **Licence: Sarvam non-commercial licence.**
  - Benchmarks include translated MMLU 44.44 and Flores en→Indic 39.83 chrF++.
  - — [HF sarvamai/sarvam-1](https://huggingface.co/sarvamai/sarvam-1)
  - Licence conflict: India's AIKosh registry lists CC BY-SA 4.0 for the same model. Treat the HF LICENSE file as authoritative. — [AIKosh sarvam1](https://aikosh.indiaai.gov.in/home/models/details/sarvam1.html)
  - A community GGUF conversion exists. — [QuantFactory/sarvam-1-GGUF](https://huggingface.co/QuantFactory/sarvam-1-GGUF)
- **Sarvam-M**
  - About 24B parameters (NVIDIA lists 23.6B).
  - Fine-tuned from Mistral-Small-3.1-24B-Base-2503, licensed Apache-2.0 on HF.
  - NVIDIA's hosted copy is under the NVIDIA Community Model License. That applies to NVIDIA's hosted copy, not to the HF weights.
  - — [HF sarvamai/sarvam-m](https://huggingface.co/sarvamai/sarvam-m); [Sarvam blog](https://sarvam.ai/blogs/sarvam-m); [NVIDIA model card](https://build.nvidia.com/sarvamai/sarvam-m/modelcard)
- **IndicBERT v2 (MLM-only)** is a fill-mask model under MIT, pretrained on IndicCorp v2 (20.9B tokens) covering 24 constitutionally recognised languages. — [HF ai4bharat/IndicBERTv2-MLM-only](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only/tree/main); [collection](https://huggingface.co/collections/ai4bharat/indicbert-v2)
- **MuRIL**
  - A BERT model trained with MLM and whole-word masking on 17 Indian languages and their transliterated counterparts, which is relevant to romanised Hinglish.
  - The MLM head was released for masked-word prediction.
  - Licence is Apache-2.0 according to an unofficial mirror. The official card licence was not confirmed.
  - — [MuRIL paper arXiv 2103.10730](https://arxiv.org/abs/2103.10730v2); [google/muril-large-cased](https://huggingface.co/google/muril-large-cased/blob/main/README.md?code=true); [mirror](https://huggingface.co/monsoon-nlp/muril-adapted-local/blob/main/README.md)
- **Cantonese**
  - hon9kon9ize CantoneseLLM v1.0 72B was continued-pretrained from Qwen2.5-72B on 600M Hong Kong news articles and Cantonese web text, then instruction-tuned on 75k pairs.
  - The 7B chat variant (based on Qwen2.5-7B) is Apache-2.0. A 32B chat model is also available.
  - — [CantoneseLLM-v1.0-72B](https://huggingface.co/hon9kon9ize/CantoneseLLM-v1.0-72B); [CantoneseLLMChat-v1.0-32B](https://huggingface.co/hon9kon9ize/CantoneseLLMChat-v1.0-32B); [7B listing](https://featherless.ai/models/hon9kon9ize/CantoneseLLMChat-v1.0-7B)
  - YueTung (CUHK/HKU) is Qwen2.5-7B continued-pretrained on YueData (LIHKG, OpenRice, and similar sources). Its authors claim SOTA on Cantonese benchmarks. — [arXiv 2503.03702](https://arxiv.org/html/2503.03702v1); [EMNLP 2025 paper](https://i2.cs.hku.hk/~cwu/papers/jyjiang-emnlp25.pdf)
  - HKGAI-V1 (HKUST) is built on the DeepSeek architecture. Weight availability is not stated. — [arXiv 2507.11502](https://arxiv.org/abs/2507.11502v1)
- **Gemma terms**
  - The Gemma terms incorporate a Prohibited Use Policy.
  - Google reserves the right to "restrict (remotely or otherwise)" usage it believes violates the agreement.
  - Restrictions on derivatives and distillation flow downstream.
  - Gemma 4 has a separate licence.
  - — [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- **Llama terms:** Meta's Llama 3 licence bars deployment by companies with more than 700M monthly users and restricts using outputs to improve non-Llama models, as reported by TechCrunch. The Llama 3.2-specific text was not fetched. — [TechCrunch](https://techcrunch.com/?p=2980685)

### Inferences
- **Practical default tiers for ClearWhisper:**
  - Qwen3-1.7B or 4B (Apache-2.0) as a light generative corrector.
  - Qwen3-8B as a "quality" tier.
  - IndicBERT v2 / MuRIL / XLM-R-class masked LMs for cheap single-slot fill-ins in Indic languages.
  - KenLM n-grams for very cheap rescoring.
  The other research streams should confirm per-language quality. Qwen's Indic quality in particular is not established here.
- Sarvam-1's non-commercial licence and lack of Urdu limit it to research use. Sarvam-M (24B) needs about 14 GB or more at 4-bit (see section 4), which is out of reach for 8–16 GB Macs.
- Gemma's "remote restriction" clause is not technically enforceable on an air-gapped box, but it remains a contractual term to note in licence review.

### Gaps
- Not verified this session:
  - Llama 3.2 licence text, including the EU restriction on multimodal models.
  - Gemma 3 sizes.
  - Mistral small model licences.
  - Phi-4-mini licence (believed MIT, unverified).
  - Yi, DeepSeek-distill and GLM-4 licences.
  - Chinese masked LMs (bert-base-chinese, MacBERT): sizes and licences.
  - AI4Bharat Airavata, IndicBART, Krutrim, BharatGPT, OpenHathi and Navarasa: licences and sizes.
  - Wikipedia dumps (CC BY-SA), IndicCorp, CC-100 and WuDaoCorpora: licences and access terms for building offline n-gram LMs.
- No primary-source measurement of Qwen3 quality on Hindi, Tamil, Bengali and other Indic languages was gathered here.

---

## 3. Speech-side offline models

### Takeaway
- **Whisper large-v3-turbo** (809M, MIT, 99 languages): the general baseline.
- **AI4Bharat IndicConformer 600M multilingual** (MIT, 22 scheduled Indian languages): the Indic-specific option.
- **SenseVoice-Small** (FunASR): covers Mandarin, Cantonese (`yue`), English, Japanese and Korean, under a custom FunASR Model Licence rather than MIT.
- **Qwen2-Audio-7B-Instruct:** Apache-2.0.

### Cited Findings
- whisper-large-v3-turbo is MIT, 809M parameters, pruned from large-v3 by cutting decoder layers from 32 to 4. The card claims it is "way faster, at the expense of a minor quality degradation" and tags 99 languages. — [HF openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
- **IndicConformer 600M multilingual**
  - A hybrid CTC+RNNT Conformer for the 22 scheduled Indian languages, licensed MIT on its HF card and GitHub.
  - The older `ai4bharat/IndicConformer` repo is tagged CC-BY-4.0, so check the specific repo.
  - — [HF ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual); [GitHub IndicConformerASR](https://github.com/AI4Bharat/IndicConformerASR); [ai4bharat/IndicConformer tree](https://huggingface.co/ai4bharat/IndicConformer/tree/main)
- **SenseVoice-Small**
  - Supports zh, en, yue (Cantonese), ja and ko with auto language detection.
  - The weights' HF licence is "other", pointing to the FunASR MODEL_LICENSE. The repository code is MIT.
  - A repackager says FunASR Model License v1.1 permits commercial use. **Unverified** against the upstream text.
  - It runs locally through FunASR and funasr-onnx.
  - — [HF FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall); [GitHub SenseVoice](https://github.com/FunAudioLLM/SenseVoice); [OpenASR repack](https://huggingface.co/OpenASR/sensevoice-small)
- Qwen2-Audio-7B and Qwen2-Audio-7B-Instruct are Apache-2.0, and GGUF and MNN conversions exist. — [HF Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct); [vokra GGUF](https://huggingface.co/vokra/qwen2-audio-7b-instruct)

### Inferences
- IndicConformer is NeMo-based. Running it offline on a Mac probably needs NeMo or an ONNX export, which is a heavier dependency than faster-whisper. This is unverified, so check the repo's ONNX instructions.
- SenseVoice outputs non-autoregressive CTC-style tokens. Its per-token posteriors could feed the same confidence pipeline.

### Gaps
- Not fetched: IndicWhisper (Vistaar) licence and size, Paraformer licence, and Whisper large-v3 vs turbo WER on Indic and Cantonese.
- Not fetched: the FunASR MODEL_LICENSE text itself.

---

## 4. Hardware needs and speed

### Takeaway
On Apple Silicon, generation speed for a 7B model at Q4 ranges from about 14 tok/s on a base M1 to about 83 tok/s on an M4 Max (40-core). Prompt processing runs at about 110–900 tok/s. Correcting one sentence with a 7B model at 4-bit is therefore about 1–3 s on base M-series chips and well under 1 s on Max chips. 1–4B models are proportionally faster. Plain x86 CPU manages roughly 2–16 tok/s for 7B Q4, depending heavily on RAM bandwidth.

### Cited Findings
- **Apple Silicon, Llama-2-7B Q4_0 on Metal** (TG = generation, PP = prompt processing, both in tok/s; build 1550):

| Chip | Bandwidth (GB/s) | TG Q4_0 | TG Q8_0 | PP Q4_0 |
|---|---|---|---|---|
| M1 (8-core GPU) | 68 | 14.15 | 7.91 | 117.96 |
| M1 Pro (16-core) | 200 | 36.41 | — | — |
| M1 Max (32-core) | 400 | 61.19 | — | — |
| M2 (10-core) | 100 | 21.91 | — | — |
| M3 (10-core) | 100 | 21.34 | — | 186.75 |
| M3 Max (40-core) | 400 | 66.31 | — | — |
| M4 (10-core) | 120 | 24.11 | 13.54 | 221.29 |
| M4 Pro (20-core) | 273 | 50.74 | — | — |
| M4 Max (40-core) | 546 | 83.06 | 54.05 | 885.68 |
| M2 Ultra (76-core) | 800 | 94.27 | — | 1238.48 |

  F16 7B generation is about 7.4 tok/s on an M4 and 31.6 tok/s on an M4 Max. — [llama.cpp #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)
- **x86 CPU-only, llama-2-7B Q4_0:**
  - About 1.9–2.5 tok/s on small older machines and about 5.6 tok/s on a Lenovo laptop (4 threads). — [mgroeber legacy hardware benchmark](https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html)
  - About 31–32 tok/s on a Threadripper PRO 7995WX. — [OpenBenchmarking](https://openbenchmarking.org/test/pts/llama-cpp&eval=6ec440762e0ebc1af4c8a53ca2fae5a7403dd9fd)
  - About 16 tok/s on a run labelled for a consumer Ryzen, with an ambiguous mapping to the configuration. — [OpenBenchmarking result](https://openbenchmarking.org/result/2401115-PTS-LLAMARYZ22&export=html)
  - A guide estimates 10–15 tok/s for a DDR5 Ryzen 7 or i7. That is an estimate, not a measurement. — [insiderllm](https://insiderllm.com/pdfs/cpu-only-llms-what-actually-works.pdf)
  - The llama.cpp CPU performance thread: [#3167](https://github.com/ggml-org/llama.cpp/discussions/3167).
- AMD's ZenDNN backend reports up to 4.5x prompt processing speed for llama.cpp on EPYC (2026). — [AMD article](https://www.amd.com/en/developer/resources/technical-articles/2026/llama-cpp-on-amd-epyc.html)
- **MLX on Qwen-class models (secondary sources):** Qwen3.5-9B 4-bit ran at 21.3 tok/s with mlx-lm on an M4 24 GB Mac mini. Qwen3.5-35B-A3B MoE ran at 131.8 tok/s with mlx-lm on an M4 Max. — [terminalbytes](https://terminalbytes.com/ollama-vs-llama-cpp-vs-mlx-mac-2026/); [computingforgeeks](https://computingforgeeks.com/ollama-lm-studio-mlx-mac/)

### Inferences
- **RAM rule of thumb (my arithmetic, not a cited measurement):** weights take about params × bits ÷ 8, plus 10–20% for KV cache and runtime at short context.

| Model size | 4-bit | 8-bit |
|---|---|---|
| 1B | ~0.7 GB | ~1.2 GB |
| 3–4B | ~2–2.5 GB | ~4 GB |
| 7–8B | ~4.5–5 GB | ~8.5 GB |
| 14B | ~8.5–9 GB | ~15 GB |
| 24B (Sarvam-M) | ~14 GB | — |

  On a 16 GB Mac that is also running faster-whisper and Auto-AVSR, 14B at 4-bit is the practical ceiling. 8B is comfortable.
- **Per-sentence latency estimate (from the table above):**
  - A correction prompt of about 150 tokens (n-best or confidence-tagged sentence plus instructions) and about 30 output tokens.
  - On an M4 base with 7B Q4: roughly 150/221 + 30/24 ≈ 0.7 + 1.25 ≈ 2 s.
  - On an M4 Max: about 0.2 + 0.36 ≈ 0.6 s.
  - A 1.7B model should be about 3–4x faster, by bandwidth scaling.
  - For x86 at about 5–15 tok/s, 7B correction takes about 3–8 s per sentence. Only flagged low-confidence sentences should be sent.
- Masked-LM fill-in (BERT-base or IndicBERT, about 110–280M parameters) needs only one forward pass per candidate slot. It should take milliseconds to tens of milliseconds on CPU. Unmeasured here.
- Generation is bandwidth-bound, so Q4 roughly doubles speed over Q8 (the #4167 table shows about 24 vs 13.5 tok/s on an M4). This makes 4-bit the default for 7B+ models on base Macs.

### Gaps
- No measured energy per token or per sentence for Apple Silicon or x86 was found.
- No published measurements of Qwen3 1.7B/4B/8B GGUF on base M-series chips were gathered.
- No benchmark specifically for per-sentence ASR correction latency on local hardware was found.

---

## 5. Licensing, provenance and supply-chain security for air-gapped use

### Takeaway
Prefer Apache-2.0 or MIT weights (Qwen3, Qwen2-Audio, Sarvam-M, Whisper, IndicConformer, IndicBERT v2) in safetensors or GGUF form, pinned by commit and SHA-256. Some government buyers ban DeepSeek products, and a 2026 DHS order requires their removal. That creates a provenance concern for Chinese-origin models even when run locally. Pickle checkpoints are the main code-execution risk.

### Cited Findings
- **Provenance and government bans:**
  - Texas (Jan 2025) and New York (10 Feb 2025) banned DeepSeek on government devices. — [NY Governor release](https://www.governor.ny.gov/news/governor-hochul-issues-statewide-ban-deepseek-artificial-intelligence-government-devices-and); [Texas](https://www.clickondetroit.com/news/politics/2025/01/31/texas-governor-orders-ban-on-deepseek-rednote-for-government-devices/)
  - DISA, the Navy and Commerce bureaus also restricted it in 2025. — [TechCrunch](https://techcrunch.com/2025/02/03/deepseek-the-countries-and-agencies-that-have-banned-the-ai-companys-tech); [Engadget](https://www.engadget.com/ai/commerce-department-divisions-reportedly-ban-deepseek-from-government-devices-140916241.html)
  - One source counts at least 17 states. — [BGR](https://bgr.com/2014815/deepseek-illegal-us-states)
  - On 19 Oct 2026, DHS ordered US civilian agencies to remove DeepSeek products and third-party services built on the model, and barred new purchases, citing possible "transfer of sensitive data to the PRC". The article does not say whether locally run open weights are covered, and it does not mention Qwen. — [Decrypt](https://decrypt.co/381347/us-orders-civilian-agencies-rip-deepseek-out-government-systems)
  - HKGAI-V1, a Cantonese model, is built on the DeepSeek architecture. — [arXiv 2507.11502](https://arxiv.org/abs/2507.11502v1)
- **Pickle and safetensors:**
  - About 95% of malicious models seen on HF are pickle-based (PyTorch). Safetensors stores only tensors and runs no code on load.
  - About 44.9% of repos still contain pickle models (PickleBall, 2025).
  - picklescan was evaded in Jan 2025 by 7z-compressed and broken pickle streams. CVE-2025-71325 was fixed in picklescan 0.0.27.
  - HF's scanner (pickle import check plus ClamAV) does not block unsafe models.
  - — [HF pickle security docs](https://huggingface.co/docs/hub/security-pickle); [PickleBall arXiv 2508.15987](https://arxiv.org/pdf/2508.15987); [SafePickle arXiv 2602.19818](https://arxiv.org/html/2602.19818v1); [Trail of Bits Fickling](https://blog.trailofbits.com/2025/09/16/ficklings-new-ai/ml-pickle-file-scanner/); [Models Are Codes arXiv 2409.09368](https://arxiv.org/pdf/2409.09368)
- Ollama can disable cloud features with `OLLAMA_NO_CLOUD=1`. — [Ollama FAQ](https://docs.ollama.com/faq)

### Inferences
- **Offer a non-Chinese-origin model path** for deployments where provenance matters, for example a Gemma, Llama, Mistral, Phi, Sarvam-M or IndicBERT tier. Qwen and DeepSeek-derived models would be an opt-in. Running weights air-gapped removes the data-exfiltration path the bans cite, but some procurement rules are origin-based rather than behaviour-based.
- **Load only safetensors (HF/MLX) or GGUF.** In transformers, pass `use_safetensors=True`. Refuse `.bin`/`.pt`/`.pkl`, or load them only with `torch.load(weights_only=True)`. The `weights_only` flag is not cited this session; check the PyTorch docs.
- GGUF parsers have had memory-safety bugs in the past. Pin llama.cpp versions. Not verified this session.
- Export controls: I found no evidence that downloading open weights is export-controlled for these model sizes. Not researched in depth.

### Gaps
- No primary text fetched for current US export-control rules on model weights (BIS AI diffusion rule status in 2026).
- Indian or Chinese restrictions on importing or using foreign models were not checked.
- GGUF/llama.cpp CVE history was not checked.

---

## 6. Published on-device / edge ASR error correction work

### Takeaway
Little work specifically targets on-device generative error correction (GER). The clearest evidence is that compact specialised correctors can match or beat LLM correctors on English at about 15x fewer parameters. One industrial paper shows a quantised small LM correcting on-device. I found no published numbers for on-device correction in Chinese or Indic languages.

### Cited Findings
- Gu, Likhomanenko, Bai, McDermott, Collobert and Jaitly, "Revisiting ASR Error Correction with Specialized Models" (arXiv 2405.15216, revised version dated 2026):
  - A compact seq2seq corrector with "correction-first decoding" that rescores candidates using ASR acoustic scores.
  - 15x fewer parameters than the LLMs it is compared with.
  - Reaches 1.5% / 3.3% WER on LibriSpeech test-clean / test-other.
  - Motivated by the latency and hallucination concerns of LLM correctors. No latency numbers in the abstract.
  - — [arXiv 2405.15216](https://arxiv.org/abs/2405.15216); [HTML v2](https://arxiv.org/html/2405.15216v2)
- A quantised small LM trained on a domain defect ontology corrects industrial transcripts "on-device", with F1 of 87.04% (Italian) and 91.25% (English) on a synthetic test set. Published by SCITEPRESS in 2025, not arXiv. — [SCITEPRESS 2025](https://scitepress.org/publishedPapers/2025/137042/pdf/index.html)
- FlanEC uses Flan-T5 (small encoder-decoder models) for post-ASR generative correction, built for the GenSEC challenge. — [arXiv 2501.12979](https://huggingface.co/papers/2501.12979.md)
- Related work not specifically about on-device use:
  - GEC-RAG: retrieval-augmented GER. — [arXiv 2501.10734](https://arxiv.org/html/2501.10734v1)
  - Phonetic-context LLM correction of rare words (English and Japanese, Interspeech 2025). — [arXiv 2505.17410](https://arxiv.org/abs/2505.17410)
  - Low-resource GER contamination study (West Frisian). — [arXiv 2605.19711](https://arxiv.org/html/2605.19711)

### Inferences
- For ClearWhisper, a small seq2seq corrector (Flan-T5 or mT5 class), or a 1–4B LLM constrained to rescore an n-best list or confidence-flagged slots, matches the "specialised compact model" result better than free-form generation by a 7B+ LLM. It is also cheaper offline and less prone to hallucination.

### Gaps
- No on-device or edge GER evaluation was found for Mandarin, Cantonese or Indic languages.
- No direct study was found comparing quantised (Q4) small LLM correctors with cloud LLMs (GPT-4-class) on WER. The other researchers' accuracy notes may cover cloud-LLM GER numbers.
- No paper on distilling LLM correctors into small on-device models was retrieved this session.
