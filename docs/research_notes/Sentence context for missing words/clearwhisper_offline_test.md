# ClearWhisper offline test (measured locally, 2026-12-17)

Source: hands-on test on the project's own Mac (Apple Silicon), not a publication.

- Network fully blocked with a macOS sandbox profile (`sandbox-exec`, deny all outbound IP and DNS; `curl https://huggingface.co` failed with "Could not resolve host").
- Full pipeline (`clearwhisper.py --lips on --speakers`, Whisper small, wav2vec2 alignment, MediaPipe face tracking, Auto-AVSR lip reading, SpeechBrain ECAPA speakers) on a 3 s GRID clip:
  - With `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`: ran in 10 s, exit 0, output identical to the online run.
  - Without those variables: still succeeded, but took 79 s, because Hugging Face libraries retried network lookups before falling back to the local cache.
- Conclusion: the current pipeline already runs air-gapped once models are cached; setting the offline variables (or making offline the default) avoids the retry delay. A context-correction stage would add one more local model (e.g. a GGUF/MLX LLM or a KenLM n-gram file) that must be copied in the same way.
- Models that must be present locally: Whisper small (CTranslate2), facebook/wav2vec2-base-960h, speechbrain/spkrec-ecapa-voxceleb, MediaPipe face_landmarker.task, Auto-AVSR weights + mean face, plus the fitted confidence JSON files. Total roughly 2 GB.
