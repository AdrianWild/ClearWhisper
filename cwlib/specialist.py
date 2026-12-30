"""Speech models used for languages the shipped Whisper small model does not cover.

Whisper fine-tunes are converted once into the faster-whisper format, so word
times come from the same decoder as the other languages. Wav2Vec2 and MMS
models return one timed word, or a short run of words, from the sound.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .asr import SR, load_model, transcribe
from .languages import Language

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models" / "lang"


def _note(progress, fraction: float) -> None:
    # Report progress only when the caller asked for it.
    """Report progress when the caller asked for it."""
    if progress:
        progress(max(0.0, min(1.0, float(fraction))))


# Inference files only. Some repos also store optimizer states and old checkpoints.
_WHISPER_FILES = (
    "*.json", "*.txt", "*.safetensors", "*.bin", "*.model",
    "vocab.json", "merges.txt", "tokenizer.json",
)
_SKIP = ("checkpoint-*", "runs/*", "optimizer*", "rng_state*", "scheduler*", "trainer_state*")


def _have(folder: Path, names: tuple[str, ...]) -> bool:
    """Return whether the folder holds every named file."""
    return folder.is_dir() and all((folder / name).exists() for name in names)


def _snapshot(repo: str, folder: Path, allow: tuple[str, ...] | None = None) -> Path:
    """Download the model files into the folder."""
    from huggingface_hub import snapshot_download

    folder.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo,
        local_dir=str(folder),
        allow_patterns=list(allow) if allow else None,
        ignore_patterns=list(_SKIP),
    )
    return folder


def _ensure_whisper_files(model_dir: Path) -> None:
    """Some checkpoints ship weights only, or a processor file under another name."""
    processor = model_dir / "processor_config.json"
    preprocessor = model_dir / "preprocessor_config.json"
    # Some checkpoints name the preprocessor file processor_config.json.
    if processor.exists() and not preprocessor.exists():
        preprocessor.write_bytes(processor.read_bytes())
    needed = ("tokenizer.json", "preprocessor_config.json")
    # The converted model already has the files the decoder needs.
    if all((model_dir / name).exists() for name in needed):
        return
    shared = CACHE / "whisper-small-files"
    # Download the shared Whisper files once, then copy any that this checkpoint lacks.
    if not _have(shared, ("tokenizer.json", "preprocessor_config.json")):
        _snapshot("openai/whisper-small", shared, (
            "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
            "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json",
            "special_tokens_map.json",
        ))
    # Copy each tokenizer file that the snapshot holds.
    for name in (
        "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
        "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json",
        "special_tokens_map.json",
    ):
        source, destination = shared / name, model_dir / name
        # Copy a shared file only when this checkpoint does not already have it.
        if source.exists() and not destination.exists():
            destination.write_bytes(source.read_bytes())


def converted_dir(language: Language) -> Path:
    """Return the converted model folder, converting it when needed."""
    converted = CACHE / f"{language.code}-ct2"
    # A previous conversion is reused.
    if (converted / "model.bin").exists():
        return converted
    source = CACHE / f"{language.code}-hf"
    weights = any(source.glob("*.safetensors")) or any(source.glob("pytorch_model*.bin")) or (source / "model.safetensors").exists()
    # Download the checkpoint when the config or the weights are missing.
    if not (source / "config.json").exists() or not weights:
        _snapshot(language.repo, source, _WHISPER_FILES)
    _ensure_whisper_files(source)
    from ctranslate2.converters import TransformersConverter

    converted.mkdir(parents=True, exist_ok=True)
    TransformersConverter(str(source)).convert(str(converted), quantization="int8", force=True)
    return converted


def _use_full_whisper_window(model) -> None:
    """Let a fine-tune write up to the rest of the 448-token window.

    faster-whisper passes max_length 448. CTranslate2 then keeps half of that,
    so generation stops at 224 tokens. That is the usual Whisper limit, and it
    is enough for the shipped languages. A Tibetan syllable often takes several
    tokens, and many of those sentences need more than 224 tokens. Asking for
    twice the remaining room lets the fine-tune use the rest of the window.
    The shipped Whisper model is not changed here.
    """
    original = model.generate_with_fallback
    window = model.max_length

    def generate_with_fallback(encoder_output, prompt, tokenizer, options):
        """Ask the decoder for the rest of the window, then restore the usual limit."""
        # generate_with_fallback passes self.max_length to CTranslate2.
        # Raising it for this call makes CTranslate2 keep half of the larger
        # number. One position is left free, because word alignment cannot
        # read position 448.
        room = max(1, window - len(prompt) - 1)
        model.max_length = room * 2
        try:
            return original(encoder_output, prompt, tokenizer, options)
        finally:
            model.max_length = window

    model.generate_with_fallback = generate_with_fallback


def _whisper_model(language: Language):
    """Load the converted Whisper model for this language."""
    path = converted_dir(language)
    model = load_model(str(path))
    _use_full_whisper_window(model)
    return model


def _keep_whisper_words(segments: list[dict]) -> list[dict]:
    """Drop a broken last character, and stamp words when Whisper returned none.

    A decode that stops inside a character can end with U+FFFD. Tibetan is
    written without spaces, and faster-whisper then often returns the sentence
    with no word times. The review window reads the word list, so those
    syllables are stamped across the segment.
    """
    kept = []
    # Each segment keeps its cleaned text, and its words when Whisper returned them.
    for segment in segments:
        text = segment["text"].replace("\ufffd", "").strip()
        words = []
        # Drop a broken character from each word, and drop a word that becomes empty.
        for word in segment["words"]:
            cleaned = word["word"].replace("\ufffd", "").strip()
            if cleaned:
                words.append({**word, "word": cleaned})
        # A sentence with no word times is stamped across the segment.
        if text and not words:
            probability = max(0.0, min(1.0, float(np.exp(segment["avg_logprob"]))))
            words = _stamp_words(text, segment["start"], segment["end"], probability)
        # A segment with no text and no words is left out.
        if not text and not words:
            continue
        kept.append({**segment, "text": text, "words": words})
    return kept


def _split_words(text: str) -> list[str]:
    """Split a specialist transcript. Tibetan uses ་ as a syllable mark, and some models write |."""
    text = text.replace("་", " ་ ").replace("|", " ")
    parts = [part for part in text.split() if part and part != "་"]
    return parts or ([text.strip()] if text.strip() else [])


def _stamp_words(text: str, start: float, end: float, probability: float) -> list[dict]:
    """Give each word an equal share of the chunk. CTC models here do not return word times."""
    words = _split_words(text)
    # An empty transcript has no words to stamp.
    if not words:
        return []
    span = max(end - start, 0.01)
    step = span / len(words)
    stamped = []
    # Each word takes the next equal slice of the chunk.
    for word_index, word in enumerate(words):
        word_start = start + word_index * step
        stamped.append({
            "word": word,
            "start": word_start,
            "end": word_start + step,
            "probability": float(probability),
        })
    return stamped


def _chunks(audio: np.ndarray, seconds: float = 20.0) -> list[tuple[int, int]]:
    """Split the sound into chunks of the given length."""
    sample_count = len(audio)
    width = int(seconds * SR)
    # A clip no longer than one chunk is read as a single piece.
    if sample_count <= width:
        return [(0, sample_count)]
    spans = []
    start = 0
    # Walk the recording in fixed-length pieces, with the last piece shorter.
    while start < sample_count:
        end = min(sample_count, start + width)
        spans.append((start, end))
        # The last piece has reached the end of the recording.
        if end == sample_count:
            break
        start = end
    return spans


def _ctc_text_and_score(model, processor, piece: np.ndarray) -> tuple[str, float]:
    """Return the recognised text and its score for one piece of sound."""
    import torch

    inputs = processor(piece, sampling_rate=SR, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits[0]
    probabilities = torch.softmax(logits, dim=-1)
    token_ids = torch.argmax(probabilities, dim=-1)
    text = processor.batch_decode(token_ids.unsqueeze(0))[0]
    frame_confidence = probabilities.max(dim=-1).values
    blank = getattr(processor.tokenizer, "pad_token_id", None)
    # Average the confidence of the non-blank frames when the tokenizer names a blank.
    keep = token_ids != blank if blank is not None else torch.ones_like(token_ids, dtype=torch.bool)
    score = float(frame_confidence[keep].mean()) if bool(keep.any()) else float(frame_confidence.mean())
    return text.strip(), max(0.0, min(1.0, score))


def _wav2vec(language: Language, audio: np.ndarray, progress=None, cache=None):
    """Recognise the sound with the Wav2Vec2 model for this language."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    key = ("wav2vec", language.code)
    # Reuse a model already loaded for this language.
    if cache is not None and key in cache:
        processor, model = cache[key]
    else:
        source = CACHE / f"{language.code}-hf"
        # Download the checkpoint when the config or the weights are missing.
        if not (source / "config.json").exists() or not (
            (source / "model.safetensors").exists() or (source / "pytorch_model.bin").exists()
        ):
            _snapshot(language.repo, source, ("*.json", "*.txt", "*.safetensors", "*.bin", "vocab.json"))
        processor = Wav2Vec2Processor.from_pretrained(str(source))
        model = Wav2Vec2ForCTC.from_pretrained(str(source))
        model.eval()
        if cache is not None:
            cache[key] = (processor, model)
    return _ctc_segments(model, processor, audio, progress)


def _mms_files(language_code: str) -> tuple[str, ...]:
    """Return the files an MMS language adapter needs."""
    return (
        "config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
        "model.safetensors", "special_tokens_map.json",
        f"adapter.{language_code}.safetensors", f"vocabs/{language_code}.txt",
    )


def _mms(language: Language, audio: np.ndarray, progress=None, cache=None):
    """Recognise the sound with the MMS adapter for this language."""
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    key = ("mms", language.mms_lang)
    # Reuse a model already loaded for this MMS language.
    if cache is not None and key in cache:
        processor, model = cache[key]
    else:
        source = CACHE / "mms-1b-all"
        # Download the shared MMS files and this language's adapter when they are missing.
        if not _have(source, ("config.json", "model.safetensors", f"adapter.{language.mms_lang}.safetensors", f"vocabs/{language.mms_lang}.txt")):
            _snapshot("facebook/mms-1b-all", source, _mms_files(language.mms_lang))
        processor = AutoProcessor.from_pretrained(str(source), target_lang=language.mms_lang)
        model = Wav2Vec2ForCTC.from_pretrained(
            str(source), target_lang=language.mms_lang, ignore_mismatched_sizes=True,
        )
        model.eval()
        if cache is not None:
            cache[key] = (processor, model)
    return _ctc_segments(model, processor, audio, progress)


def _meitei_text(token_ids, tokens: list[str]) -> str:
    """Collapse CTC repeats and blanks. Token 0 is the blank."""
    characters = []
    previous = None
    # Keep a token only when it differs from the previous one and is not the blank.
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id != previous and token_id != 0 and 0 <= token_id < len(tokens):
            characters.append(tokens[token_id])
        previous = token_id
    return "".join(characters).strip()


def _meitei(language: Language, audio: np.ndarray, progress=None, cache=None):
    """Recognise the sound with the Meitei model."""
    import json
    import torch
    from transformers import OmniASRFeatureExtractor, OmniASRForCTC

    key = ("meitei", language.code)
    # Reuse the Meitei model when it is already loaded.
    if cache is not None and key in cache:
        extractor, model, tokens = cache[key]
    else:
        source = CACHE / "mni-omniasr"
        # Download the Meitei checkpoint when its files are missing.
        if not _have(source, ("config.json", "model.safetensors", "meiteilon_stt.json")):
            _snapshot(language.repo, source, ("config.json", "model.safetensors", "meiteilon_stt.json"))
        processor_folder = CACHE / "omniasr-processor"
        # The feature extractor comes from the shared OmniASR processor.
        if not _have(processor_folder, ("processor_config.json",)):
            _snapshot("hf-audio/omniasr-ctc-1b-v2", processor_folder, ("processor_config.json",))
        extractor_settings = json.loads((processor_folder / "processor_config.json").read_text())["feature_extractor"]
        extractor_settings.pop("feature_extractor_type", None)
        extractor = OmniASRFeatureExtractor(**extractor_settings)
        model = OmniASRForCTC.from_pretrained(str(source), dtype=torch.float32)
        model.eval()
        tokens = json.loads((source / "meiteilon_stt.json").read_text())["tokens"]
        if cache is not None:
            cache[key] = (extractor, model, tokens)

    spans = _chunks(audio)
    segments = []
    _note(progress, 0.0)
    # Read each 20-second piece and stamp its words across that piece.
    for piece_number, (start_sample, end_sample) in enumerate(spans, 1):
        piece = audio[start_sample:end_sample]
        # A piece shorter than a tenth of a second is skipped.
        if len(piece) < SR // 10:
            continue
        inputs = extractor(piece, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            logits = model(
                input_values=inputs.input_values,
                padding_mask=inputs.get("padding_mask"),
            ).logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        token_ids = torch.argmax(probabilities, dim=-1)
        text = _meitei_text(token_ids.tolist(), tokens)
        frame_confidence = probabilities.max(dim=-1).values
        keep = token_ids != 0
        score = float(frame_confidence[keep].mean()) if bool(keep.any()) else float(frame_confidence.mean())
        start, end = start_sample / SR, end_sample / SR
        words = _stamp_words(text, start, end, max(0.0, min(1.0, score)))
        # Keep the piece only when the model returned at least one word.
        if words:
            segments.append({
                "start": start, "end": end, "text": text,
                "avg_logprob": 0.0, "no_speech_prob": 0.0, "compression_ratio": 1.0,
                "words": words,
            })
        _note(progress, piece_number / len(spans))
    _note(progress, 1.0)
    return segments


def _ctc_segments(model, processor, audio: np.ndarray, progress=None):
    """Read the sound in 20-second pieces and stamp words across each piece."""
    spans = _chunks(audio)
    segments = []
    _note(progress, 0.0)
    # Read each 20-second piece and stamp its words across that piece.
    for piece_number, (start_sample, end_sample) in enumerate(spans, 1):
        piece = audio[start_sample:end_sample]
        # A piece shorter than a tenth of a second is skipped.
        if len(piece) < SR // 10:
            continue
        text, score = _ctc_text_and_score(model, processor, piece)
        start, end = start_sample / SR, end_sample / SR
        words = _stamp_words(text, start, end, score)
        # Keep the piece only when the model returned at least one word.
        if words:
            segments.append({
                "start": start, "end": end, "text": text,
                "avg_logprob": 0.0, "no_speech_prob": 0.0, "compression_ratio": 1.0,
                "words": words,
            })
        _note(progress, piece_number / len(spans))
    _note(progress, 1.0)
    return segments


class Specialist:
    """One cache of the extra language models. Each language is loaded on first use."""

    def __init__(self):
        """Start with no extra-language model loaded."""
        self._whisper = {}
        self._ctc = {}

    def transcribe(self, language: Language, audio: np.ndarray, progress=None):
        """Return (segments, info) in the same shape as the shipped Whisper path."""
        # Each language names the model family that reads it.
        if language.backend == "whisper-ft":
            # Load the fine-tuned Whisper model the first time this language is used.
            if language.code not in self._whisper:
                self._whisper[language.code] = _whisper_model(language)
            # Temperature 0 keeps the fine-tune transcript the same from run to run.
            # The default fallback samples, and these models then change the words.
            # A compression threshold of 0 keeps a repetitive decode from being
            # replaced by that sample. If the kept text is still repetitive, the
            # clip is read once more with the usual fallback.
            if language.stable_decode:
                segments, _info = transcribe(
                    self._whisper[language.code], audio, language.whisper_lang, progress=progress,
                    temperature=0.0, compression_ratio_threshold=False,
                )
                # A repetitive decode is read again with the usual fallback.
                if any(segment["compression_ratio"] > 2.4 for segment in segments):
                    segments, _info = transcribe(
                        self._whisper[language.code], audio, language.whisper_lang, progress=progress,
                    )
            else:
                segments, _info = transcribe(
                    self._whisper[language.code], audio, language.whisper_lang, progress=progress,
                )
            segments = _keep_whisper_words(segments)
        elif language.backend == "wav2vec":
            segments = _wav2vec(language, audio, progress, self._ctc)
        elif language.backend == "mms":
            segments = _mms(language, audio, progress, self._ctc)
        elif language.backend == "meitei":
            segments = _meitei(language, audio, progress, self._ctc)
        else:
            raise ValueError(f"no specialist model for {language.code}")
        info = SimpleNamespace(language=language.code, language_probability=1.0, note=language.note)
        return segments, info
