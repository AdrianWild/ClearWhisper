"""Speech models used for languages the shipped Whisper small model does not cover.

Whisper fine-tunes are converted once into the faster-whisper format, so word
times come from the same decoder as the other languages. Wav2Vec2 and MMS
models return one timed word, or a short run of words, from the sound.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .asr import SR, load_model, transcribe
from .languages import Language

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models" / "lang"


def _note(progress, frac: float) -> None:
    if progress:
        progress(max(0.0, min(1.0, float(frac))))


# Inference files only. Some repos also store optimizer states and old checkpoints.
_WHISPER_FILES = (
    "*.json", "*.txt", "*.safetensors", "*.bin", "*.model",
    "vocab.json", "merges.txt", "tokenizer.json",
)
_SKIP = ("checkpoint-*", "runs/*", "optimizer*", "rng_state*", "scheduler*", "trainer_state*")


def _have(dest: Path, names: tuple[str, ...]) -> bool:
    return dest.is_dir() and all((dest / name).exists() for name in names)


def _snapshot(repo: str, dest: Path, allow: tuple[str, ...] | None = None) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo,
        local_dir=str(dest),
        allow_patterns=list(allow) if allow else None,
        ignore_patterns=list(_SKIP),
    )
    return dest


def _ensure_whisper_files(model_dir: Path) -> None:
    """Some checkpoints ship weights only, or a processor file under another name."""
    processor = model_dir / "processor_config.json"
    preprocessor = model_dir / "preprocessor_config.json"
    if processor.exists() and not preprocessor.exists():
        preprocessor.write_bytes(processor.read_bytes())
    needed = ("tokenizer.json", "preprocessor_config.json")
    if all((model_dir / name).exists() for name in needed):
        return
    base = CACHE / "whisper-small-files"
    if not _have(base, ("tokenizer.json", "preprocessor_config.json")):
        _snapshot("openai/whisper-small", base, (
            "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
            "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json",
            "special_tokens_map.json",
        ))
    for name in (
        "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
        "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json",
        "special_tokens_map.json",
    ):
        src, dst = base / name, model_dir / name
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())


def converted_dir(lang: Language) -> Path:
    out = CACHE / f"{lang.code}-ct2"
    if (out / "model.bin").exists():
        return out
    src = CACHE / f"{lang.code}-hf"
    weights = any(src.glob("*.safetensors")) or any(src.glob("pytorch_model*.bin")) or (src / "model.safetensors").exists()
    if not (src / "config.json").exists() or not weights:
        _snapshot(lang.repo, src, _WHISPER_FILES)
    _ensure_whisper_files(src)
    from ctranslate2.converters import TransformersConverter

    out.mkdir(parents=True, exist_ok=True)
    TransformersConverter(str(src)).convert(str(out), quantization="int8", force=True)
    return out


def _whisper_model(lang: Language):
    path = converted_dir(lang)
    return load_model(str(path))


def _split_words(text: str) -> list[str]:
    """Split a specialist transcript. Tibetan uses ་ as a syllable mark, and some models write |."""
    text = text.replace("་", " ་ ").replace("|", " ")
    parts = [p for p in text.split() if p and p != "་"]
    return parts or ([text.strip()] if text.strip() else [])


def _stamp_words(text: str, start: float, end: float, probability: float) -> list[dict]:
    """Give each word an equal share of the chunk. CTC models here do not return word times."""
    words = _split_words(text)
    if not words:
        return []
    span = max(end - start, 0.01)
    step = span / len(words)
    out = []
    for i, word in enumerate(words):
        w_start = start + i * step
        out.append({
            "word": word,
            "start": w_start,
            "end": w_start + step,
            "probability": float(probability),
        })
    return out


def _chunks(audio: np.ndarray, seconds: float = 20.0) -> list[tuple[int, int]]:
    n = len(audio)
    width = int(seconds * SR)
    if n <= width:
        return [(0, n)]
    spans = []
    start = 0
    while start < n:
        end = min(n, start + width)
        spans.append((start, end))
        if end == n:
            break
        start = end
    return spans


def _ctc_text_and_score(model, processor, piece: np.ndarray) -> tuple[str, float]:
    import torch

    inputs = processor(piece, sampling_rate=SR, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits[0]
    probs = torch.softmax(logits, dim=-1)
    ids = torch.argmax(probs, dim=-1)
    text = processor.batch_decode(ids.unsqueeze(0))[0]
    conf = probs.max(dim=-1).values
    blank = getattr(processor.tokenizer, "pad_token_id", None)
    keep = ids != blank if blank is not None else torch.ones_like(ids, dtype=torch.bool)
    score = float(conf[keep].mean()) if bool(keep.any()) else float(conf.mean())
    return text.strip(), max(0.0, min(1.0, score))


def _wav2vec(lang: Language, audio: np.ndarray, progress=None, cache=None):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    key = ("wav2vec", lang.code)
    if cache is not None and key in cache:
        processor, model = cache[key]
    else:
        src = CACHE / f"{lang.code}-hf"
        if not (src / "config.json").exists() or not (
            (src / "model.safetensors").exists() or (src / "pytorch_model.bin").exists()
        ):
            _snapshot(lang.repo, src, ("*.json", "*.txt", "*.safetensors", "*.bin", "vocab.json"))
        processor = Wav2Vec2Processor.from_pretrained(str(src))
        model = Wav2Vec2ForCTC.from_pretrained(str(src))
        model.eval()
        if cache is not None:
            cache[key] = (processor, model)
    return _ctc_segments(model, processor, audio, progress)


def _mms_files(lang_code: str) -> tuple[str, ...]:
    return (
        "config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
        "model.safetensors", "special_tokens_map.json",
        f"adapter.{lang_code}.safetensors", f"vocabs/{lang_code}.txt",
    )


def _mms(lang: Language, audio: np.ndarray, progress=None, cache=None):
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    key = ("mms", lang.mms_lang)
    if cache is not None and key in cache:
        processor, model = cache[key]
    else:
        src = CACHE / "mms-1b-all"
        if not _have(src, ("config.json", "model.safetensors", f"adapter.{lang.mms_lang}.safetensors", f"vocabs/{lang.mms_lang}.txt")):
            _snapshot("facebook/mms-1b-all", src, _mms_files(lang.mms_lang))
        processor = AutoProcessor.from_pretrained(str(src), target_lang=lang.mms_lang)
        model = Wav2Vec2ForCTC.from_pretrained(
            str(src), target_lang=lang.mms_lang, ignore_mismatched_sizes=True,
        )
        model.eval()
        if cache is not None:
            cache[key] = (processor, model)
    return _ctc_segments(model, processor, audio, progress)


def _meitei_text(ids, tokens: list[str]) -> str:
    """Collapse CTC repeats and blanks. Token 0 is the blank."""
    chars = []
    prev = None
    for idx in ids:
        idx = int(idx)
        if idx != prev and idx != 0 and 0 <= idx < len(tokens):
            chars.append(tokens[idx])
        prev = idx
    return "".join(chars).strip()


def _meitei(lang: Language, audio: np.ndarray, progress=None, cache=None):
    import json
    import torch
    from transformers import OmniASRFeatureExtractor, OmniASRForCTC

    key = ("meitei", lang.code)
    if cache is not None and key in cache:
        extractor, model, tokens = cache[key]
    else:
        src = CACHE / "mni-omniasr"
        if not _have(src, ("config.json", "model.safetensors", "meiteilon_stt.json")):
            _snapshot(lang.repo, src, ("config.json", "model.safetensors", "meiteilon_stt.json"))
        proc = CACHE / "omniasr-processor"
        if not _have(proc, ("processor_config.json",)):
            _snapshot("hf-audio/omniasr-ctc-1b-v2", proc, ("processor_config.json",))
        feat = json.loads((proc / "processor_config.json").read_text())["feature_extractor"]
        feat.pop("feature_extractor_type", None)
        extractor = OmniASRFeatureExtractor(**feat)
        model = OmniASRForCTC.from_pretrained(str(src), dtype=torch.float32)
        model.eval()
        tokens = json.loads((src / "meiteilon_stt.json").read_text())["tokens"]
        if cache is not None:
            cache[key] = (extractor, model, tokens)

    spans = _chunks(audio)
    segments = []
    _note(progress, 0.0)
    for i, (a, b) in enumerate(spans, 1):
        piece = audio[a:b]
        if len(piece) < SR // 10:
            continue
        inputs = extractor(piece, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            logits = model(
                input_values=inputs.input_values,
                padding_mask=inputs.get("padding_mask"),
            ).logits[0]
        probs = torch.softmax(logits, dim=-1)
        ids = torch.argmax(probs, dim=-1)
        text = _meitei_text(ids.tolist(), tokens)
        conf = probs.max(dim=-1).values
        keep = ids != 0
        score = float(conf[keep].mean()) if bool(keep.any()) else float(conf.mean())
        start, end = a / SR, b / SR
        words = _stamp_words(text, start, end, max(0.0, min(1.0, score)))
        if words:
            segments.append({
                "start": start, "end": end, "text": text,
                "avg_logprob": 0.0, "no_speech_prob": 0.0, "compression_ratio": 1.0,
                "words": words,
            })
        _note(progress, i / len(spans))
    _note(progress, 1.0)
    return segments


def _ctc_segments(model, processor, audio: np.ndarray, progress=None):
    """Read the sound in 20-second pieces and stamp words across each piece."""
    spans = _chunks(audio)
    segments = []
    _note(progress, 0.0)
    for i, (a, b) in enumerate(spans, 1):
        piece = audio[a:b]
        if len(piece) < SR // 10:
            continue
        text, score = _ctc_text_and_score(model, processor, piece)
        start, end = a / SR, b / SR
        words = _stamp_words(text, start, end, score)
        if words:
            segments.append({
                "start": start, "end": end, "text": text,
                "avg_logprob": 0.0, "no_speech_prob": 0.0, "compression_ratio": 1.0,
                "words": words,
            })
        _note(progress, i / len(spans))
    _note(progress, 1.0)
    return segments


class Specialist:
    """One cache of the extra language models. Each language is loaded on first use."""

    def __init__(self):
        self._whisper = {}
        self._ctc = {}

    def transcribe(self, lang: Language, audio: np.ndarray, progress=None):
        """Return (segments, info) in the same shape as the shipped Whisper path."""
        if lang.backend == "whisper-ft":
            if lang.code not in self._whisper:
                self._whisper[lang.code] = _whisper_model(lang)
            segments, _info = transcribe(
                self._whisper[lang.code], audio, lang.whisper_lang, progress=progress,
            )
        elif lang.backend == "wav2vec":
            segments = _wav2vec(lang, audio, progress, self._ctc)
        elif lang.backend == "mms":
            segments = _mms(lang, audio, progress, self._ctc)
        elif lang.backend == "meitei":
            segments = _meitei(lang, audio, progress, self._ctc)
        else:
            raise ValueError(f"no specialist model for {lang.code}")
        info = SimpleNamespace(language=lang.code, language_probability=1.0, note=lang.note)
        return segments, info
