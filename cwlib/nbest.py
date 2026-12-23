"""Alternate words from Whisper and from the lip reader.

HyPoradise (arXiv 2309.15701) found that when the top word is wrong, the right
word is often in the next hypothesis. ClearWhisper keeps those alternates on
each word. A later choice may use them. The transcript itself stays the
top hypothesis until that choice is fitted and checked.
"""
from __future__ import annotations

import difflib
import re

N_BEST = 5
LOW_CONFIDENCE = 0.70


def norm(word: str) -> str:
    """Letters and digits only, so two spellings of the same word can be compared."""
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'"))


def tokens(text: str) -> list[str]:
    """Normalised words from a hypothesis, with empty pieces dropped."""
    return [token for token in (norm(word) for word in text.split()) if token]


def attach_alternates(words: list[dict], hypotheses: list[str], source: str) -> None:
    """Attach words from later hypotheses to the top-hypothesis words they align with."""
    base = [norm(w["word"]) for w in words]
    for rank, text in enumerate(hypotheses[1:], start=2):
        alt = tokens(text)
        matcher = difflib.SequenceMatcher(a=base, b=alt, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            span = alt[j1:j2]
            if not span:
                continue
            targets = list(range(i1, i2)) or ([i1 - 1] if i1 else ([0] if words else []))
            for offset, index in enumerate(targets):
                if index < 0 or index >= len(words):
                    continue
                piece = span[offset] if offset < len(span) else span[-1]
                if not piece or piece == base[index]:
                    continue
                bucket = words[index].setdefault("alternates", [])
                if not any(a["word"] == piece and a["source"] == source for a in bucket):
                    bucket.append({"word": piece, "source": source, "rank": rank})


def whisper_hypotheses(model, audio, start: float, end: float, language: str, n: int = N_BEST) -> list[str]:
    """Up to n Whisper hypotheses for one segment. The first is the beam's own top text."""
    from faster_whisper.tokenizer import Tokenizer

    from .asr import SR

    clip = audio[int(start * SR):int(max(end, start + 0.2) * SR)]
    if len(clip) < SR // 20:
        return []
    features = model.feature_extractor(clip)
    encoded = model.encode(features)
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=language)
    prompt = list(tokenizer.sot_sequence) + [tokenizer.no_timestamps]
    result = model.model.generate(
        encoded, [prompt], beam_size=n, num_hypotheses=n, return_scores=True,
    )[0]
    out = []
    for seq in result.sequences_ids:
        text = tokenizer.decode(seq).strip()
        if text and text not in out:
            out.append(text)
    return out


def add_audio_alternates(model, audio, segments: list[dict], words: list[dict], language: str, progress=None) -> None:
    """Fill word['alternates'] from the other Whisper hypotheses of the same segment."""
    by_seg: dict[int, list[dict]] = {}
    for word in words:
        by_seg.setdefault(word.get("segment", 0), []).append(word)
    n = max(len(segments), 1)
    if progress:
        progress(0.0)
    for index, segment in enumerate(segments):
        group = by_seg.get(index) or []
        if group:
            hyps = whisper_hypotheses(model, audio, segment["start"], segment["end"], language)
            segment["nbest"] = hyps
            attach_alternates(group, hyps, "audio")
        if progress:
            progress((index + 1) / n)
    if progress:
        progress(1.0)


def lip_hypotheses(reader, hyps) -> list[str]:
    texts = []
    for hyp in hyps[:N_BEST]:
        seq = [int(t) for t in hyp.asdict()["yseq"][1:]]
        if seq and seq[-1] == reader.model.eos:
            seq = seq[:-1]
        text = "".join(reader.token_list[t] for t in seq).replace("▁", " ").strip().lower()
        if text and text not in texts:
            texts.append(text)
    return texts
