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
    base = [norm(word["word"]) for word in words]
    # Each later hypothesis is aligned with the top words, and the differing pieces are kept.
    for rank, text in enumerate(hypotheses[1:], start=2):
        alternate = tokens(text)
        matcher = difflib.SequenceMatcher(a=base, b=alternate, autojunk=False)
        # Each differing stretch of the alignment can add an alternate to the words it covers.
        for tag, base_start, base_end, alt_start, alt_end in matcher.get_opcodes():
            # An equal stretch is the same word, so it adds nothing.
            if tag == "equal":
                continue
            span = alternate[alt_start:alt_end]
            # A deletion in the alternate has no word to attach.
            if not span:
                continue
            targets = list(range(base_start, base_end)) or ([base_start - 1] if base_start else ([0] if words else []))
            # Each target word gets the alternate piece that lines up with it.
            for offset, index in enumerate(targets):
                if index < 0 or index >= len(words):
                    continue
                piece = span[offset] if offset < len(span) else span[-1]
                # An empty piece, or the same word again, is not an alternate.
                if not piece or piece == base[index]:
                    continue
                bucket = words[index].setdefault("alternates", [])
                already = any(item["word"] == piece and item["source"] == source for item in bucket)
                if not already:
                    bucket.append({"word": piece, "source": source, "rank": rank})


def whisper_hypotheses(model, audio, start: float, end: float, language: str, count: int = N_BEST) -> list[str]:
    """Up to count Whisper hypotheses for one segment. The first is the beam's own top text."""
    from faster_whisper.tokenizer import Tokenizer

    from .asr import SR

    clip = audio[int(start * SR):int(max(end, start + 0.2) * SR)]
    # A clip shorter than 50 ms is too short to decode.
    if len(clip) < SR // 20:
        return []
    features = model.feature_extractor(clip)
    encoded = model.encode(features)
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=language)
    prompt = list(tokenizer.sot_sequence) + [tokenizer.no_timestamps]
    result = model.model.generate(
        encoded, [prompt], beam_size=count, num_hypotheses=count, return_scores=True,
    )[0]
    hypotheses = []
    # Each decoded hypothesis is kept once, in beam order.
    for sequence in result.sequences_ids:
        text = tokenizer.decode(sequence).strip()
        if text and text not in hypotheses:
            hypotheses.append(text)
    return hypotheses


def add_audio_alternates(model, audio, segments: list[dict], words: list[dict], language: str, progress=None) -> None:
    """Fill word['alternates'] from the other Whisper hypotheses of the same segment."""
    by_segment: dict[int, list[dict]] = {}
    # Each word is filed under the segment that produced it.
    for word in words:
        by_segment.setdefault(word.get("segment", 0), []).append(word)
    segment_count = max(len(segments), 1)
    if progress:
        progress(0.0)
    # Each segment with words gets the other Whisper hypotheses for that stretch.
    for index, segment in enumerate(segments):
        group = by_segment.get(index) or []
        if group:
            hypotheses = whisper_hypotheses(model, audio, segment["start"], segment["end"], language)
            segment["nbest"] = hypotheses
            attach_alternates(group, hypotheses, "audio")
        if progress:
            progress((index + 1) / segment_count)
    if progress:
        progress(1.0)


def lip_hypotheses(reader, hypotheses) -> list[str]:
    """Up to N_BEST lip-reader hypotheses, as lowercase text."""
    texts = []
    # Each hypothesis is turned into text, and a repeat is dropped.
    for hypothesis in hypotheses[:N_BEST]:
        token_ids = [int(token) for token in hypothesis.asdict()["yseq"][1:]]
        # The end token is not part of the words.
        if token_ids and token_ids[-1] == reader.model.eos:
            token_ids = token_ids[:-1]
        text = "".join(reader.token_list[token] for token in token_ids).replace("▁", " ").strip().lower()
        if text and text not in texts:
            texts.append(text)
    return texts
