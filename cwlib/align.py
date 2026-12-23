"""Precise word timing by forced alignment (Phase 2).

Whisper's own word times are good mid-sentence but pin the first word of a
stretch of speech to the start of the audio chunk (~0.3 s early) and end the last
word early. Here each Whisper segment's words are re-timed against the audio with
a character-level wav2vec2 model (facebook/wav2vec2-base-960h, Apache-2.0,
English), the same approach as WhisperX. The CTC alignment itself is a small
Viterbi implemented below, so it doesn't depend on torchaudio's forced_align
(in maintenance mode).

Words the aligner can't handle (digits, symbols, non-English letters) keep
Whisper's times, interpolated between aligned neighbours where possible.
"""
from __future__ import annotations

import re

import numpy as np

from .asr import SR

MODEL_ID = "facebook/wav2vec2-base-960h"
FRAME_SEC = 0.02  # wav2vec2 output: one frame per 320 samples at 16 kHz
# CTC models fire a little after a word starts and stop a little before it ends
# (measured on GRID: starts +0.05 s, ends -0.03 s). Widen each aligned word by
# these amounts, never past its neighbours.
START_PAD = 0.04
END_PAD = 0.04


class Aligner:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        from transformers.utils import logging as hf_logging

        # The checkpoint lacks 'masked_spec_embed', which is only used in training; silence that notice.
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(self.device).eval()
        vocab = self.processor.tokenizer.get_vocab()
        self.blank = vocab["<pad>"]
        self.sep = vocab["|"]
        self.vocab = vocab

    def emissions(self, audio: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = self.processor(audio, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with torch.inference_mode():
            logits = self.model(x).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    def word_tokens(self, word: str) -> list[int] | None:
        w = re.sub(r"[^A-Z']", "", word.upper().replace("’", "'"))
        if not w or any(c not in self.vocab for c in w):
            return None
        return [self.vocab[c] for c in w]

    def align_segment(self, audio: np.ndarray, seg: dict, prev_end: float, next_start: float,
                      pad: float = 0.5) -> list[dict]:
        """Return new word dicts for one Whisper segment (same order, same words)."""
        words = seg["words"]
        if not words:
            return words
        t0 = max(prev_end, seg["start"] - pad, 0.0)
        t1 = min(next_start, seg["end"] + pad, len(audio) / SR)
        if t1 - t0 < 0.1:
            return words
        em = self.emissions(audio[int(t0 * SR):int(t1 * SR)])

        toks, owner = [], []  # target sequence with "|" between words
        for i, w in enumerate(words):
            t = self.word_tokens(w["word"])
            if t is None:
                continue
            if toks:
                toks.append(self.sep)
                owner.append(-1)
            toks += t
            owner += [i] * len(t)
        if not toks or len(toks) > len(em):
            return words
        path = ctc_viterbi(em, toks, self.blank)
        if path is None:
            return words

        spans: dict[int, list[int]] = {}
        for frame, state in path:
            if state % 2 == 1:  # odd states are labels, even are blanks
                o = owner[state // 2]
                if o >= 0:
                    spans.setdefault(o, []).append(frame)
        out = [dict(w) for w in words]
        for i, frames in spans.items():
            out[i]["start"] = round(t0 + min(frames) * FRAME_SEC, 3)
            out[i]["end"] = round(t0 + (max(frames) + 1) * FRAME_SEC, 3)
            out[i]["aligned"] = True
        _widen(out)
        _fill_unaligned(out)
        return out

    def align(self, audio: np.ndarray, segments: list[dict], progress=None) -> list[dict]:
        out = []
        n = max(len(segments), 1)
        if progress:
            progress(0.0)
        for k, seg in enumerate(segments):
            prev_end = segments[k - 1]["end"] if k > 0 else 0.0
            next_start = segments[k + 1]["start"] if k + 1 < len(segments) else len(audio) / SR
            words = self.align_segment(audio, seg, prev_end, next_start)
            s = dict(seg)
            s["words"] = words
            if words:
                s["start"], s["end"] = words[0]["start"], words[-1]["end"]
            out.append(s)
            if progress:
                progress((k + 1) / n)
        if progress:
            progress(1.0)
        return out


def _widen(words: list[dict]) -> None:
    al = [w for w in words if w.get("aligned")]
    for k, w in enumerate(al):
        lo = al[k - 1]["end"] if k > 0 else 0.0
        hi = al[k + 1]["start"] if k + 1 < len(al) else float("inf")
        w["start"] = round(max(lo, w["start"] - START_PAD, 0.0), 3)
        w["end"] = round(min(hi, w["end"] + END_PAD), 3)


def _fill_unaligned(words: list[dict]) -> None:
    """Keep unaligned words inside the gap between their aligned neighbours."""
    for i, w in enumerate(words):
        if w.get("aligned"):
            continue
        lo = max((words[j]["end"] for j in range(i) if words[j].get("aligned")), default=None)
        hi = min((words[j]["start"] for j in range(i + 1, len(words)) if words[j].get("aligned")), default=None)
        if lo is not None and w["start"] < lo:
            w["start"] = lo
        if hi is not None and w["end"] > hi:
            w["end"] = hi
        if w["end"] < w["start"]:
            w["end"] = w["start"]
        w["aligned"] = False


def ctc_viterbi(logp: np.ndarray, tokens: list[int], blank: int):
    """Best CTC path. logp: (T, V) log-probs. Returns [(frame, state)] where states
    alternate blank/label: state 2k+1 is tokens[k]. None if no valid path."""
    T = logp.shape[0]
    ext = [blank]
    for t in tokens:
        ext += [t, blank]
    S = len(ext)
    ext = np.array(ext)
    # allowed skip from s-2 to s: label states whose label differs from the label two back
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    NEG = -1e30
    dp = np.full(S, NEG)
    dp[0] = logp[0, ext[0]]
    if S > 1:
        dp[1] = logp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = dp
        prev1 = np.concatenate([[NEG], dp[:-1]])
        prev2 = np.where(skip, np.concatenate([[NEG, NEG], dp[:-2]]), NEG)
        cand = np.stack([stay, prev1, prev2])
        choice = np.argmax(cand, axis=0)
        dp = cand[choice, np.arange(S)] + logp[t, ext]
        back[t] = choice
    end = S - 1 if S < 2 or dp[S - 1] >= dp[S - 2] else S - 2
    if dp[end] < NEG / 2:
        return None
    path, s = [], end
    for t in range(T - 1, -1, -1):
        path.append((t, s))
        s -= int(back[t, s])
    return path[::-1]
