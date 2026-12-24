"""Lip reading (visual speech recognition), Phase 5.

Model: Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base.pth` (Ma et al., ICASSP 2023;
code Apache-2.0 at third_party/auto_avsr). 20.3% WER on LRS3 (TED talks).
IMPORTANT: the weights inherit the terms of their training data (LRS2, LRS3,
VoxCeleb2, AVSpeech), which are largely research / non-commercial. See
docs/DATA_SOURCES.md. ClearWhisper's own code also needs a paid licence for
commercial use (LICENSE). Paying for that code does not clear the weights.

Pipeline per video window (~10 s):
  mouth crops (cwlib/face.py) -> 88x88 centre crop, normalise -> ResNet frontend
  -> Conformer encoder (25 frames/s) -> beam search (attention decoder + CTC)
Then for each recognised word:
  * time: CTC forced alignment of the decoded tokens on the encoder frames (40 ms)
  * confidence signals: decoder probability of the word's tokens given the
    rest of the hypothesis (teacher forcing), and the CTC posterior on its frames.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUTO_AVSR = ROOT / "third_party" / "auto_avsr"
CKPT = ROOT / "models" / "auto_avsr" / "vsr_trlrs2lrs3vox2avsp_base.pth"
FRAME_SEC = 0.04
MEAN, STD = 0.421, 0.165
# CTC marks each word with brief "spikes", not its full extent. Word span =
# [first spike - START_LEAD, min(next word's start, last spike + END_TAIL)].
# Tuned on GRID word times (tools/eval_lipreading.py), checked on AMI.
START_LEAD = 0.10
END_TAIL = 0.25


class LipReader:
    """English Auto-AVSR model. beam_size is the number of hypotheses kept while decoding."""

    def __init__(self, device: str | None = None, beam_size: int = 10):
        import torch

        if str(AUTO_AVSR) not in sys.path:
            sys.path.insert(0, str(AUTO_AVSR))
        import sentencepiece
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
        from espnet.nets.scorers.length_bonus import LengthBonus

        self.torch = torch
        self.device = device or "cpu"
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(AUTO_AVSR / "spm/unigram/unigram5000.model"))
        units = (AUTO_AVSR / "spm/unigram/unigram5000_units.txt").read_text(encoding="utf8").splitlines()
        self.token_list = ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]
        self.model = E2E(len(self.token_list), "video", ctc_weight=0.1)
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        scorers = self.model.scorers()
        scorers["lm"] = None
        scorers["length_bonus"] = LengthBonus(len(self.token_list))
        self.beam = BatchBeamSearch(
            beam_size=beam_size, vocab_size=len(self.token_list),
            weights={"decoder": 0.9, "ctc": 0.1, "lm": 0.0, "length_bonus": 0.0},
            scorers=scorers, sos=self.model.sos, eos=self.model.eos, token_list=self.token_list,
            pre_beam_score_key="full").to(self.device).eval()

    def _prep(self, crops: np.ndarray):
        """Centre-crop 96x96 mouth patches to 88x88 and normalise them for the model."""
        torch = self.torch
        frames = torch.from_numpy(crops).float() / 255.0          # frames x 96 x 96
        offset = (frames.shape[1] - 88) // 2
        frames = frames[:, offset:offset + 88, offset:offset + 88]
        frames = (frames - MEAN) / STD
        return frames[:, None].unsqueeze(0).to(self.device)        # 1 x frames x 1 x 88 x 88

    def recognise(self, crops: np.ndarray, t0: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops (25 fps). Times are offset by t0."""
        torch = self.torch
        if len(crops) < 10:
            return []
        with torch.inference_mode():
            x = self.model.proj_encoder(self.model.frontend(self._prep(crops)))
            enc, _ = self.model.encoder(x, None)
            enc = enc.squeeze(0)
            hyps = self.beam(enc)
            if not hyps:
                return []
            from .nbest import lip_hypotheses
            alt_texts = lip_hypotheses(self, hyps)
            yseq = [int(t) for t in hyps[0].asdict()["yseq"][1:]]
            if yseq and yseq[-1] == self.model.eos:
                yseq = yseq[:-1]
            if not yseq:
                return []
            # decoder probability of each token given the hypothesis so far
            ys_in = torch.tensor([[self.model.sos] + yseq], device=self.device)
            L = ys_in.shape[1]
            mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=self.device))[None]
            dec, _ = self.model.decoder(ys_in, mask, enc[None], None)
            dec_lp = torch.log_softmax(dec[0].float(), -1)
            tok_dec_p = [float(dec_lp[i, t].exp()) for i, t in enumerate(yseq)]
            ctc_lp = self.model.ctc.log_softmax(enc[None])[0].float().cpu().numpy()

        from .align import ctc_viterbi

        path = ctc_viterbi(ctc_lp, yseq, blank=0)
        tok_frames: dict[int, list[int]] = {}
        if path is not None:
            for f, s in path:
                if s % 2 == 1:
                    tok_frames.setdefault(s // 2, []).append(f)

        words, cur = [], None
        for i, t in enumerate(yseq):
            piece = self.token_list[t]
            if piece.startswith("▁") or cur is None:
                cur = {"pieces": [], "toks": []}
                words.append(cur)
            cur["pieces"].append(piece)
            cur["toks"].append(i)
        out = []
        n_frames = ctc_lp.shape[0]
        for w in words:
            text = "".join(w["pieces"]).replace("▁", "").strip()
            if not text:
                continue
            frames = [f for i in w["toks"] for f in tok_frames.get(i, [])]
            if frames:
                a, b = min(frames), max(frames) + 1
            else:
                a = b = None
            ctc_p = float(np.mean([np.exp(ctc_lp[f, yseq[i]]) for i in w["toks"] for f in tok_frames.get(i, [])])) \
                if frames else 0.0
            dec_ps = [tok_dec_p[i] for i in w["toks"]]
            out.append({
                "word": text.lower(),
                "spike_start": t0 + (a if a is not None else 0) * FRAME_SEC,
                "spike_end": t0 + (b if b is not None else n_frames) * FRAME_SEC,
                "p_dec_mean": float(np.mean(dec_ps)), "p_dec_min": float(np.min(dec_ps)),
                "p_ctc": ctc_p, "n_tokens": len(w["toks"]), "timed": a is not None,
            })
        _fix_untimed(out)
        span_words(out, t0 + n_frames * FRAME_SEC)
        from .nbest import attach_alternates
        attach_alternates(out, alt_texts, "lips")
        return out


def _fix_untimed(words: list[dict]) -> None:
    for i, w in enumerate(words):
        if w["timed"]:
            continue
        prev_end = next((words[j]["spike_end"] for j in range(i - 1, -1, -1) if words[j]["timed"]), None)
        next_start = next((words[j]["spike_start"] for j in range(i + 1, len(words)) if words[j]["timed"]), None)
        if prev_end is not None and next_start is not None:
            w["spike_start"], w["spike_end"] = prev_end, max(prev_end, next_start)
        elif prev_end is not None:
            w["spike_start"] = w["spike_end"] = prev_end
        elif next_start is not None:
            w["spike_start"] = w["spike_end"] = next_start


def span_words(words: list[dict], window_end: float, lead: float = START_LEAD, tail: float = END_TAIL) -> None:
    """Turn CTC spike times into word start/end (see START_LEAD / END_TAIL)."""
    for i, w in enumerate(words):
        prev_end = words[i - 1]["end"] if i > 0 else 0.0
        nxt = words[i + 1]["spike_start"] - lead if i + 1 < len(words) else window_end
        w["start"] = round(max(prev_end, w["spike_start"] - lead), 3)
        w["end"] = round(max(w["start"] + 0.04, min(nxt, w["spike_end"] + tail)), 3)


def split_windows(n_frames: int, motion: np.ndarray | None, target: int = 250, search: int = 50) -> list[tuple]:
    """Cut a long video into windows of ~target frames (10 s), at the frame with the
    least mouth movement within +/- search frames of each cut."""
    cuts = [0]
    while n_frames - cuts[-1] > target + search:
        c = cuts[-1] + target
        if motion is not None:
            lo, hi = max(cuts[-1] + 50, c - search), min(n_frames - 25, c + search)
            seg = motion[lo:hi]
            if len(seg) and not np.all(np.isnan(seg)):
                c = lo + int(np.nanargmin(seg))
        cuts.append(c)
    cuts.append(n_frames)
    return list(zip(cuts[:-1], cuts[1:]))


def lip_read_track(reader: LipReader, crops: np.ndarray, motion: np.ndarray | None = None,
                   fps: float = 25.0, audio: np.ndarray | None = None) -> list[dict]:
    """Read a whole mouth-crop track, one ~10 second window at a time.

    Pass `audio` when the reader also listens. The sound is cut to the same window.
    """
    words = []
    for k, (a, b) in enumerate(split_windows(len(crops), motion)):
        if audio is None:
            heard = reader.recognise(crops[a:b], t0=a / fps)
        else:
            heard = reader.recognise(crops[a:b], _window_audio(audio, a, b, fps), t0=a / fps)
        for w in heard:
            w["window"] = k
            words.append(w)
    return words


def _window_audio(audio: np.ndarray, start: int, end: int, fps: float) -> np.ndarray:
    """16 kHz samples that cover frames [start, end)."""
    from .asr import SR

    a = int(round(start / fps * SR))
    b = int(round(end / fps * SR))
    return audio[a:b]


VSR_FEATURES = [
    "logit_dec_mean",   # decoder probability of the word's tokens (mean), logit
    "logit_dec_min",
    "logit_ctc",        # CTC posterior on the word's frames, logit
    "n_tokens",
    "n_chars",
    "face_seen",        # share of the word's frames where the face was actually detected
    "mouth_motion",     # mouth movement during the word (speaking score)
    "window_dec_mean",  # mean decoder probability over the whole window: overall clip difficulty
]


def _lg(probability: float) -> float:
    """Logit of a probability, clipped so 0 and 1 stay finite."""
    probability = min(max(probability, 1e-4), 1 - 1e-4)
    return float(np.log(probability / (1 - probability)))


def vsr_word_features(words: list[dict], seen: np.ndarray, motion: np.ndarray, fps: float = 25.0):
    """One feature row per lip-read word. seen: bool per frame (face detected);
    motion: speaking score per frame (NaN where unseen)."""
    rows = []
    by_win: dict[int, list[float]] = {}
    for w in words:
        by_win.setdefault(w.get("window", 0), []).append(w["p_dec_mean"])
    for w in words:
        a = int(w["start"] * fps)
        b = max(a + 1, int(np.ceil(w["end"] * fps)))
        s = seen[a:b] if a < len(seen) else seen[-1:]
        m = motion[a:b] if a < len(motion) else motion[-1:]
        mm = float(np.nanmean(m)) if len(m) and not np.all(np.isnan(m)) else 0.0
        rows.append([_lg(w["p_dec_mean"]), _lg(w["p_dec_min"]), _lg(w["p_ctc"]), float(w["n_tokens"]),
                     float(len(w["word"])), float(np.mean(s)) if len(s) else 0.0, mm * 100,
                     _lg(float(np.mean(by_win[w.get("window", 0)])))])
    return rows
