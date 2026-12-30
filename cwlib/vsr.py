"""Lip reading (visual speech recognition), Phase 5.

Model: Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base.pth` (Ma et al., ICASSP 2023;
code Apache-2.0 at third_party/auto_avsr). 20.3% WER on LRS3 (TED talks).
IMPORTANT: the weights inherit the terms of their training data (LRS2, LRS3,
VoxCeleb2, AVSpeech), which are largely research / non-commercial. See
docs/FOOTAGE.md. ClearWhisper's own code also needs a paid licence for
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
        """Load the lip reader and its beam search."""
        import torch

        if str(AUTO_AVSR) not in sys.path:
            sys.path.insert(0, str(AUTO_AVSR))
        import sentencepiece
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
        from espnet.nets.scorers.length_bonus import LengthBonus

        self.torch = torch
        self.device = device or "cpu"
        self.sentencepiece = sentencepiece.SentencePieceProcessor(model_file=str(AUTO_AVSR / "spm/unigram/unigram5000.model"))
        units = (AUTO_AVSR / "spm/unigram/unigram5000_units.txt").read_text(encoding="utf8").splitlines()
        self.token_list = ["<blank>"] + [unit.split()[0] for unit in units] + ["<eos>"]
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

    def recognise(self, crops: np.ndarray, start_seconds: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops (25 fps). Times are offset by start_seconds."""
        torch = self.torch
        # A window shorter than 10 frames is too short to read.
        if len(crops) < 10:
            return []
        with torch.inference_mode():
            features = self.model.proj_encoder(self.model.frontend(self._prep(crops)))
            encoded, _ = self.model.encoder(features, None)
            encoded = encoded.squeeze(0)
            hypotheses = self.beam(encoded)
            # The beam found no reading for this window.
            if not hypotheses:
                return []
            from .nbest import lip_hypotheses
            alternate_texts = lip_hypotheses(self, hypotheses)
            token_ids = [int(token) for token in hypotheses[0].asdict()["yseq"][1:]]
            # Drop the end token when the decoder included it.
            if token_ids and token_ids[-1] == self.model.eos:
                token_ids = token_ids[:-1]
            # An empty token list means the window produced no words.
            if not token_ids:
                return []
            # decoder probability of each token given the hypothesis so far
            decoder_input = torch.tensor([[self.model.sos] + token_ids], device=self.device)
            token_count = decoder_input.shape[1]
            mask = torch.tril(torch.ones(token_count, token_count, dtype=torch.bool, device=self.device))[None]
            decoded, _ = self.model.decoder(decoder_input, mask, encoded[None], None)
            decoder_log_probabilities = torch.log_softmax(decoded[0].float(), -1)
            token_decoder_probabilities = [
                float(decoder_log_probabilities[token_index, token].exp())
                for token_index, token in enumerate(token_ids)
            ]
            ctc_log_probabilities = self.model.ctc.log_softmax(encoded[None])[0].float().cpu().numpy()

        from .align import ctc_viterbi

        path = ctc_viterbi(ctc_log_probabilities, token_ids, blank=0)
        token_frames: dict[int, list[int]] = {}
        # A successful alignment records the frames where each token was emitted.
        if path is not None:
            # Record the frame of each emitted token.
            for frame, state in path:
                # Odd states are the emitted tokens. Even states are blanks.
                if state % 2 == 1:
                    token_frames.setdefault(state // 2, []).append(frame)

        words, current = [], None
        # A piece that starts with the word mark begins a new word.
        for token_index, token in enumerate(token_ids):
            piece = self.token_list[token]
            if piece.startswith("▁") or current is None:
                current = {"pieces": [], "token_indexes": []}
                words.append(current)
            current["pieces"].append(piece)
            current["token_indexes"].append(token_index)
        recognised = []
        frame_count = ctc_log_probabilities.shape[0]
        # Turn each group of pieces into one word.
        for word in words:
            text = "".join(word["pieces"]).replace("▁", "").strip()
            # A word made only of the word mark has no letters to keep.
            if not text:
                continue
            frames = [frame for token_index in word["token_indexes"] for frame in token_frames.get(token_index, [])]
            # Use the aligned frames when the alignment found them.
            if frames:
                start_frame, end_frame = min(frames), max(frames) + 1
            else:
                start_frame = end_frame = None
            ctc_probability = float(np.mean([
                np.exp(ctc_log_probabilities[frame, token_ids[token_index]])
                for token_index in word["token_indexes"]
                for frame in token_frames.get(token_index, [])
            ])) if frames else 0.0
            decoder_probabilities = [token_decoder_probabilities[token_index] for token_index in word["token_indexes"]]
            recognised.append({
                "word": text.lower(),
                "spike_start": start_seconds + (start_frame if start_frame is not None else 0) * FRAME_SEC,
                "spike_end": start_seconds + (end_frame if end_frame is not None else frame_count) * FRAME_SEC,
                "p_dec_mean": float(np.mean(decoder_probabilities)), "p_dec_min": float(np.min(decoder_probabilities)),
                "p_ctc": ctc_probability, "n_tokens": len(word["token_indexes"]), "timed": start_frame is not None,
            })
        _fix_untimed(recognised)
        span_words(recognised, start_seconds + frame_count * FRAME_SEC)
        from .nbest import attach_alternates
        attach_alternates(recognised, alternate_texts, "lips")
        return recognised


def _fix_untimed(words: list[dict]) -> None:
    """Place each untimed word between the nearest timed words."""
    # Place each untimed word between the nearest timed words.
    for word_index, word in enumerate(words):
        # A word that already has aligned frames keeps its spike times.
        if word["timed"]:
            continue
        previous_end = next(
            (words[earlier]["spike_end"] for earlier in range(word_index - 1, -1, -1) if words[earlier]["timed"]),
            None,
        )
        next_start = next(
            (words[later]["spike_start"] for later in range(word_index + 1, len(words)) if words[later]["timed"]),
            None,
        )
        # Both neighbours are timed, so the word sits between them.
        if previous_end is not None and next_start is not None:
            word["spike_start"], word["spike_end"] = previous_end, max(previous_end, next_start)
        elif previous_end is not None:
            # Only an earlier timed word exists, so the untimed word starts there.
            word["spike_start"] = word["spike_end"] = previous_end
        elif next_start is not None:
            # Only a later timed word exists, so the untimed word ends there.
            word["spike_start"] = word["spike_end"] = next_start


def span_words(words: list[dict], window_end: float, start_lead: float = START_LEAD, end_tail: float = END_TAIL) -> None:
    """Turn CTC spike times into word start/end (see START_LEAD / END_TAIL)."""
    # Give each word a start and an end from its spike times.
    for word_index, word in enumerate(words):
        previous_end = words[word_index - 1]["end"] if word_index > 0 else 0.0
        next_limit = (
            words[word_index + 1]["spike_start"] - start_lead
            if word_index + 1 < len(words)
            else window_end
        )
        word["start"] = round(max(previous_end, word["spike_start"] - start_lead), 3)
        word["end"] = round(max(word["start"] + 0.04, min(next_limit, word["spike_end"] + end_tail)), 3)


def split_windows(frame_count: int, motion: np.ndarray | None, target: int = 250, search: int = 50) -> list[tuple]:
    """Cut a long video into windows of ~target frames (10 s), at the frame with the
    least mouth movement within +/- search frames of each cut."""
    cuts = [0]
    # Keep cutting while more than one window plus the search margin remains.
    while frame_count - cuts[-1] > target + search:
        cut = cuts[-1] + target
        # Move the cut to the quietest mouth frame nearby, when motion is known.
        if motion is not None:
            search_start = max(cuts[-1] + 50, cut - search)
            search_end = min(frame_count - 25, cut + search)
            nearby = motion[search_start:search_end]
            # A stretch with at least one real motion value can choose the cut.
            if len(nearby) and not np.all(np.isnan(nearby)):
                cut = search_start + int(np.nanargmin(nearby))
        cuts.append(cut)
    cuts.append(frame_count)
    return list(zip(cuts[:-1], cuts[1:]))


def lip_read_track(reader: LipReader, crops: np.ndarray, motion: np.ndarray | None = None,
                   fps: float = 25.0, audio: np.ndarray | None = None) -> list[dict]:
    """Read a whole mouth-crop track, one ~10 second window at a time.

    Pass `audio` when the reader also listens. The sound is cut to the same window.
    """
    words = []
    # Read each window, then keep its words with the window number.
    for window_index, (window_start, window_end) in enumerate(split_windows(len(crops), motion)):
        # A visual reader hears nothing. An audio-visual reader hears this window's sound.
        if audio is None:
            heard = reader.recognise(crops[window_start:window_end], start_seconds=window_start / fps)
        else:
            heard = reader.recognise(
                crops[window_start:window_end],
                _window_audio(audio, window_start, window_end, fps),
                start_seconds=window_start / fps,
            )
        # Mark each word with the window it was read in.
        for word in heard:
            word["window"] = window_index
            words.append(word)
    return words


def _window_audio(audio: np.ndarray, start_frame: int, end_frame: int, fps: float) -> np.ndarray:
    """16 kHz samples that cover frames [start_frame, end_frame)."""
    from .asr import SR

    start_sample = int(round(start_frame / fps * SR))
    end_sample = int(round(end_frame / fps * SR))
    return audio[start_sample:end_sample]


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


def _logit(probability: float) -> float:
    """Logit of a probability, clipped so 0 and 1 stay finite."""
    probability = min(max(probability, 1e-4), 1 - 1e-4)
    return float(np.log(probability / (1 - probability)))


def vsr_word_features(words: list[dict], seen: np.ndarray, motion: np.ndarray, fps: float = 25.0):
    """One feature row per lip-read word. seen: bool per frame (face detected);
    motion: speaking score per frame (NaN where unseen)."""
    rows = []
    decoder_by_window: dict[int, list[float]] = {}
    # Collect each window's decoder probabilities, so a word can use the window mean.
    for word in words:
        decoder_by_window.setdefault(word.get("window", 0), []).append(word["p_dec_mean"])
    # Build the confidence features of each lip word.
    for word in words:
        start_frame = int(word["start"] * fps)
        end_frame = max(start_frame + 1, int(np.ceil(word["end"] * fps)))
        seen_here = seen[start_frame:end_frame] if start_frame < len(seen) else seen[-1:]
        motion_here = motion[start_frame:end_frame] if start_frame < len(motion) else motion[-1:]
        mouth_motion = (
            float(np.nanmean(motion_here))
            if len(motion_here) and not np.all(np.isnan(motion_here))
            else 0.0
        )
        rows.append([
            _logit(word["p_dec_mean"]), _logit(word["p_dec_min"]), _logit(word["p_ctc"]),
            float(word["n_tokens"]), float(len(word["word"])),
            float(np.mean(seen_here)) if len(seen_here) else 0.0, mouth_motion * 100,
            _logit(float(np.mean(decoder_by_window[word.get("window", 0)]))),
        ])
    return rows
