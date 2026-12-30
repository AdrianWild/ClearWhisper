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
    """English wav2vec2 model that re-times Whisper words against the sound."""

    def __init__(self, device: str | None = None):
        """Load the alignment model on the chosen device."""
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
        """Log probabilities for each 20 ms frame and each character."""
        torch = self.torch
        samples = self.processor(audio, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with torch.inference_mode():
            logits = self.model(samples).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    def word_tokens(self, word: str) -> list[int] | None:
        """Character ids for one word, or None when the aligner cannot spell it."""
        letters = re.sub(r"[^A-Z']", "", word.upper().replace("’", "'"))
        # A word with no letters, or a letter the model does not know, cannot be aligned.
        if not letters or any(letter not in self.vocab for letter in letters):
            return None
        return [self.vocab[letter] for letter in letters]

    def align_segment(self, audio: np.ndarray, segment: dict, previous_end: float, next_start: float,
                      pad: float = 0.5) -> list[dict]:
        """Return new word dicts for one Whisper segment (same order, same words)."""
        words = segment["words"]
        # A segment with no words has nothing to re-time.
        if not words:
            return words
        window_start = max(previous_end, segment["start"] - pad, 0.0)
        window_end = min(next_start, segment["end"] + pad, len(audio) / SR)
        # A window shorter than 100 ms is too short to align.
        if window_end - window_start < 0.1:
            return words
        log_emissions = self.emissions(audio[int(window_start * SR):int(window_end * SR)])

        token_ids, token_to_word = [], []  # target sequence with "|" between words
        # Each word the aligner can spell is added, with a separator between words.
        for word_index, word in enumerate(words):
            letters = self.word_tokens(word["word"])
            if letters is None:
                continue
            if token_ids:
                token_ids.append(self.sep)
                token_to_word.append(-1)
            token_ids += letters
            token_to_word += [word_index] * len(letters)
        # No spellable words, or more tokens than frames, leaves Whisper's times.
        if not token_ids or len(token_ids) > len(log_emissions):
            return words
        path = ctc_viterbi(log_emissions, token_ids, self.blank)
        # No valid path leaves Whisper's times.
        if path is None:
            return words

        spans: dict[int, list[int]] = {}
        # Each label state on the path records the frames that belong to that word.
        for frame, state in path:
            if state % 2 == 1:  # odd states are labels, even are blanks
                word_index = token_to_word[state // 2]
                if word_index >= 0:
                    spans.setdefault(word_index, []).append(frame)
        aligned_words = [dict(word) for word in words]
        # Each aligned word takes the first and last frame of its span.
        for word_index, frames in spans.items():
            aligned_words[word_index]["start"] = round(window_start + min(frames) * FRAME_SEC, 3)
            aligned_words[word_index]["end"] = round(window_start + (max(frames) + 1) * FRAME_SEC, 3)
            aligned_words[word_index]["aligned"] = True
        _widen(aligned_words)
        _fill_unaligned(aligned_words)
        return aligned_words

    def align(self, audio: np.ndarray, segments: list[dict], progress=None) -> list[dict]:
        """Re-time every segment. Returns new segment dicts in the same order."""
        aligned_segments = []
        segment_count = max(len(segments), 1)
        if progress:
            progress(0.0)
        # Each segment is aligned inside the gap between its neighbours.
        for index, segment in enumerate(segments):
            previous_end = segments[index - 1]["end"] if index > 0 else 0.0
            next_start = segments[index + 1]["start"] if index + 1 < len(segments) else len(audio) / SR
            words = self.align_segment(audio, segment, previous_end, next_start)
            aligned = dict(segment)
            aligned["words"] = words
            if words:
                aligned["start"], aligned["end"] = words[0]["start"], words[-1]["end"]
            aligned_segments.append(aligned)
            if progress:
                progress((index + 1) / segment_count)
        if progress:
            progress(1.0)
        return aligned_segments


def _widen(words: list[dict]) -> None:
    """Pad each aligned word by START_PAD and END_PAD, without crossing a neighbour."""
    aligned = [word for word in words if word.get("aligned")]
    # Each aligned word is widened, stopping at the neighbouring aligned word.
    for index, word in enumerate(aligned):
        earliest = aligned[index - 1]["end"] if index > 0 else 0.0
        latest = aligned[index + 1]["start"] if index + 1 < len(aligned) else float("inf")
        word["start"] = round(max(earliest, word["start"] - START_PAD, 0.0), 3)
        word["end"] = round(min(latest, word["end"] + END_PAD), 3)


def _fill_unaligned(words: list[dict]) -> None:
    """Keep unaligned words inside the gap between their aligned neighbours."""
    # Each word the aligner could not place is kept inside the gap between its aligned neighbours.
    for index, word in enumerate(words):
        if word.get("aligned"):
            continue
        earliest = max((words[earlier]["end"] for earlier in range(index) if words[earlier].get("aligned")),
                       default=None)
        latest = min((words[later]["start"] for later in range(index + 1, len(words)) if words[later].get("aligned")),
                     default=None)
        if earliest is not None and word["start"] < earliest:
            word["start"] = earliest
        if latest is not None and word["end"] > latest:
            word["end"] = latest
        # A word whose end was pushed before its start is collapsed to a point.
        if word["end"] < word["start"]:
            word["end"] = word["start"]
        word["aligned"] = False


def ctc_viterbi(log_probabilities: np.ndarray, tokens: list[int], blank: int):
    """Best CTC path. log_probabilities: (frames, labels) log-probs. Returns [(frame, state)]
    where states alternate blank/label: state 2k+1 is tokens[k]. None if no valid path."""
    frame_count = log_probabilities.shape[0]
    # CTC path states alternate blank, label, blank, label, ...
    states = [blank]
    # Each token is placed between two blanks.
    for token in tokens:
        states += [token, blank]
    state_count = len(states)
    states = np.array(states)
    # A label may skip the blank before it only when that label differs from the label two steps back.
    skip = np.zeros(state_count, dtype=bool)
    skip[3::2] = states[3::2] != states[1:-2:2]
    NEGATIVE = -1e30
    scores = np.full(state_count, NEGATIVE)
    scores[0] = log_probabilities[0, states[0]]
    # The first label can also start the path.
    if state_count > 1:
        scores[1] = log_probabilities[0, states[1]]
    backpointers = np.zeros((frame_count, state_count), dtype=np.int8)  # 0 stay, 1 from previous, 2 from two back
    # Each later frame keeps the best score that can reach each state.
    for frame in range(1, frame_count):
        stay = scores
        from_previous = np.concatenate([[NEGATIVE], scores[:-1]])
        from_two_back = np.where(skip, np.concatenate([[NEGATIVE, NEGATIVE], scores[:-2]]), NEGATIVE)
        candidates = np.stack([stay, from_previous, from_two_back])
        choice = np.argmax(candidates, axis=0)
        scores = candidates[choice, np.arange(state_count)] + log_probabilities[frame, states]
        backpointers[frame] = choice
    # The path ends on the last blank, or on the last label when that score is higher.
    end = state_count - 1 if state_count < 2 or scores[state_count - 1] >= scores[state_count - 2] else state_count - 2
    # A path that never reached a real score is not a valid alignment.
    if scores[end] < NEGATIVE / 2:
        return None
    path, state = [], end
    # The path is walked backward from the chosen end state.
    for frame in range(frame_count - 1, -1, -1):
        path.append((frame, state))
        state -= int(backpointers[frame, state])
    return path[::-1]
