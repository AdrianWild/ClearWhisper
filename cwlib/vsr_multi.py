"""Lip reading for Spanish, French, Arabic, and Chinese.

Model: ViSpeR visual base, `visper_vsr_base.pth` (Narayan et al., 2024).
The published visual scores are 39.4% words wrong for Spanish, 29.8% for French,
47.8% for Arabic, and 51.3% characters wrong for Chinese. The code and weights
are CC BY-NC. See docs/FOOTAGE.md.

The English lip reader and this one both ship a package named `espnet`, so this
reader runs in its own process. Mouth crops are the same 96x96 grey patches the
English reader uses, centre-cropped to 88x88.

These lip words are shown in the Lips row. They are not mixed into the sound
transcript. On ordinary footage the lip text can be wrong, and the English
fusion step does not compare these languages.
"""
from __future__ import annotations

import atexit
import os
import pickle
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "third_party" / "visper"
CKPT = ROOT / "models" / "visper" / "visper_vsr_base.pth"
UNITS = CODE / "spm" / "unigram" / "unigram_units.txt"
FRAME_SEC = 0.04
START_LEAD = 0.10
END_TAIL = 0.25
# Token ids from the published sentencepiece units. The decoder starts with this token.
LANG_TOKEN = {"en": 2, "ar": 3, "es": 4, "fr": 5, "zh": 6}
LIP_LANGUAGES = ("es", "fr", "ar", "zh")

_MODEL_ARGS = dict(
    adim=768, aheads=12, eunits=3072, elayers=12,
    transformer_input_layer="conv3d", dropout_rate=0.1,
    transformer_attn_dropout_rate=0.1,
    transformer_encoder_attn_layer_type="rel_mha",
    macaron_style=True, use_cnn_module=True, cnn_module_kernel=31,
    zero_triu=False, a_upsample_ratio=1, relu_type="swish",
    ddim=768, dheads=12, dunits=3072, dlayers=6,
    lsm_weight=0.1, transformer_length_normalized_loss=False,
    mtlalpha=0.1, ctc_type="builtin", rel_pos_type="latest",
)


def available() -> bool:
    """Return whether the multilingual lip-reading model is installed."""
    return CKPT.is_file() and UNITS.is_file()


def reads(language: str | None) -> bool:
    """Return whether this language has the multilingual lip reader."""
    return language in LIP_LANGUAGES


def _send(pipe, message) -> None:
    """Send one message on the worker pipe."""
    blob = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    pipe.write(struct.pack("<Q", len(blob)))
    pipe.write(blob)
    pipe.flush()


def _recv(pipe):
    """Read one message from the worker pipe."""
    header = pipe.read(8)
    # A short header means the worker closed the pipe.
    if len(header) < 8:
        raise EOFError("Multilingual lip reader closed")
    (byte_count,) = struct.unpack("<Q", header)
    blob = pipe.read(byte_count)
    # A short body means the worker closed before the message finished.
    if len(blob) < byte_count:
        raise EOFError("Multilingual lip reader closed")
    return pickle.loads(blob)


def _worker():
    """Run the multilingual lip reader in the worker process."""
    import torch

    # Libraries may print on import. Keep the pipe for the protocol only.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.path.insert(0, str(CODE))
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    from espnet.nets.scorers.length_bonus import LengthBonus

    units = UNITS.read_text(encoding="utf8").splitlines()
    token_list = ["<blank>"] + [unit.split()[0] for unit in units] + ["<eos>"]
    model = E2E(len(token_list), SimpleNamespace(**_MODEL_ARGS))
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    model.eval()
    scorers = {
        "decoder": model.decoder,
        "ctc": CTCPrefixScorer(model.ctc, model.eos),
        "length_bonus": LengthBonus(len(token_list)),
        "lm": None,
    }
    beam = BatchBeamSearch(
        beam_size=10, vocab_size=len(token_list),
        weights={"decoder": 0.9, "ctc": 0.1, "lm": 0.0, "length_bonus": 0.0},
        scorers=scorers, sos=model.sos, eos=model.eos, token_list=token_list,
        pre_beam_score_key="decoder",
    )
    _send(proto, ("ready", None))
    # Read one window at a time until the parent sends a stop message.
    while True:
        message = _recv(sys.stdin.buffer)
        # A stop message ends the worker.
        if message is None:
            break
        crops, start_seconds, language = message
        try:
            _send(proto, ("ok", _recognise(torch, model, beam, token_list, crops, start_seconds, language)))
        except Exception as exc:  # the parent turns this into a review-window error
            _send(proto, ("err", f"{type(exc).__name__}: {exc}"))


def _recognise(torch, model, beam, token_list, crops: np.ndarray, start_seconds: float, language: str) -> list[dict]:
    """Read one window of mouth crops and return its words."""
    # A window shorter than 10 frames is too short to read.
    if len(crops) < 10:
        return []
    language_token = LANG_TOKEN.get(language)
    # A language this reader does not know is left unread.
    if language_token is None:
        return []
    frames = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0
    offset = (frames.shape[1] - 88) // 2
    frames = ((frames[:, offset:offset + 88, offset:offset + 88] - 0.421) / 0.165)[:, None].unsqueeze(0)
    with torch.inference_mode():
        encoded, _ = model.encoder(frames, None)
        encoded = encoded.squeeze(0)
        hypotheses = beam(encoded, lang=language_token)
        # The beam found no reading for this window.
        if not hypotheses:
            return []
        token_ids = [int(token) for token in hypotheses[0].yseq[1:]]
        # The language token is a prompt, not a spoken word.
        if token_ids and token_ids[0] == language_token:
            token_ids = token_ids[1:]
        # Drop the end token when the decoder included it.
        if token_ids and token_ids[-1] == model.eos:
            token_ids = token_ids[:-1]
        # An empty token list means the window produced no words.
        if not token_ids:
            return []
        decoder_input = torch.tensor([[model.sos, language_token] + token_ids])
        token_count = decoder_input.shape[1]
        mask = torch.tril(torch.ones(token_count, token_count, dtype=torch.bool))[None]
        decoded, _ = model.decoder(decoder_input, mask, encoded[None], None)
        decoder_log_probabilities = torch.log_softmax(decoded[0].float(), -1)
        # The first decoder step predicts the language token. Word tokens start after it.
        token_decoder_probabilities = [
            float(decoder_log_probabilities[token_index + 1, token].exp())
            for token_index, token in enumerate(token_ids)
        ]
        ctc_log_probabilities = model.ctc.log_softmax(encoded[None])[0].float().cpu().numpy()

    from cwlib.align import ctc_viterbi

    path = ctc_viterbi(ctc_log_probabilities, token_ids, blank=0)
    token_frames: dict[int, list[int]] = {}
    # A successful alignment records the frames where each token was emitted.
    if path is not None:
        # Record the frame of each emitted token.
        for frame, state in path:
            # Odd states are the emitted tokens. Even states are blanks.
            if state % 2 == 1:
                token_frames.setdefault(state // 2, []).append(frame)

    grouped = _group_tokens(token_list, token_ids, language)
    recognised = []
    frame_count = ctc_log_probabilities.shape[0]
    # Each group of pieces becomes one word, or one Chinese character.
    for piece_text, token_indexes in grouped:
        aligned_frames = [frame for token_index in token_indexes for frame in token_frames.get(token_index, [])]
        # Use the aligned frames when the alignment found them.
        if aligned_frames:
            start_frame, end_frame = min(aligned_frames), max(aligned_frames) + 1
        else:
            start_frame = end_frame = None
        ctc_probability = (
            float(np.mean([
                np.exp(ctc_log_probabilities[frame, token_ids[token_index]])
                for token_index in token_indexes
                for frame in token_frames.get(token_index, [])
            ]))
            if aligned_frames else 0.0
        )
        decoder_probabilities = [token_decoder_probabilities[token_index] for token_index in token_indexes]
        recognised.append({
            "word": piece_text,
            "spike_start": start_seconds + (start_frame if start_frame is not None else 0) * FRAME_SEC,
            "spike_end": start_seconds + (end_frame if end_frame is not None else frame_count) * FRAME_SEC,
            "p_dec_mean": float(np.mean(decoder_probabilities)),
            "p_dec_min": float(np.min(decoder_probabilities)),
            "p_ctc": ctc_probability, "n_tokens": len(token_indexes), "timed": start_frame is not None,
        })
    _fix_untimed(recognised)
    _span(recognised, start_seconds + frame_count * FRAME_SEC)
    return recognised


def _group_tokens(token_list, token_ids, language: str) -> list[tuple[str, list[int]]]:
    """Group sentencepiece tokens into words. Chinese keeps each character."""
    grouped: list[tuple[str, list[int]]] = []
    current_text = ""
    current_indexes: list[int] = []
    # Each token is either the start of a word or a continuation of the current word.
    for token_index, token in enumerate(token_ids):
        piece = token_list[token]
        # Blank, end, unknown, and language tokens are not words.
        if not piece or piece in ("<blank>", "<eos>", "<unk>", "<en>", "<ar>", "<es>", "<fr>", "<zh>"):
            continue
        starts_word = piece.startswith("▁") or not current_indexes or language == "zh"
        # A new word closes the word already being built.
        if starts_word and current_indexes:
            grouped.append((current_text, current_indexes))
            current_text, current_indexes = "", []
        current_text += piece.replace("▁", "")
        current_indexes.append(token_index)
    # The last word is kept when the window produced one.
    if current_indexes and current_text.strip():
        grouped.append((current_text.strip(), current_indexes))
    cleaned = []
    # Latin and Arabic lip words are stored in lowercase, matching the English reader.
    for text, indexes in grouped:
        word = text.strip()
        # An empty piece has no letters to keep.
        if not word:
            continue
        cleaned.append((word if language == "zh" else word.lower(), indexes))
    return cleaned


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


def _span(words: list[dict], window_end: float) -> None:
    """Turn the spike times into word start and end times."""
    # Give each word a start and an end from its spike times.
    for word_index, word in enumerate(words):
        previous_end = words[word_index - 1]["end"] if word_index > 0 else 0.0
        next_limit = (
            words[word_index + 1]["spike_start"] - START_LEAD
            if word_index + 1 < len(words)
            else window_end
        )
        word["start"] = round(max(previous_end, word["spike_start"] - START_LEAD), 3)
        word["end"] = round(max(word["start"] + 0.04, min(next_limit, word["spike_end"] + END_TAIL)), 3)


class MultiLipReader:
    """The multilingual lip reader, running in its own process."""

    def __init__(self):
        """Start the multilingual lip-reader worker."""
        # The checkpoint and the model code both have to be present.
        if not available():
            raise FileNotFoundError("Multilingual lip-reading model is not installed (run tools/setup_models.py)")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=str(ROOT),
        )
        kind, payload = _recv(self._proc.stdout)
        # The worker must answer ready before any window is sent.
        if kind != "ready":
            error_text = self._proc.stderr.read().decode("utf-8", "replace")
            raise RuntimeError(f"Multilingual lip reader failed to start: {payload}\n{error_text}")
        atexit.register(self.close)
        self.language = "es"

    def recognise(self, crops: np.ndarray, start_seconds: float = 0.0, language: str | None = None) -> list[dict]:
        """Read the mouth crops and return the words."""
        spoken = language or self.language
        _send(self._proc.stdin, (np.ascontiguousarray(crops), float(start_seconds), spoken))
        kind, payload = _recv(self._proc.stdout)
        # Anything other than ok is the worker's error text.
        if kind != "ok":
            raise RuntimeError(payload)
        return payload

    def close(self):
        """Ask the worker to stop, then wait for it."""
        # Ask a still-running worker to stop, then wait for it.
        if self._proc.poll() is None:
            try:
                _send(self._proc.stdin, None)
            except (BrokenPipeError, OSError):
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.terminate()


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
