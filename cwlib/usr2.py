"""English lip reading with USR 2.0 Huge.

The checkpoint is `huge_high_resource_lrs2lrs3vox2avsp.pth`. It reads lips
alone, or lips together with the sound. The shipped Auto-AVSR reader stays
the default. USR 2.0 runs in its own process because its `espnet` package
would otherwise replace the one Auto-AVSR uses.

Mouth crops are the same 96x96 grey patches the visual reader uses, centre
cropped to 88x88. Word times come from CTC alignment. Confidence is the
decoder probability. There is no fitted confidence file for this checkpoint.
The weights inherit the research terms of their training data.
"""
from __future__ import annotations

import atexit
import os
import pickle
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "third_party" / "usr2"
CKPT = ROOT / "models" / "usr2" / "huge_high_resource_lrs2lrs3vox2avsp.pth"
FRAME_SEC = 0.04
SAMPLES_PER_FRAME = 640
BEAM_SIZE = 40

_HUGE = dict(
    idim=512, adim=1280, aheads=16, eunits=5120, elayers=32,
    ddim=1280, dheads=16, dunits=5120, dlayers=9, gamma_init=0.1,
)


def available() -> bool:
    """True when the USR 2.0 code and the Huge checkpoint are both present."""
    units = CODE / "utils" / "labels" / "unigram1000_units.txt"
    return CKPT.is_file() and units.is_file() and (CODE / "espnet").is_dir()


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
        raise EOFError("USR 2.0 reader closed")
    (byte_count,) = struct.unpack("<Q", header)
    blob = pipe.read(byte_count)
    # A short body means the worker closed before the message finished.
    if len(blob) < byte_count:
        raise EOFError("USR 2.0 reader closed")
    return pickle.loads(blob)


class Usr2Reader:
    """USR 2.0 Huge reader. Pass audio to `recognise` for the audio-visual path."""

    needs_audio = False

    def __init__(self, modality: str = "v", device: str | None = None):
        # The reader is either lips alone, or lips with the sound.
        """Start the USR 2.0 worker for lips, or for lips with sound."""
        if modality not in ("v", "av"):
            raise ValueError("USR 2.0 modality must be v or av")
        # The checkpoint and the model code both have to be present.
        if not available():
            raise FileNotFoundError(
                "USR 2.0 Huge weights are not installed (run tools/setup_models.py --usr2)"
            )
        self.needs_audio = modality == "av"
        self.modality = modality
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", modality, device or "cpu"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=str(ROOT),
        )
        kind, payload = _recv(self._proc.stdout)
        # The worker must answer ready before any window is sent.
        if kind != "ready":
            error_text = self._proc.stderr.read().decode("utf-8", "replace")
            raise RuntimeError(f"USR 2.0 reader failed to start: {payload}\n{error_text}")
        atexit.register(self.close)

    def recognise(self, crops: np.ndarray, audio: np.ndarray | None = None, start_seconds: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops. Audio is required on the audio-visual path."""
        wave = None if audio is None else np.ascontiguousarray(audio, dtype=np.float32)
        _send(self._proc.stdin, (np.ascontiguousarray(crops), wave, float(start_seconds)))
        kind, payload = _recv(self._proc.stdout)
        # Anything other than ok is the worker's error text.
        if kind != "ok":
            raise RuntimeError(payload)
        return payload

    def close(self):
        # Ask a still-running worker to stop, then wait for it.
        """Ask the worker to stop, then wait for it."""
        if self._proc.poll() is None:
            try:
                _send(self._proc.stdin, None)
            except (BrokenPipeError, OSError):
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.terminate()


def _worker(modality: str, device: str):
    """Run the USR 2.0 reader in the worker process."""
    import torch

    proto = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.path.insert(0, str(CODE))
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.scorers.length_bonus import LengthBonus
    from utils.utils import UNIGRAM1000_LIST

    token_list = UNIGRAM1000_LIST
    model = E2E(len(token_list), **_HUGE)
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    # A compiled checkpoint prefixes every weight with _orig_mod.
    if any(key.startswith("_orig_mod.") for key in checkpoint):
        checkpoint = {key.replace("_orig_mod.", "", 1): value for key, value in checkpoint.items()}
    # A training checkpoint keeps the backbone weights under model.backbone.
    if any(key.startswith("model.backbone.") for key in checkpoint):
        checkpoint = {
            key.replace("model.backbone.", "", 1): value
            for key, value in checkpoint.items()
            if key.startswith("model.backbone.")
        }
    model.load_state_dict(checkpoint)
    model.to(device).eval()
    scorers = model.scorers()
    scorers["length_bonus"] = LengthBonus(len(token_list))
    beam = BatchBeamSearch(
        beam_size=BEAM_SIZE, vocab_size=len(token_list),
        weights={"decoder": 0.9, "ctc": 0.1, "length_bonus": 0.0},
        scorers=scorers, sos=model.sos, eos=model.eos, token_list=token_list,
        pre_beam_score_key="decoder",
    ).to(device).eval()
    _send(proto, ("ready", None))
    # Read one window at a time until the parent sends a stop message.
    while True:
        message = _recv(sys.stdin.buffer)
        # A stop message ends the worker.
        if message is None:
            break
        crops, audio, start_seconds = message
        try:
            words = _recognise(torch, model, beam, token_list, crops, audio, start_seconds, modality, device)
            _send(proto, ("ok", words))
        except Exception as exc:
            _send(proto, ("err", f"{type(exc).__name__}: {exc}"))


def _recognise(torch, model, beam, token_list, crops, audio, start_seconds, modality, device) -> list[dict]:
    # A window shorter than 10 frames is too short to read.
    """Read one window and return its words."""
    if len(crops) < 10:
        return []
    # The audio-visual path needs the matching sound.
    if modality == "av" and (audio is None or len(audio) == 0):
        return []
    frames = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0
    offset = (frames.shape[1] - 88) // 2
    frames = frames[:, offset:offset + 88, offset:offset + 88]
    video = ((frames - 0.421) / 0.165).unsqueeze(0).to(device)
    wave = None
    # Only the audio-visual path prepares the sound.
    if modality == "av":
        needed = len(crops) * SAMPLES_PER_FRAME
        samples = np.asarray(audio, dtype=np.float32)
        # Pad a short window, and trim a long one, so the sound matches the frames.
        if len(samples) < needed:
            samples = np.pad(samples, (0, needed - len(samples)))
        else:
            samples = samples[:needed]
        wave = torch.from_numpy(samples).to(device).view(1, -1, 1)
    with torch.inference_mode():
        # The audio-visual encoder and the lip-only encoder use different CTC heads.
        if modality == "av":
            encoded = model.encoder(xs_v=video, xs_a=wave)
            ctc = model.ctc_av
        else:
            encoded = model.encoder(xs_v=video)
            ctc = model.ctc_v
        encoded = encoded.squeeze(0)
        hypotheses = beam(encoded, modality=modality, maxlenratio=0.0, minlenratio=0.0)
        # The beam found no reading for this window.
        if not hypotheses:
            return []
        token_ids = [int(token) for token in hypotheses[0].yseq[1:]]
        # Drop the end token when the decoder included it.
        if token_ids and token_ids[-1] == model.eos:
            token_ids = token_ids[:-1]
        # An empty token list means the window produced no words.
        if not token_ids:
            return []
        decoder_input = torch.tensor([[model.sos] + token_ids], device=device)
        token_count = decoder_input.shape[1]
        mask = torch.tril(torch.ones(token_count, token_count, dtype=torch.bool, device=device))[None]
        decoded, _ = model.decoder(decoder_input, mask, encoded[None], None)
        decoder_log_probabilities = torch.log_softmax(decoded[0].float(), -1)
        token_decoder_probabilities = [
            float(decoder_log_probabilities[token_index, token].exp())
            for token_index, token in enumerate(token_ids)
        ]
        ctc_log_probabilities = ctc.log_softmax(encoded[None])[0].float().cpu().numpy()

    from cwlib.align import ctc_viterbi
    from cwlib.vsr import _fix_untimed, span_words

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
        piece = token_list[token]
        if piece.startswith("▁") or current is None:
            current = {"pieces": [], "token_indexes": []}
            words.append(current)
        current["pieces"].append(piece)
        current["token_indexes"].append(token_index)
    recognised = []
    frame_count = ctc_log_probabilities.shape[0]
    # Turn each group of pieces into one word.
    for word in words:
        text = "".join(word["pieces"]).replace("▁", "").replace("<space>", " ").strip()
        # A word made only of the word mark has no letters to keep.
        if not text:
            continue
        aligned_frames = [
            frame
            for token_index in word["token_indexes"]
            for frame in token_frames.get(token_index, [])
        ]
        # Use the aligned frames when the alignment found them.
        if aligned_frames:
            start_frame, end_frame = min(aligned_frames), max(aligned_frames) + 1
        else:
            start_frame = end_frame = None
        ctc_probability = float(np.mean([
            np.exp(ctc_log_probabilities[frame, token_ids[token_index]])
            for token_index in word["token_indexes"]
            for frame in token_frames.get(token_index, [])
        ])) if aligned_frames else 0.0
        decoder_probabilities = [
            token_decoder_probabilities[token_index] for token_index in word["token_indexes"]
        ]
        recognised.append({
            "word": text.lower(),
            "spike_start": start_seconds + (start_frame if start_frame is not None else 0) * FRAME_SEC,
            "spike_end": start_seconds + (end_frame if end_frame is not None else frame_count) * FRAME_SEC,
            "p_dec_mean": float(np.mean(decoder_probabilities)),
            "p_dec_min": float(np.min(decoder_probabilities)),
            "p_ctc": ctc_probability, "n_tokens": len(word["token_indexes"]), "timed": start_frame is not None,
        })
    _fix_untimed(recognised)
    span_words(recognised, start_seconds + frame_count * FRAME_SEC)
    return recognised


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    _worker(sys.argv[2], sys.argv[3])
