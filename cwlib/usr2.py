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


def _send(fh, obj) -> None:
    blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fh.write(struct.pack("<Q", len(blob)))
    fh.write(blob)
    fh.flush()


def _recv(fh):
    header = fh.read(8)
    if len(header) < 8:
        raise EOFError("USR 2.0 reader closed")
    (n,) = struct.unpack("<Q", header)
    blob = fh.read(n)
    if len(blob) < n:
        raise EOFError("USR 2.0 reader closed")
    return pickle.loads(blob)


class Usr2Reader:
    """USR 2.0 Huge reader. Pass audio to `recognise` for the audio-visual path."""

    needs_audio = False

    def __init__(self, modality: str = "v", device: str | None = None):
        if modality not in ("v", "av"):
            raise ValueError("USR 2.0 modality must be v or av")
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
        if kind != "ready":
            err = self._proc.stderr.read().decode("utf-8", "replace")
            raise RuntimeError(f"USR 2.0 reader failed to start: {payload}\n{err}")
        atexit.register(self.close)

    def recognise(self, crops: np.ndarray, audio: np.ndarray | None = None, t0: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops. Audio is required on the audio-visual path."""
        wave = None if audio is None else np.ascontiguousarray(audio, dtype=np.float32)
        _send(self._proc.stdin, (np.ascontiguousarray(crops), wave, float(t0)))
        kind, payload = _recv(self._proc.stdout)
        if kind != "ok":
            raise RuntimeError(payload)
        return payload

    def close(self):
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
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    if any(key.startswith("_orig_mod.") for key in ckpt):
        ckpt = {key.replace("_orig_mod.", "", 1): value for key, value in ckpt.items()}
    if any(key.startswith("model.backbone.") for key in ckpt):
        ckpt = {
            key.replace("model.backbone.", "", 1): value
            for key, value in ckpt.items()
            if key.startswith("model.backbone.")
        }
    model.load_state_dict(ckpt)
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
    while True:
        msg = _recv(sys.stdin.buffer)
        if msg is None:
            break
        crops, audio, t0 = msg
        try:
            words = _recognise(torch, model, beam, token_list, crops, audio, t0, modality, device)
            _send(proto, ("ok", words))
        except Exception as exc:
            _send(proto, ("err", f"{type(exc).__name__}: {exc}"))


def _recognise(torch, model, beam, token_list, crops, audio, t0, modality, device) -> list[dict]:
    if len(crops) < 10:
        return []
    if modality == "av" and (audio is None or len(audio) == 0):
        return []
    frames = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0
    offset = (frames.shape[1] - 88) // 2
    frames = frames[:, offset:offset + 88, offset:offset + 88]
    video = ((frames - 0.421) / 0.165).unsqueeze(0).to(device)
    wave = None
    if modality == "av":
        need = len(crops) * SAMPLES_PER_FRAME
        samples = np.asarray(audio, dtype=np.float32)
        if len(samples) < need:
            samples = np.pad(samples, (0, need - len(samples)))
        else:
            samples = samples[:need]
        wave = torch.from_numpy(samples).to(device).view(1, -1, 1)
    with torch.inference_mode():
        if modality == "av":
            enc = model.encoder(xs_v=video, xs_a=wave)
            ctc = model.ctc_av
        else:
            enc = model.encoder(xs_v=video)
            ctc = model.ctc_v
        enc = enc.squeeze(0)
        hyps = beam(enc, modality=modality, maxlenratio=0.0, minlenratio=0.0)
        if not hyps:
            return []
        yseq = [int(t) for t in hyps[0].yseq[1:]]
        if yseq and yseq[-1] == model.eos:
            yseq = yseq[:-1]
        if not yseq:
            return []
        ys_in = torch.tensor([[model.sos] + yseq], device=device)
        length = ys_in.shape[1]
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None]
        dec, _ = model.decoder(ys_in, mask, enc[None], None)
        dec_lp = torch.log_softmax(dec[0].float(), -1)
        tok_dec_p = [float(dec_lp[i, t].exp()) for i, t in enumerate(yseq)]
        ctc_lp = ctc.log_softmax(enc[None])[0].float().cpu().numpy()

    from cwlib.align import ctc_viterbi
    from cwlib.vsr import _fix_untimed, span_words

    path = ctc_viterbi(ctc_lp, yseq, blank=0)
    tok_frames: dict[int, list[int]] = {}
    if path is not None:
        for frame, state in path:
            if state % 2 == 1:
                tok_frames.setdefault(state // 2, []).append(frame)

    words, cur = [], None
    for i, token in enumerate(yseq):
        piece = token_list[token]
        if piece.startswith("▁") or cur is None:
            cur = {"pieces": [], "toks": []}
            words.append(cur)
        cur["pieces"].append(piece)
        cur["toks"].append(i)
    out = []
    n_frames = ctc_lp.shape[0]
    for word in words:
        text = "".join(word["pieces"]).replace("▁", "").replace("<space>", " ").strip()
        if not text:
            continue
        hit = [f for i in word["toks"] for f in tok_frames.get(i, [])]
        if hit:
            start, end = min(hit), max(hit) + 1
        else:
            start = end = None
        ctc_p = float(np.mean([
            np.exp(ctc_lp[f, yseq[i]]) for i in word["toks"] for f in tok_frames.get(i, [])
        ])) if hit else 0.0
        dec_ps = [tok_dec_p[i] for i in word["toks"]]
        out.append({
            "word": text.lower(),
            "spike_start": t0 + (start if start is not None else 0) * FRAME_SEC,
            "spike_end": t0 + (end if end is not None else n_frames) * FRAME_SEC,
            "p_dec_mean": float(np.mean(dec_ps)), "p_dec_min": float(np.min(dec_ps)),
            "p_ctc": ctc_p, "n_tokens": len(word["toks"]), "timed": start is not None,
        })
    _fix_untimed(out)
    span_words(out, t0 + n_frames * FRAME_SEC)
    return out


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    _worker(sys.argv[2], sys.argv[3])
