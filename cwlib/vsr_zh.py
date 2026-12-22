"""Chinese lip reading for the review window.

Model: CNVSRC 2023 multi-speaker baseline, `model_avg_last5_cncvs_cnvsrc-multi.pth`
(DataoceanAI). The published multi-speaker score is 58.37% characters wrong.
The code is for non-commercial use. See docs/DATA_SOURCES.md.

The English lip reader and this one both ship a package named `espnet`, so this
reader runs in its own process. Mouth crops are the same 96x96 grey patches the
English reader uses, centre-cropped to 88x88.

Chinese lip words are shown in the Lips row. They are not mixed into the sound
transcript: on ordinary footage the lip text is often wrong, and the English
fusion step does not compare Chinese words.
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
CODE = ROOT / "third_party" / "cnvsrc"
CKPT = ROOT / "models" / "cnvsrc" / "model_avg_last5_cncvs_cnvsrc-multi.pth"
FRAME_SEC = 0.04
START_LEAD = 0.10
END_TAIL = 0.25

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
    return CKPT.is_file() and (CODE / "spm" / "unigram" / "unigram5000.model").is_file()


def _send(fh, obj) -> None:
    blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fh.write(struct.pack("<Q", len(blob)))
    fh.write(blob)
    fh.flush()


def _recv(fh):
    header = fh.read(8)
    if len(header) < 8:
        raise EOFError("Chinese lip reader closed")
    (n,) = struct.unpack("<Q", header)
    blob = fh.read(n)
    if len(blob) < n:
        raise EOFError("Chinese lip reader closed")
    return pickle.loads(blob)


def _worker():
    import torch

    # Libraries may print on import. Keep the pipe for the protocol only.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.path.insert(0, str(CODE))
    from datamodule.transforms import TextTransform
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.scorers.length_bonus import LengthBonus

    text = TextTransform()
    token_list = text.token_list
    model = E2E(len(token_list), SimpleNamespace(**_MODEL_ARGS))
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    model.eval()
    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(token_list))
    beam = BatchBeamSearch(
        beam_size=10, vocab_size=len(token_list),
        weights={"decoder": 0.7, "ctc": 0.3, "lm": 0.0, "length_bonus": 0.0},
        scorers=scorers, sos=model.sos, eos=model.eos, token_list=token_list,
        pre_beam_score_key="decoder",
    )
    _send(proto, ("ready", None))
    while True:
        msg = _recv(sys.stdin.buffer)
        if msg is None:
            break
        crops, t0 = msg
        try:
            _send(proto, ("ok", _recognise(torch, model, beam, token_list, crops, t0)))
        except Exception as exc:  # the parent turns this into a review-window error
            _send(proto, ("err", f"{type(exc).__name__}: {exc}"))


def _recognise(torch, model, beam, token_list, crops: np.ndarray, t0: float) -> list[dict]:
    if len(crops) < 10:
        return []
    x = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0
    o = (x.shape[1] - 88) // 2
    x = ((x[:, o:o + 88, o:o + 88] - 0.421) / 0.165)[:, None].unsqueeze(0)
    with torch.inference_mode():
        enc, _ = model.encoder(x, None)
        enc = enc.squeeze(0)
        hyps = beam(enc)
        if not hyps:
            return []
        yseq = [int(t) for t in hyps[0].yseq[1:]]
        if yseq and yseq[-1] == model.eos:
            yseq = yseq[:-1]
        if not yseq:
            return []
        ys_in = torch.tensor([[model.sos] + yseq])
        length = ys_in.shape[1]
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool))[None]
        dec, _ = model.decoder(ys_in, mask, enc[None], None)
        dec_lp = torch.log_softmax(dec[0].float(), -1)
        tok_dec_p = [float(dec_lp[i, t].exp()) for i, t in enumerate(yseq)]
        ctc_lp = model.ctc.log_softmax(enc[None])[0].float().cpu().numpy()

    from cwlib.align import ctc_viterbi

    path = ctc_viterbi(ctc_lp, yseq, blank=0)
    tok_frames: dict[int, list[int]] = {}
    if path is not None:
        for f, s in path:
            if s % 2 == 1:
                tok_frames.setdefault(s // 2, []).append(f)

    out = []
    n_frames = ctc_lp.shape[0]
    for i, t in enumerate(yseq):
        piece = token_list[t].replace("▁", "").strip()
        if not piece or piece in ("<blank>", "<eos>", "<unk>"):
            continue
        frames = tok_frames.get(i, [])
        if frames:
            a, b = min(frames), max(frames) + 1
        else:
            a = b = None
        ctc_p = float(np.mean([np.exp(ctc_lp[f, t]) for f in frames])) if frames else 0.0
        out.append({
            "word": piece,
            "spike_start": t0 + (a if a is not None else 0) * FRAME_SEC,
            "spike_end": t0 + (b if b is not None else n_frames) * FRAME_SEC,
            "p_dec_mean": tok_dec_p[i], "p_dec_min": tok_dec_p[i],
            "p_ctc": ctc_p, "n_tokens": 1, "timed": a is not None,
        })
    _fix_untimed(out)
    _span(out, t0 + n_frames * FRAME_SEC)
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


def _span(words: list[dict], window_end: float) -> None:
    for i, w in enumerate(words):
        prev_end = words[i - 1]["end"] if i > 0 else 0.0
        nxt = words[i + 1]["spike_start"] - START_LEAD if i + 1 < len(words) else window_end
        w["start"] = round(max(prev_end, w["spike_start"] - START_LEAD), 3)
        w["end"] = round(max(w["start"] + 0.04, min(nxt, w["spike_end"] + END_TAIL)), 3)


class ZhLipReader:
    def __init__(self):
        if not available():
            raise FileNotFoundError("Chinese lip-reading model is not installed (run tools/setup_models.py)")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=str(ROOT),
        )
        kind, payload = _recv(self._proc.stdout)
        if kind != "ready":
            err = self._proc.stderr.read().decode("utf-8", "replace")
            raise RuntimeError(f"Chinese lip reader failed to start: {payload}\n{err}")
        atexit.register(self.close)

    def recognise(self, crops: np.ndarray, t0: float = 0.0) -> list[dict]:
        _send(self._proc.stdin, (np.ascontiguousarray(crops), float(t0)))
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


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
