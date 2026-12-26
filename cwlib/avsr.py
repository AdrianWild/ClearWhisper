"""English audio-visual speech recognition.

Model: Auto-AVSR `avsr_trlrwlrs2lrs3vox2avsp_base`, the joint audio and lip
checkpoint. The shipped visual lip reader stays the default. This reader runs
only when Advanced turns the audio-visual weights on, and only when the clip
has sound. The weights inherit the research terms of their training data.
See docs/DATA_SOURCES.md.

Each window is the same mouth crops the visual reader uses, plus the matching
16 kHz sound. Word times come from CTC alignment on the fused frames, the same
way the visual reader times a lip word. Confidence is the decoder probability.
There is no fitted confidence file for this checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUTO_AVSR = ROOT / "third_party" / "auto_avsr"
CKPT = ROOT / "models" / "auto_avsr" / "auto_avsr_av.safetensors"
FRAME_SEC = 0.04
MEAN, STD = 0.421, 0.165
SAMPLES_PER_FRAME = 640


def available() -> bool:
    """True when the audio-visual weights and the token files are both present."""
    units = AUTO_AVSR / "spm/unigram/unigram5000_units.txt"
    return CKPT.is_file() and units.is_file()


class AVReader:
    """Joint audio and lip reader. beam_size matches the visual reader."""

    needs_audio = True

    def __init__(self, device: str | None = None, beam_size: int = 10):
        import torch
        from safetensors.torch import load_file

        vendor = Path(__file__).resolve().parent
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from avsr_espnet.espnet.nets.batch_beam_search import BatchBeamSearch
        from avsr_espnet.espnet.nets.pytorch_backend.e2e_asr_conformer_av import E2E
        from avsr_espnet.espnet.nets.scorers.ctc import CTCPrefixScorer
        from avsr_espnet.espnet.nets.scorers.length_bonus import LengthBonus

        self.torch = torch
        self.device = device or "cpu"
        units = (AUTO_AVSR / "spm/unigram/unigram5000_units.txt").read_text(encoding="utf8").splitlines()
        self.token_list = ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]
        args = _backbone()
        self.model = E2E(len(self.token_list), args)
        raw = load_file(str(CKPT))
        state = {key[5:] if key.startswith("avsr.") else key: value for key, value in raw.items()}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"audio-visual weights do not match the model "
                f"({len(missing)} missing, {len(unexpected)} unexpected)"
            )
        self.model.to(self.device).eval()
        scorers = {
            "decoder": self.model.decoder,
            "ctc": CTCPrefixScorer(self.model.ctc, self.model.eos),
            "length_bonus": LengthBonus(len(self.token_list)),
            "lm": None,
        }
        self.beam = BatchBeamSearch(
            beam_size=beam_size, vocab_size=len(self.token_list),
            weights={"decoder": 0.9, "ctc": 0.1, "lm": 0.0, "length_bonus": 0.0},
            scorers=scorers, sos=self.model.sos, eos=self.model.eos, token_list=self.token_list,
            pre_beam_score_key="decoder",
        ).to(self.device).eval()

    def recognise(self, crops: np.ndarray, audio: np.ndarray, t0: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops and the matching sound."""
        torch = self.torch
        if len(crops) < 10 or audio is None or len(audio) == 0:
            return []
        video = self._prep_video(crops)
        wave = self._prep_audio(audio, len(crops))
        with torch.inference_mode():
            video_feat, _ = self.model.encoder(video, None)
            audio_feat, _ = self.model.aux_encoder(wave, None)
            enc = self.model.fusion(torch.cat((video_feat, audio_feat), dim=-1)).squeeze(0)
            hyps = self.beam(enc)
            if not hyps:
                return []
            yseq = [int(t) for t in hyps[0].asdict()["yseq"][1:]]
            if yseq and yseq[-1] == self.model.eos:
                yseq = yseq[:-1]
            if not yseq:
                return []
            ys_in = torch.tensor([[self.model.sos] + yseq], device=self.device)
            length = ys_in.shape[1]
            mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))[None]
            dec, _ = self.model.decoder(ys_in, mask, enc[None], None)
            dec_lp = torch.log_softmax(dec[0].float(), -1)
            tok_dec_p = [float(dec_lp[i, t].exp()) for i, t in enumerate(yseq)]
            ctc_lp = self.model.ctc.log_softmax(enc[None])[0].float().cpu().numpy()

        from .align import ctc_viterbi
        from .vsr import _fix_untimed, span_words

        path = ctc_viterbi(ctc_lp, yseq, blank=0)
        tok_frames: dict[int, list[int]] = {}
        if path is not None:
            for frame, state in path:
                if state % 2 == 1:
                    tok_frames.setdefault(state // 2, []).append(frame)

        words, cur = [], None
        for i, token in enumerate(yseq):
            piece = self.token_list[token]
            if piece.startswith("▁") or cur is None:
                cur = {"pieces": [], "toks": []}
                words.append(cur)
            cur["pieces"].append(piece)
            cur["toks"].append(i)
        out = []
        n_frames = ctc_lp.shape[0]
        for word in words:
            text = "".join(word["pieces"]).replace("▁", "").strip()
            if not text:
                continue
            frames = [f for i in word["toks"] for f in tok_frames.get(i, [])]
            if frames:
                start, end = min(frames), max(frames) + 1
            else:
                start = end = None
            ctc_p = float(np.mean([
                np.exp(ctc_lp[f, yseq[i]]) for i in word["toks"] for f in tok_frames.get(i, [])
            ])) if frames else 0.0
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

    def _prep_video(self, crops: np.ndarray):
        torch = self.torch
        frames = torch.from_numpy(crops).float() / 255.0
        offset = (frames.shape[1] - 88) // 2
        frames = frames[:, offset:offset + 88, offset:offset + 88]
        frames = (frames - MEAN) / STD
        return frames[:, None].unsqueeze(0).to(self.device)

    def _prep_audio(self, audio: np.ndarray, n_frames: int):
        torch = self.torch
        need = n_frames * SAMPLES_PER_FRAME
        wave = np.asarray(audio, dtype=np.float32)
        if len(wave) < need:
            wave = np.pad(wave, (0, need - len(wave)))
        else:
            wave = wave[:need]
        tensor = torch.from_numpy(wave).to(self.device)
        tensor = torch.nn.functional.layer_norm(tensor, tensor.shape, eps=1e-8)
        return tensor.unsqueeze(-1).unsqueeze(0)


def _backbone():
    """Architecture values published with the Auto-AVSR audio-visual checkpoint."""
    from types import SimpleNamespace

    return SimpleNamespace(
        adim=768, aheads=12, eunits=3072, elayers=12, transformer_input_layer="conv3d",
        dropout_rate=0.1, transformer_attn_dropout_rate=0.1,
        transformer_encoder_attn_layer_type="rel_mha", macaron_style=True,
        use_cnn_module=True, cnn_module_kernel=31, zero_triu=False, a_upsample_ratio=1,
        relu_type="swish", ddim=768, dheads=12, dunits=3072, dlayers=6, lsm_weight=0.1,
        transformer_length_normalized_loss=False, mtlalpha=0.1, ctc_type="builtin",
        rel_pos_type="latest",
        aux_adim=768, aux_aheads=12, aux_eunits=3072, aux_elayers=12,
        aux_transformer_input_layer="conv1d", aux_dropout_rate=0.1,
        aux_transformer_attn_dropout_rate=0.1,
        aux_transformer_encoder_attn_layer_type="rel_mha", aux_macaron_style=True,
        aux_use_cnn_module=True, aux_cnn_module_kernel=31, aux_zero_triu=False,
        aux_a_upsample_ratio=1, aux_relu_type="swish", aux_dunits=3072, aux_dlayers=6,
        aux_lsm_weight=0.1, aux_transformer_length_normalized_loss=False, aux_mtlalpha=0.1,
        aux_ctc_type="builtin", aux_rel_pos_type="latest",
        fusion_hdim=8192, fusion_norm="batchnorm",
    )
