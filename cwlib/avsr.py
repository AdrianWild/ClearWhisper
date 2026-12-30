"""English audio-visual speech recognition.

Model: Auto-AVSR `avsr_trlrwlrs2lrs3vox2avsp_base`, the joint audio and lip
checkpoint. The shipped visual lip reader stays the default. This reader runs
only when Advanced turns the audio-visual weights on, and only when the clip
has sound. The weights inherit the research terms of their training data.
See docs/FOOTAGE.md.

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
        """Load the audio-visual reader and its beam search."""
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
        self.token_list = ["<blank>"] + [unit.split()[0] for unit in units] + ["<eos>"]
        args = _backbone()
        self.model = E2E(len(self.token_list), args)
        raw = load_file(str(CKPT))
        state = {key[5:] if key.startswith("avsr.") else key: value for key, value in raw.items()}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        # A missing or extra weight means this checkpoint is not the published model.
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

    def recognise(self, crops: np.ndarray, audio: np.ndarray, start_seconds: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops and the matching sound."""
        torch = self.torch
        # A short window, or a window with no sound, cannot be read by this model.
        if len(crops) < 10 or audio is None or len(audio) == 0:
            return []
        video = self._prep_video(crops)
        wave = self._prep_audio(audio, len(crops))
        with torch.inference_mode():
            video_features, _ = self.model.encoder(video, None)
            audio_features, _ = self.model.aux_encoder(wave, None)
            encoded = self.model.fusion(torch.cat((video_features, audio_features), dim=-1)).squeeze(0)
            hypotheses = self.beam(encoded)
            # The beam found no reading for this window.
            if not hypotheses:
                return []
            token_ids = [int(token) for token in hypotheses[0].asdict()["yseq"][1:]]
            # Drop the end token when the decoder included it.
            if token_ids and token_ids[-1] == self.model.eos:
                token_ids = token_ids[:-1]
            # An empty token list means the window produced no words.
            if not token_ids:
                return []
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
        from .vsr import _fix_untimed, span_words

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
            frames = [
                frame
                for token_index in word["token_indexes"]
                for frame in token_frames.get(token_index, [])
            ]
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

    def _prep_video(self, crops: np.ndarray):
        """Crop and scale the mouth frames for the audio-visual reader."""
        torch = self.torch
        frames = torch.from_numpy(crops).float() / 255.0
        offset = (frames.shape[1] - 88) // 2
        frames = frames[:, offset:offset + 88, offset:offset + 88]
        frames = (frames - MEAN) / STD
        return frames[:, None].unsqueeze(0).to(self.device)

    def _prep_audio(self, audio: np.ndarray, frame_count: int):
        """Pad or trim the sound so it matches the frames."""
        torch = self.torch
        needed = frame_count * SAMPLES_PER_FRAME
        wave = np.asarray(audio, dtype=np.float32)
        # Pad a short window, and trim a long one, so the sound matches the frames.
        if len(wave) < needed:
            wave = np.pad(wave, (0, needed - len(wave)))
        else:
            wave = wave[:needed]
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
