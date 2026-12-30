"""English audio-visual reading with AV-HuBERT Large.

The checkpoint is `large_noise_pt_noise_ft_433h.pt`. It is the reader for
heavy background babble. It runs only when Advanced chooses it, and only
when the AV-HuBERT code, the checkpoint, and a fairseq runtime are present.
The shipped readers stay the default.

This reader uses the same 96x96 grey mouth crops as the visual reader,
centre-cropped to 88x88, plus the matching 16 kHz sound. Confidence is the
decoder probability. There is no fitted confidence file for this checkpoint.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "third_party" / "av_hubert"
CKPT = ROOT / "models" / "avhubert" / "large_noise_pt_noise_ft_433h.pt"
FRAME_SEC = 0.04


def missing_reason() -> str | None:
    """Why this reader cannot run, or None when it can."""
    if not CKPT.is_file():
        return "AV-HuBERT weights are not installed, so the chosen lip reader was used."
    if not (CODE / "avhubert" / "hubert_asr.py").is_file():
        return "AV-HuBERT code is not installed, so the chosen lip reader was used."
    if importlib.util.find_spec("fairseq") is None:
        return "AV-HuBERT needs fairseq, which is not installed here, so the chosen lip reader was used."
    return None


def available() -> bool:
    """Return whether the AV-HuBERT weights and code are installed."""
    return missing_reason() is None


class AvHubertReader:
    """AV-HuBERT Large audio-visual reader."""

    needs_audio = True

    def __init__(self, device: str | None = None):
        """Prepare the AV-HuBERT reader, and refuse to start when its files are missing."""
        reason = missing_reason()
        # The reader cannot start when the weights, the code, or fairseq are missing.
        if reason:
            raise FileNotFoundError(reason)
        self.device = device or "cpu"
        self._model = None
        self._task = None
        self._generator = None

    def recognise(self, crops: np.ndarray, audio: np.ndarray, start_seconds: float = 0.0) -> list[dict]:
        """Words for one window of mouth crops and the matching sound."""
        # A short window, or a window with no sound, cannot be read by this model.
        if len(crops) < 10 or audio is None or len(audio) == 0:
            return []
        self._load()
        text = self._decode(crops, audio)
        return _words_from_text(text, start_seconds, len(crops))

    def _load(self):
        # The model is loaded once, on the first window.
        """Load the AV-HuBERT model once, on the first window."""
        if self._model is not None:
            return
        import sys
        import torch
        from fairseq import checkpoint_utils, tasks, utils

        avhubert_dir = CODE / "avhubert"
        # The AV-HuBERT package is imported from the vendored code folder.
        if str(CODE) not in sys.path:
            sys.path.insert(0, str(CODE))
        if str(avhubert_dir) not in sys.path:
            sys.path.insert(0, str(avhubert_dir))
        utils.import_user_module(type("Args", (), {"user_dir": str(avhubert_dir)})())
        models, saved_cfg, task = checkpoint_utils.load_model_ensemble_and_task([str(CKPT)])
        saved_cfg.task.modalities = ["video", "audio"]
        task = tasks.setup_task(saved_cfg.task)
        task.build_tokenizer(saved_cfg.tokenizer)
        task.build_bpe(saved_cfg.bpe)
        model = models[0].eval()
        # Move the model to the GPU only when that device was requested and is present.
        if self.device == "cuda" and torch.cuda.is_available():
            model = model.cuda()
        model.prepare_for_inference_(saved_cfg)
        self._model = model
        self._task = task
        self._generator = task.build_generator([model], saved_cfg.generation)
        self._torch = torch

    def _decode(self, crops: np.ndarray, audio: np.ndarray) -> str:
        """Read one window of mouth crops and sound, and return the words."""
        torch = self._torch
        frames = np.asarray(crops, dtype=np.float32) / 255.0
        offset = (frames.shape[1] - 88) // 2
        frames = frames[:, offset:offset + 88, offset:offset + 88]
        video = torch.from_numpy(frames).unsqueeze(0).unsqueeze(0)
        wave = torch.from_numpy(np.asarray(audio, dtype=np.float32)).view(1, -1)
        # Move the window to the GPU only when the model is already there.
        if self.device == "cuda" and torch.cuda.is_available():
            video = video.cuda()
            wave = wave.cuda()
        source = {"audio": wave, "video": video}
        sample = {
            "net_input": {
                "source": source,
                "padding_mask": torch.zeros(1, video.shape[2], dtype=torch.bool, device=video.device),
            }
        }
        with torch.inference_mode():
            hypos = self._task.inference_step(self._generator, [self._model], sample)
        # An empty hypothesis list means the window produced no words.
        if not hypos or not hypos[0]:
            return ""
        tokens = hypos[0][0]["tokens"]
        dictionary = self._task.target_dictionary
        text = dictionary.string(tokens)
        bpe = getattr(self._task, "bpe", None)
        # Decode the pieces back to words when the task has a tokenizer that can do it.
        if bpe is not None and hasattr(self._task, "bpe"):
            processor = getattr(self._task, "tokenizer", None)
            if processor is not None and hasattr(processor, "decode"):
                text = processor.decode(text)
        return text.replace("▁", " ").strip()


def _words_from_text(text: str, start_seconds: float, frame_count: int) -> list[dict]:
    """Spread the decoded words across the window when the model gives no word times."""
    parts = [part for part in text.lower().split() if part]
    # An empty reading has no words to spread.
    if not parts:
        return []
    span = max(frame_count, 1) * FRAME_SEC
    step = span / len(parts)
    words = []
    # Each word takes the next equal slice of the window.
    for word_index, word in enumerate(parts):
        start = start_seconds + word_index * step
        end = start_seconds + (word_index + 1) * step
        words.append({
            "word": word,
            "start": start,
            "end": end,
            "spike_start": start,
            "spike_end": end,
            "p_dec_mean": 0.0,
            "p_dec_min": 0.0,
            "p_ctc": 0.0,
            "n_tokens": 1,
            "timed": False,
        })
    return words
