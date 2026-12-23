"""Pull the on-screen speaker's voice out of a mixture (VisualVoice, Gao and Grauman, CVPR 2021).

The network code is the authors' checkout in third_party/VisualVoice, commit e57e126.
The weights are CC BY-NC. This stage is off unless --separate is passed.

On eight GRID mixtures, Whisper small word error fell from 0.62 to 0.35.
On four AMI room-mic clips the full-meeting transcript did not improve
(0.53 to 0.56), because those references include people who are not the
face being separated. Report: docs/checks/separation_check.txt.
"""
from __future__ import annotations

import collections.abc
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "third_party" / "VisualVoice"
WEIGHTS = ROOT / "models" / "visualvoice"
SR = 16000
AUDIO_LEN = 2.55
N_FRAMES = 64

_nets = None


def available() -> bool:
    needed = ["lipreading_best.pth", "facial_best.pth", "unet_best.pth"]
    return REPO.exists() and all((WEIGHTS / name).exists() for name in needed)


def _shim():
    """The 2021 code imports torch._six and h5py. Current torch has neither name, and h5py is unused here."""
    if "torch._six" not in sys.modules:
        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        six.string_classes = (str,)
        six.int_classes = (int,)
        sys.modules["torch._six"] = six
    sys.modules.setdefault("h5py", types.ModuleType("h5py"))


def load():
    global _nets
    if _nets is None:
        import torch

        if not available():
            raise FileNotFoundError("VisualVoice code or weights are missing; run tools/setup_models.py")
        _shim()
        sys.path.insert(0, str(REPO))
        original = torch.load

        def load_cpu(*args, **kwargs):
            kwargs.setdefault("map_location", "cpu")
            kwargs.setdefault("weights_only", False)
            return original(*args, **kwargs)

        torch.load = load_cpu
        try:
            from models.models import ModelBuilder

            builder = ModelBuilder()
            lip = builder.build_lipreadingnet(str(REPO / "configs/lrw_snv1x_tcn2x.json"),
                                              str(WEIGHTS / "lipreading_best.pth"), extract_feats=True)
            face = builder.build_facial(pool_type="maxpool", fc_out=128, with_fc=True,
                                        weights=str(WEIGHTS / "facial_best.pth"))
            unet = builder.build_unet(ngf=64, input_nc=2, output_nc=2, audioVisual_feature_dim=1152,
                                      identity_feature_dim=128, weights=str(WEIGHTS / "unet_best.pth"))
        finally:
            torch.load = original
        for net in (lip, face, unet):
            net.eval()
        _nets = (lip, face, unet)
    return _nets


def _identity(frames, track):
    import torch
    from PIL import Image
    from torchvision import transforms

    index = len(track.frames) // 2
    rgb = frames[track.frames[index]]
    x0, y0, x1, y1 = [int(v) for v in track.boxes[index]]
    height, width = rgb.shape[:2]
    pad = int(0.3 * max(x1 - x0, y1 - y0))
    crop = rgb[max(0, y0 - pad):min(height, y1 + pad), max(0, x0 - pad):min(width, x1 + pad)]
    image = Image.fromarray(crop).convert("RGB").resize((224, 224))
    tensor = transforms.ToTensor()(image)
    tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(tensor)
    return tensor.unsqueeze(0)


def separate_face(audio: np.ndarray, frames, track, mouth: np.ndarray) -> np.ndarray:
    """Return audio with the given face's voice kept and other sound reduced."""
    import torch

    _shim()
    sys.path.insert(0, str(REPO))
    from data.audioVisual_dataset import generate_spectrogram_complex, get_preprocessing_pipelines
    from utils import utils

    lip, face, unet = load()
    preprocess = get_preprocessing_pipelines()["test"]
    mix = np.asarray(audio, dtype=np.float32)
    n = len(mix)
    window = int(AUDIO_LEN * SR)
    if n < window:
        mix = np.pad(mix, (0, window - n))
        n = len(mix)
    separated = np.zeros(n, dtype=np.float32)
    hits = np.zeros(n, dtype=np.float32)
    starts = list(range(0, max(1, n - window + 1), window))
    if starts[-1] != n - window:
        starts.append(n - window)
    identity = _identity(frames, track)
    with torch.inference_mode():
        identity_feat = face.forward(identity)
        for start in starts:
            segment = mix[start:start + window]
            rms = max(1e-4, float(np.sqrt(np.mean(segment ** 2))))
            normalizer = 0.07 / rms
            spec = generate_spectrogram_complex(segment * normalizer, 400, 160, 512)
            spec_t = torch.from_numpy(spec).float().unsqueeze(0)
            frame0 = int(round(start / SR * 25))
            roi = mouth[frame0:frame0 + N_FRAMES]
            if len(roi) < N_FRAMES:
                pad = N_FRAMES - len(roi)
                roi = np.pad(roi, ((0, pad), (0, 0), (0, 0)), mode="edge") if len(roi) else np.zeros((N_FRAMES, 96, 96), np.uint8)
            roi = preprocess(roi)
            roi_t = torch.from_numpy(np.asarray(roi)).float().unsqueeze(0).unsqueeze(0)
            lip_feat = lip.forward(roi_t, N_FRAMES)
            visual = torch.cat((identity_feat.repeat(1, 1, 1, lip_feat.shape[-1]), lip_feat), dim=1)
            mask = unet.forward(spec_t, visual, "Tanh").clamp(-5, 5).cpu().numpy()
            spec_np = spec_t.cpu().numpy()
            real = spec_np[0, 0, :-1] * mask[0, 0] - spec_np[0, 1, :-1] * mask[0, 1]
            imag = spec_np[0, 1, :-1] * mask[0, 0] + spec_np[0, 0, :-1] * mask[0, 1]
            real = np.concatenate((real, spec_np[0, 0, -1:]), axis=0)
            imag = np.concatenate((imag, spec_np[0, 1, -1:]), axis=0)
            wav = utils.istft_reconstruction_from_complex(real, imag, hop_length=160, length=window)
            separated[start:start + window] += (wav / normalizer).astype(np.float32)
            hits[start:start + window] += 1
    hits[hits == 0] = 1
    out = np.clip(separated / hits, -1, 1)
    return out[:len(audio)]


def separate_main_face(path, audio: np.ndarray, tracked=None) -> np.ndarray:
    """Keep the main face's voice. Pass `tracked` as (tracks, frame count, frames) to reuse a face pass."""
    from .face import main_track, mouth_crops, track_faces

    tracks, n, frames = tracked if tracked is not None else track_faces(path)
    track = main_track(tracks, n)
    if track is None:
        return audio
    return separate_face(audio, frames, track, mouth_crops(frames, track))
