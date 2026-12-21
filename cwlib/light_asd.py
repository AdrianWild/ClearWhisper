"""Light-ASD active-speaker scores (Liao et al., CVPR 2023).

The network and the AVA checkpoint are from Junhua-Liao/Light-ASD, MIT licence.
See cwlib/LIGHT_ASD_LICENSE. Preprocessing follows that repository's demo:
a 112x112 grey face crop and 13 MFCC coefficients, scored in windows of
1 to 6 seconds and averaged.

A score is the model's speaking logit. The published demo treats a score
at or above 0 as speaking. Frames where the face was not seen stay NaN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "light_asd" / "pretrain_AVA_CVPR.model"
WEIGHTS_SHA256 = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
CROP_SCALE = 0.40
DURATIONS = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6)

_model = None


def _build():
    import torch
    import torch.nn as nn

    class AudioBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.relu = nn.ReLU()
            self.m_3 = nn.Conv2d(cin, cout, (3, 1), padding=(1, 0), bias=False)
            self.bn_m_3 = nn.BatchNorm2d(cout, momentum=0.01, eps=0.001)
            self.t_3 = nn.Conv2d(cout, cout, (1, 3), padding=(0, 1), bias=False)
            self.bn_t_3 = nn.BatchNorm2d(cout, momentum=0.01, eps=0.001)
            self.m_5 = nn.Conv2d(cin, cout, (5, 1), padding=(2, 0), bias=False)
            self.bn_m_5 = nn.BatchNorm2d(cout, momentum=0.01, eps=0.001)
            self.t_5 = nn.Conv2d(cout, cout, (1, 5), padding=(0, 2), bias=False)
            self.bn_t_5 = nn.BatchNorm2d(cout, momentum=0.01, eps=0.001)
            self.last = nn.Conv2d(cout, cout, (1, 1), bias=False)
            self.bn_last = nn.BatchNorm2d(cout, momentum=0.01, eps=0.001)

        def forward(self, x):
            a = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_m_3(self.m_3(x))))))
            b = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_m_5(self.m_5(x))))))
            return self.relu(self.bn_last(self.last(a + b)))

    class VisualBlock(nn.Module):
        def __init__(self, cin, cout, down=False):
            super().__init__()
            self.relu = nn.ReLU()
            stride = (1, 2, 2) if down else (1, 1, 1)
            self.s_3 = nn.Conv3d(cin, cout, (1, 3, 3), stride=stride, padding=(0, 1, 1), bias=False)
            self.bn_s_3 = nn.BatchNorm3d(cout, momentum=0.01, eps=0.001)
            self.t_3 = nn.Conv3d(cout, cout, (3, 1, 1), padding=(1, 0, 0), bias=False)
            self.bn_t_3 = nn.BatchNorm3d(cout, momentum=0.01, eps=0.001)
            self.s_5 = nn.Conv3d(cin, cout, (1, 5, 5), stride=stride, padding=(0, 2, 2), bias=False)
            self.bn_s_5 = nn.BatchNorm3d(cout, momentum=0.01, eps=0.001)
            self.t_5 = nn.Conv3d(cout, cout, (5, 1, 1), padding=(2, 0, 0), bias=False)
            self.bn_t_5 = nn.BatchNorm3d(cout, momentum=0.01, eps=0.001)
            self.last = nn.Conv3d(cout, cout, (1, 1, 1), bias=False)
            self.bn_last = nn.BatchNorm3d(cout, momentum=0.01, eps=0.001)

        def forward(self, x):
            a = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_s_3(self.s_3(x))))))
            b = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_s_5(self.s_5(x))))))
            return self.relu(self.bn_last(self.last(a + b)))

    class VisualEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = VisualBlock(1, 32, down=True)
            self.pool1 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.block2 = VisualBlock(32, 64)
            self.pool2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.block3 = VisualBlock(64, 128)
            self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        def forward(self, x):
            x = self.pool1(self.block1(x))
            x = self.pool2(self.block2(x))
            x = self.block3(x).transpose(1, 2)
            b, t, c, w, h = x.shape
            x = self.maxpool(x.reshape(b * t, c, w, h))
            return x.view(b, t, c)

    class AudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = AudioBlock(1, 32)
            self.pool1 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
            self.block2 = AudioBlock(32, 64)
            self.pool2 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
            self.block3 = AudioBlock(64, 128)

        def forward(self, x):
            x = self.pool1(self.block1(x))
            x = self.pool2(self.block2(x))
            x = self.block3(x)
            return torch.mean(x, dim=2, keepdim=True).squeeze(2).transpose(1, 2)

    class BGRU(nn.Module):
        def __init__(self, channel):
            super().__init__()
            self.gru_forward = nn.GRU(channel, channel, batch_first=True)
            self.gru_backward = nn.GRU(channel, channel, batch_first=True)
            self.gelu = nn.GELU()

        def forward(self, x):
            x, _ = self.gru_forward(x)
            x = self.gelu(x)
            x = torch.flip(x, dims=[1])
            x, _ = self.gru_backward(x)
            x = torch.flip(x, dims=[1])
            return self.gelu(x)

    class ASDModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.visualEncoder = VisualEncoder()
            self.audioEncoder = AudioEncoder()
            self.GRU = BGRU(128)

        def forward_visual_frontend(self, x):
            b, t, w, h = x.shape
            x = x.view(b, 1, t, w, h)
            x = (x / 255 - 0.4161) / 0.1688
            return self.visualEncoder(x)

        def forward_audio_frontend(self, x):
            return self.audioEncoder(x.unsqueeze(1).transpose(2, 3))

        def forward_audio_visual_backend(self, audio, visual):
            x = self.GRU(audio + visual)
            return torch.reshape(x, (-1, 128))

    class LossAV(nn.Module):
        def __init__(self):
            super().__init__()
            self.FC = nn.Linear(128, 2)

        def forward(self, x):
            return self.FC(x.squeeze(1))[:, 1]

    class Bundle(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ASDModel()
            self.lossAV = LossAV()

    return Bundle()


def available() -> bool:
    return WEIGHTS.exists()


def load():
    """Load the AVA checkpoint once. Raises FileNotFoundError if it is missing."""
    global _model
    if _model is None:
        import torch

        if not WEIGHTS.exists():
            raise FileNotFoundError(WEIGHTS)
        net = _build()
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        missing, unexpected = net.load_state_dict(state, strict=False)
        # lossV is part of the training checkpoint and is unused at inference.
        unexpected = [k for k in unexpected if not k.startswith("lossV.")]
        if missing or unexpected:
            raise RuntimeError(f"Light-ASD weights do not match the model: missing {missing}, extra {unexpected}")
        net.eval()
        _model = net
    return _model


def mfcc(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """13 MFCC coefficients, 100 frames a second, matching the Light-ASD demo.

    The demo reads 16-bit PCM. Float audio in -1..1 is scaled to that range.
    """
    from python_speech_features import mfcc as _mfcc

    pcm = np.asarray(audio)
    if np.issubdtype(pcm.dtype, np.floating):
        pcm = np.clip(pcm, -1.0, 1.0) * 32768.0
    return _mfcc(pcm, sr, numcep=13, winlen=0.025, winstep=0.010)


def face_crops(frames: list[np.ndarray], boxes: np.ndarray) -> np.ndarray:
    """112x112 grey crops for one face track. boxes: (n, 4) x0, y0, x1, y1."""
    import cv2
    from scipy import signal

    n = len(boxes)
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    if n >= 13:
        size = signal.medfilt(size, kernel_size=13)
        cx = signal.medfilt(cx, kernel_size=13)
        cy = signal.medfilt(cy, kernel_size=13)
    out = np.zeros((n, 112, 112), dtype=np.uint8)
    cs = CROP_SCALE
    for i, rgb in enumerate(frames):
        bs = float(size[i])
        if bs < 1:
            continue
        bsi = int(bs * (1 + 2 * cs))
        pad = cv2.copyMakeBorder(rgb, bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=(110, 110, 110))
        my, mx = cy[i] + bsi, cx[i] + bsi
        y0, y1 = int(my - bs), int(my + bs * (1 + 2 * cs))
        x0, x1 = int(mx - bs * (1 + cs)), int(mx + bs * (1 + cs))
        patch = pad[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
        if patch.size == 0:
            continue
        grey = cv2.cvtColor(cv2.resize(patch, (224, 224)), cv2.COLOR_RGB2GRAY)
        out[i] = grey[56:168, 56:168]
    return out


def _filled_boxes(track, n_frames: int) -> tuple[np.ndarray, int, int] | None:
    if len(track.frames) < 2:
        return None
    first, last = track.frames[0], track.frames[-1]
    idx = np.array(track.frames)
    raw = np.array(track.boxes, dtype=float)
    span = np.arange(first, last + 1)
    boxes = np.stack([np.interp(span, idx, raw[:, k]) for k in range(4)], axis=1)
    return boxes, first, last


def score_track(track, frames: list[np.ndarray], audio: np.ndarray, n_frames: int,
                fps: float = 25.0) -> np.ndarray:
    """Per-frame speaking logit for one face track. NaN where the face was absent."""
    import torch

    out = np.full(n_frames, np.nan)
    filled = _filled_boxes(track, n_frames)
    if filled is None or audio is None or len(audio) < 1600:
        return out
    boxes, first, last = filled
    crops = face_crops(frames[first:last + 1], boxes)
    feat = mfcc(audio)
    # Align the track's audio to its video frames, as the demo does.
    a0 = int(round(first / fps * 100))
    length = min((feat.shape[0] - a0) // 4, crops.shape[0])
    if length < 4:
        return out
    audio_feat = feat[a0:a0 + length * 4]
    video_feat = crops[:length]
    net = load()
    votes = []
    with torch.inference_mode():
        for duration in DURATIONS:
            scores = []
            steps = int(np.ceil(length / duration))
            for i in range(steps):
                a = audio_feat[i * duration * 100:(i + 1) * duration * 100]
                v = video_feat[i * duration * 25:(i + 1) * duration * 25]
                if len(a) < 4 or len(v) < 1:
                    continue
                # The audio encoder pools time by 4, so the window must be a multiple of 4 MFCC frames.
                a = a[: len(a) - len(a) % 4]
                v = v[: max(1, len(a) // 4)]
                if len(a) < 4 or len(v) < 1:
                    continue
                ta = torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(0)
                tv = torch.from_numpy(np.ascontiguousarray(v)).float().unsqueeze(0)
                embed_a = net.model.forward_audio_frontend(ta)
                embed_v = net.model.forward_visual_frontend(tv)
                # Front ends can differ by a frame when a window is short. Trim to the shorter one.
                t = min(embed_a.shape[1], embed_v.shape[1])
                logit = net.lossAV(net.model.forward_audio_visual_backend(embed_a[:, :t], embed_v[:, :t]))
                scores.extend(logit.cpu().numpy().tolist())
            if len(scores) >= length:
                votes.append(scores[:length])
    if not votes:
        return out
    mean = np.mean(np.array(votes), axis=0)
    seen = set(track.frames)
    for i, value in enumerate(mean):
        frame = first + i
        if frame in seen and frame < n_frames:
            out[frame] = float(value)
    return out


def score_tracks(tracks, frames: list[np.ndarray], audio: np.ndarray, n_frames: int,
                 fps: float = 25.0) -> dict[int, np.ndarray]:
    return {t.id: score_track(t, frames, audio, n_frames, fps) for t in tracks if len(t.frames) > fps}
