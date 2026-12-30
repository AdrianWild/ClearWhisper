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
    """Build the speaker model with the layer names the checkpoint uses."""
    import torch
    import torch.nn as nn

    class AudioBlock(nn.Module):
        """One sound block of the speaker model."""
        def __init__(self, input_channels, output_channels):
            """Build the short and long sound branches."""
            super().__init__()
            self.relu = nn.ReLU()
            self.m_3 = nn.Conv2d(input_channels, output_channels, (3, 1), padding=(1, 0), bias=False)
            self.bn_m_3 = nn.BatchNorm2d(output_channels, momentum=0.01, eps=0.001)
            self.t_3 = nn.Conv2d(output_channels, output_channels, (1, 3), padding=(0, 1), bias=False)
            self.bn_t_3 = nn.BatchNorm2d(output_channels, momentum=0.01, eps=0.001)
            self.m_5 = nn.Conv2d(input_channels, output_channels, (5, 1), padding=(2, 0), bias=False)
            self.bn_m_5 = nn.BatchNorm2d(output_channels, momentum=0.01, eps=0.001)
            self.t_5 = nn.Conv2d(output_channels, output_channels, (1, 5), padding=(0, 2), bias=False)
            self.bn_t_5 = nn.BatchNorm2d(output_channels, momentum=0.01, eps=0.001)
            self.last = nn.Conv2d(output_channels, output_channels, (1, 1), bias=False)
            self.bn_last = nn.BatchNorm2d(output_channels, momentum=0.01, eps=0.001)

        def forward(self, features):
            """Run the sound block and return the combined branches."""
            short_branch = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_m_3(self.m_3(features))))))
            long_branch = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_m_5(self.m_5(features))))))
            return self.relu(self.bn_last(self.last(short_branch + long_branch)))

    class VisualBlock(nn.Module):
        """One picture block of the speaker model."""
        def __init__(self, input_channels, output_channels, down=False):
            """Build the short and long picture branches."""
            super().__init__()
            self.relu = nn.ReLU()
            # The first visual block halves the picture. Later blocks keep the size.
            stride = (1, 2, 2) if down else (1, 1, 1)
            self.s_3 = nn.Conv3d(input_channels, output_channels, (1, 3, 3), stride=stride, padding=(0, 1, 1), bias=False)
            self.bn_s_3 = nn.BatchNorm3d(output_channels, momentum=0.01, eps=0.001)
            self.t_3 = nn.Conv3d(output_channels, output_channels, (3, 1, 1), padding=(1, 0, 0), bias=False)
            self.bn_t_3 = nn.BatchNorm3d(output_channels, momentum=0.01, eps=0.001)
            self.s_5 = nn.Conv3d(input_channels, output_channels, (1, 5, 5), stride=stride, padding=(0, 2, 2), bias=False)
            self.bn_s_5 = nn.BatchNorm3d(output_channels, momentum=0.01, eps=0.001)
            self.t_5 = nn.Conv3d(output_channels, output_channels, (5, 1, 1), padding=(2, 0, 0), bias=False)
            self.bn_t_5 = nn.BatchNorm3d(output_channels, momentum=0.01, eps=0.001)
            self.last = nn.Conv3d(output_channels, output_channels, (1, 1, 1), bias=False)
            self.bn_last = nn.BatchNorm3d(output_channels, momentum=0.01, eps=0.001)

        def forward(self, features):
            """Run the picture block and return the combined branches."""
            short_branch = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_s_3(self.s_3(features))))))
            long_branch = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_s_5(self.s_5(features))))))
            return self.relu(self.bn_last(self.last(short_branch + long_branch)))

    class VisualEncoder(nn.Module):
        """Encode the mouth frames."""
        def __init__(self):
            """Build the picture encoder."""
            super().__init__()
            self.block1 = VisualBlock(1, 32, down=True)
            self.pool1 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.block2 = VisualBlock(32, 64)
            self.pool2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.block3 = VisualBlock(64, 128)
            self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        def forward(self, frames):
            """Encode the mouth frames."""
            frames = self.pool1(self.block1(frames))
            frames = self.pool2(self.block2(frames))
            frames = self.block3(frames).transpose(1, 2)
            batch, time_steps, channels, width, height = frames.shape
            pooled = self.maxpool(frames.reshape(batch * time_steps, channels, width, height))
            return pooled.view(batch, time_steps, channels)

    class AudioEncoder(nn.Module):
        """Encode the sound features."""
        def __init__(self):
            """Build the sound encoder."""
            super().__init__()
            self.block1 = AudioBlock(1, 32)
            self.pool1 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
            self.block2 = AudioBlock(32, 64)
            self.pool2 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
            self.block3 = AudioBlock(64, 128)

        def forward(self, features):
            """Encode the sound features."""
            features = self.pool1(self.block1(features))
            features = self.pool2(self.block2(features))
            features = self.block3(features)
            return torch.mean(features, dim=2, keepdim=True).squeeze(2).transpose(1, 2)

    class BGRU(nn.Module):
        """Run the sequence model forward and backward."""
        def __init__(self, channels):
            """Build the two directions of the sequence model."""
            super().__init__()
            self.gru_forward = nn.GRU(channels, channels, batch_first=True)
            self.gru_backward = nn.GRU(channels, channels, batch_first=True)
            self.gelu = nn.GELU()

        def forward(self, sequence):
            """Run the sequence model in both directions."""
            forward_sequence, _forward_state = self.gru_forward(sequence)
            forward_sequence = self.gelu(forward_sequence)
            reversed_sequence = torch.flip(forward_sequence, dims=[1])
            backward_sequence, _backward_state = self.gru_backward(reversed_sequence)
            backward_sequence = torch.flip(backward_sequence, dims=[1])
            return self.gelu(backward_sequence)

    class ASDModel(nn.Module):
        """The speaker model: picture, sound, and the sequence that joins them."""
        def __init__(self):
            """Build the speaker model from the picture encoder, the sound encoder, and the sequence model."""
            super().__init__()
            self.visualEncoder = VisualEncoder()
            self.audioEncoder = AudioEncoder()
            self.GRU = BGRU(128)

        def forward_visual_frontend(self, crops):
            """Encode the mouth crops."""
            batch, time_steps, width, height = crops.shape
            frames = crops.view(batch, 1, time_steps, width, height)
            frames = (frames / 255 - 0.4161) / 0.1688
            return self.visualEncoder(frames)

        def forward_audio_frontend(self, coefficients):
            """Encode the sound coefficients."""
            return self.audioEncoder(coefficients.unsqueeze(1).transpose(2, 3))

        def forward_audio_visual_backend(self, audio, visual):
            """Combine the sound and the picture, then run the sequence model."""
            combined = self.GRU(audio + visual)
            return torch.reshape(combined, (-1, 128))

    class LossAV(nn.Module):
        """Turn the joined features into a speaking score."""
        def __init__(self):
            """Build the speaking score layer."""
            super().__init__()
            self.FC = nn.Linear(128, 2)

        def forward(self, features):
            """Return the speaking score."""
            return self.FC(features.squeeze(1))[:, 1]

    class Bundle(nn.Module):
        """The speaker model and its score layer, saved together."""
        def __init__(self):
            """Hold the speaker model and its score layer."""
            super().__init__()
            self.model = ASDModel()
            self.lossAV = LossAV()

    return Bundle()


def available() -> bool:
    """Return whether the speaker-model weights are installed."""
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
        unexpected = [name for name in unexpected if not name.startswith("lossV.")]
        # A missing or extra weight means this checkpoint is not the published model.
        if missing or unexpected:
            raise RuntimeError(f"Light-ASD weights do not match the model: missing {missing}, extra {unexpected}")
        net.eval()
        _model = net
    return _model


def mfcc(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """13 MFCC coefficients, 100 frames a second, matching the Light-ASD demo.

    The demo reads 16-bit PCM. Float audio in -1..1 is scaled to that range.
    """
    from python_speech_features import mfcc as _mfcc

    pcm = np.asarray(audio)
    # Float audio in -1..1 is scaled to the 16-bit range the demo reads.
    if np.issubdtype(pcm.dtype, np.floating):
        pcm = np.clip(pcm, -1.0, 1.0) * 32768.0
    return _mfcc(pcm, sample_rate, numcep=13, winlen=0.025, winstep=0.010)


def face_crops(frames: list[np.ndarray], boxes: np.ndarray) -> np.ndarray:
    """112x112 grey crops for one face track. boxes: (n, 4) x0, y0, x1, y1."""
    import cv2
    from scipy import signal

    frame_count = len(boxes)
    half_size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    # A median over 13 frames needs at least that many boxes.
    if frame_count >= 13:
        half_size = signal.medfilt(half_size, kernel_size=13)
        center_x = signal.medfilt(center_x, kernel_size=13)
        center_y = signal.medfilt(center_y, kernel_size=13)
    crops = np.zeros((frame_count, 112, 112), dtype=np.uint8)
    crop_scale = CROP_SCALE
    # Crop each frame around the smoothed face box, then keep the centre 112 pixels.
    for frame_index, rgb in enumerate(frames):
        half = float(half_size[frame_index])
        # A box smaller than one pixel cannot be cropped.
        if half < 1:
            continue
        pad_pixels = int(half * (1 + 2 * crop_scale))
        padded = cv2.copyMakeBorder(rgb, pad_pixels, pad_pixels, pad_pixels, pad_pixels, cv2.BORDER_CONSTANT, value=(110, 110, 110))
        padded_center_y = center_y[frame_index] + pad_pixels
        padded_center_x = center_x[frame_index] + pad_pixels
        top = int(padded_center_y - half)
        bottom = int(padded_center_y + half * (1 + 2 * crop_scale))
        left = int(padded_center_x - half * (1 + crop_scale))
        right = int(padded_center_x + half * (1 + crop_scale))
        patch = padded[max(0, top):max(top + 1, bottom), max(0, left):max(left + 1, right)]
        # An empty patch leaves that frame as zeros.
        if patch.size == 0:
            continue
        grey = cv2.cvtColor(cv2.resize(patch, (224, 224)), cv2.COLOR_RGB2GRAY)
        crops[frame_index] = grey[56:168, 56:168]
    return crops


def _filled_boxes(track, n_frames: int) -> tuple[np.ndarray, int, int] | None:
    # One seen frame cannot be interpolated across a gap.
    """Fill the face boxes across the frames the track covers."""
    if len(track.frames) < 2:
        return None
    first, last = track.frames[0], track.frames[-1]
    seen_frames = np.array(track.frames)
    seen_boxes = np.array(track.boxes, dtype=float)
    span = np.arange(first, last + 1)
    boxes = np.stack([np.interp(span, seen_frames, seen_boxes[:, edge]) for edge in range(4)], axis=1)
    return boxes, first, last


def score_track(track, frames: list[np.ndarray], audio: np.ndarray, n_frames: int,
                fps: float = 25.0) -> np.ndarray:
    """Per-frame speaking logit for one face track. NaN where the face was absent."""
    import torch

    scores_by_frame = np.full(n_frames, np.nan)
    filled = _filled_boxes(track, n_frames)
    # A track with fewer than two seen frames, or with almost no sound, cannot be scored.
    if filled is None or audio is None or len(audio) < 1600:
        return scores_by_frame
    boxes, first, last = filled
    crops = face_crops(frames[first:last + 1], boxes)
    coefficients = mfcc(audio)
    # Align the track's audio to its video frames, as the demo does.
    audio_start = int(round(first / fps * 100))
    length = min((coefficients.shape[0] - audio_start) // 4, crops.shape[0])
    # Fewer than four video frames is shorter than the model's shortest window.
    if length < 4:
        return scores_by_frame
    audio_features = coefficients[audio_start:audio_start + length * 4]
    video_features = crops[:length]
    net = load()
    votes = []
    # The duration list repeats some lengths. The network is deterministic, so a
    # repeated length gives the same scores. Score each length once and reuse it.
    scored: dict[int, list[float]] = {}
    with torch.inference_mode():
        # Score each window length, reusing a length already scored.
        for duration in DURATIONS:
            # Reuse the scores already computed for this window length.
            if duration in scored:
                scores = scored[duration]
            else:
                scores = []
                steps = int(np.ceil(length / duration))
                # Each window of this length is scored on its own, in time order.
                for step in range(steps):
                    audio_window = audio_features[step * duration * 100:(step + 1) * duration * 100]
                    video_window = video_features[step * duration * 25:(step + 1) * duration * 25]
                    # A window with almost no audio or no video frame is skipped.
                    if len(audio_window) < 4 or len(video_window) < 1:
                        continue
                    # The audio encoder pools time by 4, so the window must be a multiple of 4 MFCC frames.
                    audio_window = audio_window[: len(audio_window) - len(audio_window) % 4]
                    video_window = video_window[: max(1, len(audio_window) // 4)]
                    # Trimming can leave a window too short to score.
                    if len(audio_window) < 4 or len(video_window) < 1:
                        continue
                    audio_tensor = torch.from_numpy(np.ascontiguousarray(audio_window)).float().unsqueeze(0)
                    video_tensor = torch.from_numpy(np.ascontiguousarray(video_window)).float().unsqueeze(0)
                    audio_embedding = net.model.forward_audio_frontend(audio_tensor)
                    video_embedding = net.model.forward_visual_frontend(video_tensor)
                    # Front ends can differ by a frame when a window is short. Trim to the shorter one.
                    shared_steps = min(audio_embedding.shape[1], video_embedding.shape[1])
                    logit = net.lossAV(net.model.forward_audio_visual_backend(
                        audio_embedding[:, :shared_steps], video_embedding[:, :shared_steps]
                    ))
                    scores.extend(logit.cpu().numpy().tolist())
                scored[duration] = scores
            # A duration vote counts only when it covers every frame of the track.
            if len(scores) >= length:
                votes.append(scores[:length])
    # No duration produced a full set of scores.
    if not votes:
        return scores_by_frame
    mean_scores = np.mean(np.array(votes), axis=0)
    seen = set(track.frames)
    # Write a score only on frames where the face was seen.
    for offset, value in enumerate(mean_scores):
        frame = first + offset
        if frame in seen and frame < n_frames:
            scores_by_frame[frame] = float(value)
    return scores_by_frame


def score_tracks(tracks, frames: list[np.ndarray], audio: np.ndarray, n_frames: int,
                 fps: float = 25.0) -> dict[int, np.ndarray]:
    # A track seen for one second or less is too short for the speaker model.
    """Score each track that is long enough, and return the scores by track id."""
    return {
        track.id: score_track(track, frames, audio, n_frames, fps)
        for track in tracks
        if len(track.frames) > fps
    }
