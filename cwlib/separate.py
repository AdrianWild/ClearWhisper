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

_networks = None


def available() -> bool:
    """Return whether the VisualVoice code and weights are installed."""
    needed = ["lipreading_best.pth", "facial_best.pth", "unet_best.pth"]
    return REPO.exists() and all((WEIGHTS / name).exists() for name in needed)


def _shim():
    """The 2021 code imports torch._six and h5py. Current torch has neither name, and h5py is unused here."""
    # The 2021 code imports torch._six, which current torch no longer provides.
    if "torch._six" not in sys.modules:
        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        six.string_classes = (str,)
        six.int_classes = (int,)
        sys.modules["torch._six"] = six
    sys.modules.setdefault("h5py", types.ModuleType("h5py"))


def load():
    """Load the three separation networks once, and reuse them."""
    global _networks
    # The three networks are loaded once and reused.
    if _networks is None:
        import torch

        # Separation cannot start without the code and the three weight files.
        if not available():
            raise FileNotFoundError("VisualVoice code or weights are missing; run tools/setup_models.py")
        _shim()
        sys.path.insert(0, str(REPO))
        original_load = torch.load

        def load_cpu(*args, **kwargs):
            """Load a checkpoint onto the CPU."""
            kwargs.setdefault("map_location", "cpu")
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = load_cpu
        try:
            from models.models import ModelBuilder

            builder = ModelBuilder()
            lip_network = builder.build_lipreadingnet(str(REPO / "configs/lrw_snv1x_tcn2x.json"),
                                                     str(WEIGHTS / "lipreading_best.pth"), extract_feats=True)
            face_network = builder.build_facial(pool_type="maxpool", fc_out=128, with_fc=True,
                                               weights=str(WEIGHTS / "facial_best.pth"))
            unet_network = builder.build_unet(ngf=64, input_nc=2, output_nc=2, audioVisual_feature_dim=1152,
                                             identity_feature_dim=128, weights=str(WEIGHTS / "unet_best.pth"))
        finally:
            torch.load = original_load
        # Put each loaded network into evaluation mode.
        for network in (lip_network, face_network, unet_network):
            network.eval()
        _networks = (lip_network, face_network, unet_network)
    return _networks


def _identity(frames, track):
    """Return the face crop used to identify the speaker."""
    from PIL import Image
    from torchvision import transforms

    middle = len(track.frames) // 2
    rgb = frames[track.frames[middle]]
    left, top, right, bottom = [int(edge) for edge in track.boxes[middle]]
    height, width = rgb.shape[:2]
    pad = int(0.3 * max(right - left, bottom - top))
    crop = rgb[max(0, top - pad):min(height, bottom + pad), max(0, left - pad):min(width, right + pad)]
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

    lip_network, face_network, unet_network = load()
    preprocess = get_preprocessing_pipelines()["test"]
    mix = np.asarray(audio, dtype=np.float32)
    sample_count = len(mix)
    window = int(AUDIO_LEN * SR)
    # Pad a recording shorter than one separation window.
    if sample_count < window:
        mix = np.pad(mix, (0, window - sample_count))
        sample_count = len(mix)
    separated = np.zeros(sample_count, dtype=np.float32)
    hits = np.zeros(sample_count, dtype=np.float32)
    starts = list(range(0, max(1, sample_count - window + 1), window))
    # The last window is aligned to the end of the recording when the step leaves a gap.
    if starts[-1] != sample_count - window:
        starts.append(sample_count - window)
    identity = _identity(frames, track)
    with torch.inference_mode():
        identity_features = face_network.forward(identity)
        # Separate each window, then average the places where windows overlap.
        for start in starts:
            segment = mix[start:start + window]
            level = max(1e-4, float(np.sqrt(np.mean(segment ** 2))))
            normalizer = 0.07 / level
            spectrum = generate_spectrogram_complex(segment * normalizer, 400, 160, 512)
            spectrum_tensor = torch.from_numpy(spectrum).float().unsqueeze(0)
            first_frame = int(round(start / SR * 25))
            mouth_window = mouth[first_frame:first_frame + N_FRAMES]
            # Pad a short mouth window so the lip network always sees 64 frames.
            if len(mouth_window) < N_FRAMES:
                pad = N_FRAMES - len(mouth_window)
                mouth_window = (
                    np.pad(mouth_window, ((0, pad), (0, 0), (0, 0)), mode="edge")
                    if len(mouth_window)
                    else np.zeros((N_FRAMES, 96, 96), np.uint8)
                )
            mouth_window = preprocess(mouth_window)
            mouth_tensor = torch.from_numpy(np.asarray(mouth_window)).float().unsqueeze(0).unsqueeze(0)
            lip_features = lip_network.forward(mouth_tensor, N_FRAMES)
            visual = torch.cat((identity_features.repeat(1, 1, 1, lip_features.shape[-1]), lip_features), dim=1)
            mask = unet_network.forward(spectrum_tensor, visual, "Tanh").clamp(-5, 5).cpu().numpy()
            spectrum_values = spectrum_tensor.cpu().numpy()
            real = spectrum_values[0, 0, :-1] * mask[0, 0] - spectrum_values[0, 1, :-1] * mask[0, 1]
            imaginary = spectrum_values[0, 1, :-1] * mask[0, 0] + spectrum_values[0, 0, :-1] * mask[0, 1]
            real = np.concatenate((real, spectrum_values[0, 0, -1:]), axis=0)
            imaginary = np.concatenate((imaginary, spectrum_values[0, 1, -1:]), axis=0)
            wave = utils.istft_reconstruction_from_complex(real, imaginary, hop_length=160, length=window)
            separated[start:start + window] += (wave / normalizer).astype(np.float32)
            hits[start:start + window] += 1
    # A sample that no window covered is left at zero rather than divided by zero.
    hits[hits == 0] = 1
    averaged = np.clip(separated / hits, -1, 1)
    return averaged[:len(audio)]


def separate_main_face(path, audio: np.ndarray, tracked=None) -> np.ndarray:
    """Keep the main face's voice. Pass `tracked` as (tracks, frame count, frames) to reuse a face pass."""
    from .face import main_track, mouth_crops, track_faces

    tracks, frame_count, frames = tracked if tracked is not None else track_faces(path)
    track = main_track(tracks, frame_count)
    # With no main face, the original recording is kept.
    if track is None:
        return audio
    return separate_face(audio, frames, track, mouth_crops(frames, track))
