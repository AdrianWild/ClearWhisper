"""Face tracking and mouth cropping (Phase 4).

- Reads video frames and resamples them to 25 fps (what lip-reading models expect).
- Finds faces with MediaPipe Face Landmarker (478 points per face, Apache-2.0
  model in models/mediapipe/face_landmarker.task).
- Links detections across frames into tracks (one per person).
- For each track, records 4 alignment points (image-left eye, image-right eye,
  nose, mouth centre: the same points Auto-AVSR uses) and a mouth-opening signal.
- Crops a 96x96 grey mouth patch per frame, following Auto-AVSR's preprocessing
  (mpc001/auto_avsr preparation/detectors/mediapipe/video_process.py, Apache-2.0):
  smooth the points over ~0.5 s, warp the face onto an average face, cut 96x96
  around the mouth.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 25.0
LANDMARKER = ROOT / "models" / "mediapipe" / "face_landmarker.task"
MEAN_FACE = ROOT / "models" / "auto_avsr" / "20words_mean_face.npy"

# FaceMesh indices
EYE_IMG_LEFT = [33, 133, 160, 159, 158, 144, 145, 153]
EYE_IMG_RIGHT = [362, 263, 385, 386, 387, 373, 374, 380]
NOSE = [1, 2, 98, 327]
MOUTH = [61, 291, 0, 17, 13, 14, 78, 308]
LIP_UPPER_INNER, LIP_LOWER_INNER = 13, 14
FOREHEAD, CHIN = 10, 152
MESH_SCALE = 4  # stored mesh coordinates are pixels * MESH_SCALE (int16)


def read_frames(path, fps: float = FPS):
    """Yield (time, rgb uint8 array) resampled to `fps`: for each output time, the
    nearest decoded frame."""
    import av

    with av.open(str(path)) as c:
        k, prev = 0, None
        for frame in c.decode(c.streams.video[0]):
            t, img = float(frame.time), frame.to_ndarray(format="rgb24")
            while k / fps <= t:
                yield k / fps, (img if prev is None or abs(t - k / fps) <= abs(prev[0] - k / fps) else prev[1])
                k += 1
            prev = (t, img)
        if prev is not None and k / fps <= prev[0] + 0.5 / fps:
            yield k / fps, prev[1]


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)
    points4: list[np.ndarray] = field(default_factory=list)   # (4, 2) pixel coords
    mouth_open: list[float] = field(default_factory=list)     # lip gap / face height
    boxes: list[tuple] = field(default_factory=list)          # x0, y0, x1, y1
    mesh: list[np.ndarray] = field(default_factory=list)      # (478, 2) int16, pixels * MESH_SCALE (optional)

    def center(self):
        x0, y0, x1, y1 = self.boxes[-1]
        return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0


@contextlib.contextmanager
def quiet_native_stderr():
    """MediaPipe's native code logs to stderr directly; silence it while it loads/unloads."""
    try:
        fd = os.dup(2)
    except OSError:
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(fd, 2)
        os.close(fd)
        os.close(devnull)


class FaceTracker:
    def __init__(self, max_faces: int = 4):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO, num_faces=max_faces,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4)
        with quiet_native_stderr():
            self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def faces(self, rgb: np.ndarray, t: float):
        h, w = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.landmarker.detect_for_video(img, int(round(t * 1000)))
        out = []
        for lms in res.face_landmarks:
            p = np.array([[l.x * w, l.y * h] for l in lms])
            pts4 = np.stack([p[EYE_IMG_LEFT].mean(0), p[EYE_IMG_RIGHT].mean(0), p[NOSE].mean(0), p[MOUTH].mean(0)])
            face_h = np.linalg.norm(p[FOREHEAD] - p[CHIN]) + 1e-6
            gap = np.linalg.norm(p[LIP_UPPER_INNER] - p[LIP_LOWER_INNER]) / face_h
            box = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
            out.append((pts4, gap, box, p))
        return out

    def close(self):
        with quiet_native_stderr():
            self.landmarker.close()


def assign_detections(tracks: list[Track], dets, i: int, fps: float = FPS, keep_mesh: bool = False):
    """Link one frame's detections (from FaceTracker.faces) to tracks, starting new
    tracks as needed. Returns the tracks that were updated, in detection order."""
    used = set()
    hit = []
    for pts4, gap, box, mesh in dets:
        cx, cy, bw = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0]
        best, best_d = None, None
        for tr in tracks:
            if tr.id in used or i - tr.frames[-1] > fps:  # lost for > 1 s: don't reattach
                continue
            tx, ty, tw = tr.center()
            d = np.hypot(cx - tx, cy - ty)
            if d < 0.6 * max(bw, tw) and (best_d is None or d < best_d):
                best, best_d = tr, d
        if best is None:
            best = Track(id=len(tracks))
            tracks.append(best)
        used.add(best.id)
        best.frames.append(i)
        best.points4.append(pts4)
        best.mouth_open.append(float(gap))
        best.boxes.append(box)
        if keep_mesh:
            best.mesh.append(np.clip(np.round(mesh * MESH_SCALE), -32768, 32767).astype(np.int16))
        hit.append(best)
    return hit


def track_faces(path, max_faces: int = 4, fps: float = FPS):
    """Return (tracks, n_frames, frames) where frames is the list of 25 fps RGB frames."""
    tracker = FaceTracker(max_faces)
    tracks: list[Track] = []
    frames = []
    for i, (t, rgb) in enumerate(read_frames(path, fps)):
        frames.append(rgb)
        assign_detections(tracks, tracker.faces(rgb, t), i, fps)
    tracker.close()
    return tracks, len(frames), frames


def main_track(tracks: list[Track], n_frames: int):
    """The track present in the most frames (single-speaker footage)."""
    return max(tracks, key=lambda t: len(t.frames)) if tracks else None


def _filled_points(track: Track, n_frames: int) -> np.ndarray | None:
    """Points for every frame: linear interpolation over gaps, edge frames held."""
    if not track.frames:
        return None
    idx = np.array(track.frames)
    pts = np.stack(track.points4)  # (k, 4, 2)
    out = np.empty((n_frames, 4, 2))
    for j in range(4):
        for d in range(2):
            out[:, j, d] = np.interp(np.arange(n_frames), idx, pts[:, j, d])
    return out


def stable_reference() -> np.ndarray:
    """The 4 alignment points (eyes, nose, mouth) on Auto-AVSR's average face (256x256)."""
    ref = np.load(MEAN_FACE)
    return np.vstack([ref[36:42].mean(0), ref[42:48].mean(0), ref[31:36].mean(0), ref[48:68].mean(0)])


def crop_transform(pts: np.ndarray, i: int, stable_ref: np.ndarray, smooth: int = 12):
    """For frame i of pts (n, 4, 2): (M, sm) where M warps the frame onto the average
    face and sm are the smoothed points; M is None if no transform could be fitted."""
    import cv2

    n = len(pts)
    m = min(smooth // 2, i, n - 1 - i)
    sm = pts[i - m:i + m + 1].mean(0)
    sm += pts[i].mean(0) - sm.mean(0)
    M = cv2.estimateAffinePartial2D(sm, stable_ref, method=cv2.LMEDS)[0]
    return M, sm


def _crop_origin(M: np.ndarray, sm: np.ndarray, size: int):
    half = size // 2
    cx, cy = sm[3] @ M[:, :2].T + M[:, 2]
    return int(round(np.clip(cx - half, 0, 256 - size))), int(round(np.clip(cy - half, 0, 256 - size)))


def crop_frame(rgb: np.ndarray, M: np.ndarray, sm: np.ndarray, size: int = 96) -> np.ndarray:
    """The size x size grey mouth patch of one frame."""
    import cv2

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warped = cv2.warpAffine(grey, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    x0, y0 = _crop_origin(M, sm, size)
    return warped[y0:y0 + size, x0:x0 + size]


def crop_quad(M: np.ndarray, sm: np.ndarray, size: int = 96) -> np.ndarray:
    """Corners (4, 2) of the mouth patch in frame pixels (top-left, top-right, bottom-right, bottom-left)."""
    x0, y0 = _crop_origin(M, sm, size)
    c = np.array([[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]], dtype=float)
    return (c - M[:, 2]) @ np.linalg.inv(M[:, :2]).T


def mouth_crops_from_points(frames, pts: np.ndarray, size: int = 96, smooth: int = 12) -> np.ndarray:
    """Grey (n, size, size) uint8 mouth patches. frames: iterable of n RGB frames;
    pts: (n, 4, 2) alignment points, one set per frame."""
    n = len(pts)
    stable_ref = stable_reference()
    out = np.zeros((n, size, size), dtype=np.uint8)
    for i, rgb in enumerate(frames):
        if i >= n:
            break
        M, sm = crop_transform(pts, i, stable_ref, smooth)
        if M is None:
            continue
        out[i] = crop_frame(rgb, M, sm, size)
    return out


def mouth_crops(frames: list[np.ndarray], track: Track, size: int = 96, smooth: int = 12) -> np.ndarray:
    """Grey (n_frames, 96, 96) uint8 mouth patches for one track, Auto-AVSR style."""
    return mouth_crops_from_points(frames, _filled_points(track, len(frames)), size, smooth)


def speaking_score(track: Track, n_frames: int, window: int = 25) -> np.ndarray:
    """Per-frame 'is this mouth moving like speech' score: local spread of the
    mouth-opening signal over ~1 s. NaN where the face wasn't seen."""
    s = np.full(n_frames, np.nan)
    s[np.array(track.frames)] = track.mouth_open
    out = np.full(n_frames, np.nan)
    for i in range(n_frames):
        w = s[max(0, i - window // 2):i + window // 2 + 1]
        w = w[~np.isnan(w)]
        if len(w) >= window // 3:
            out[i] = float(np.std(w))
    return out


def write_debug_video(path, frames, tracks: list[Track], crops: np.ndarray | None = None, fps: float = FPS):
    """Frames with each tracked face boxed (main track green), mouth crop inset top-left."""
    import av
    import cv2

    h, w = frames[0].shape[:2]
    by_frame: dict[int, list] = {}
    for tr in tracks:
        for f, box, p in zip(tr.frames, tr.boxes, tr.points4):
            by_frame.setdefault(f, []).append((tr.id, box, p))
    main = main_track(tracks, len(frames))
    with av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=int(fps))
        vs.width, vs.height, vs.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        for i, rgb in enumerate(frames):
            img = rgb.copy()
            for tid, box, p in by_frame.get(i, []):
                col = (0, 200, 0) if main and tid == main.id else (200, 120, 0)
                cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), col, 2)
                cv2.putText(img, f"face {tid}", (int(box[0]), max(12, int(box[1]) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
                for q in p:
                    cv2.circle(img, (int(q[0]), int(q[1])), 2, (255, 0, 0), -1)
            if crops is not None and i < len(crops):
                c = cv2.cvtColor(crops[i], cv2.COLOR_GRAY2RGB)
                s = min(96, h // 3)
                img[:s, :s] = cv2.resize(c, (s, s))
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:vs.height, :vs.width]), format="rgb24")
            for pkt in vs.encode(fr):
                out.mux(pkt)
        for pkt in vs.encode():
            out.mux(pkt)
