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
YUNET = ROOT / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
# Below this face width the local lip-reading check produced unrelated words.
READ_FACE_PX = 32
# MediaPipe shrinks the whole frame to 128 px. A face narrower than this is
# searched again inside a crop, where it fills more of the detector input.
CROP_SEARCH_PX = 50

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

    with av.open(str(path)) as container:
        output_index, previous = 0, None
        for frame in container.decode(container.streams.video[0]):
            time_s, image = float(frame.time), frame.to_ndarray(format="rgb24")
            # Emit every 1/fps slot up to this decoded frame, using the nearer of this frame and the previous one.
            while output_index / fps <= time_s:
                nearer = image if previous is None or abs(time_s - output_index / fps) <= abs(previous[0] - output_index / fps) else previous[1]
                yield output_index / fps, nearer
                output_index += 1
            previous = (time_s, image)
        if previous is not None and output_index / fps <= previous[0] + 0.5 / fps:
            yield output_index / fps, previous[1]


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)
    points4: list[np.ndarray] = field(default_factory=list)   # (4, 2) pixel coords
    mouth_open: list[float] = field(default_factory=list)     # lip gap / face height
    boxes: list[tuple] = field(default_factory=list)          # x0, y0, x1, y1
    mesh: list[np.ndarray] = field(default_factory=list)      # (478, 2) int16, pixels * MESH_SCALE (optional)

    def center(self):
        """Centre and width of the latest box: (x, y, width)."""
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
        """Detections on one frame: (4 alignment points, mouth opening, box, 478 landmarks)."""
        height, width = rgb.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, int(round(t * 1000)))
        detections = []
        for landmarks in result.face_landmarks:
            points = np.array([[landmark.x * width, landmark.y * height] for landmark in landmarks])
            alignment = np.stack([points[EYE_IMG_LEFT].mean(0), points[EYE_IMG_RIGHT].mean(0),
                                  points[NOSE].mean(0), points[MOUTH].mean(0)])
            face_height = np.linalg.norm(points[FOREHEAD] - points[CHIN]) + 1e-6
            mouth_opening = np.linalg.norm(points[LIP_UPPER_INNER] - points[LIP_LOWER_INNER]) / face_height
            box = (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())
            detections.append((alignment, mouth_opening, box, points))
        return detections

    def close(self):
        with quiet_native_stderr():
            self.landmarker.close()


def _points_from_landmarks(landmarks, width: int, height: int):
    """Turn one MediaPipe face into the alignment points, mouth opening, box, and mesh."""
    points = np.array([[landmark.x * width, landmark.y * height] for landmark in landmarks])
    alignment = np.stack([points[EYE_IMG_LEFT].mean(0), points[EYE_IMG_RIGHT].mean(0),
                          points[NOSE].mean(0), points[MOUTH].mean(0)])
    face_height = np.linalg.norm(points[FOREHEAD] - points[CHIN]) + 1e-6
    mouth_opening = np.linalg.norm(points[LIP_UPPER_INNER] - points[LIP_LOWER_INNER]) / face_height
    box = (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())
    return alignment, mouth_opening, box, points


class CropFaceFinder:
    """Find a small face with YuNet, then read its landmarks inside a crop.

    MediaPipe shrinks the whole picture before it looks for a face. A face that
    is a small part of a wide shot is often missed. Cropping around the face
    makes it a larger share of the picture the landmarker sees.
    """

    def __init__(self):
        self.detector = None
        self.landmarker = None
        self.mp = None
        if not YUNET.exists():
            return
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.cv2 = cv2
        self.mp = mp
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 20)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4)
        with quiet_native_stderr():
            self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def faces(self, rgb: np.ndarray):
        """Detections in whole-picture pixels. Empty when the small-face model is missing."""
        if self.detector is None or self.landmarker is None:
            return []
        height, width = rgb.shape[:2]
        self.detector.setInputSize((width, height))
        bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
        _, found = self.detector.detect(bgr)
        if found is None:
            return []
        detections = []
        for row in found:
            x, y, w, h = [float(v) for v in row[:4]]
            # Keep the head and shoulders. A tight crop loses the face the landmarker expects.
            margin_x, margin_y = 0.8 * w, 0.7 * h
            x0 = max(0, int(x - margin_x))
            y0 = max(0, int(y - margin_y))
            x1 = min(width, int(x + w + margin_x))
            y1 = min(height, int(y + h + margin_y + 0.4 * h))
            if x1 - x0 < 48 or y1 - y0 < 48:
                continue
            crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)
            result = self.landmarker.detect(image)
            if not result.face_landmarks:
                continue
            alignment, mouth_opening, box, points = _points_from_landmarks(
                result.face_landmarks[0], crop.shape[1], crop.shape[0])
            shift = np.array([x0, y0], dtype=float)
            detections.append((
                alignment + shift,
                mouth_opening,
                (box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0),
                points + shift,
            ))
        return detections

    def close(self):
        if self.landmarker is not None:
            with quiet_native_stderr():
                self.landmarker.close()
            self.landmarker = None


def _face_width(detection) -> float:
    box = detection[2]
    return float(box[2] - box[0])


def _overlaps(detection, others) -> bool:
    """True when this face centre already sits inside another detection."""
    box = detection[2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for other in others:
        ob = other[2]
        if ob[0] <= cx <= ob[2] and ob[1] <= cy <= ob[3]:
            return True
    return False


def detect_faces(tracker: FaceTracker, rgb: np.ndarray, time_s: float, crops: CropFaceFinder | None = None):
    """Full-frame landmarks, plus a crop search when the faces found are missing or small."""
    detections = tracker.faces(rgb, time_s)
    wide_enough = detections and max(_face_width(item) for item in detections) >= CROP_SEARCH_PX
    if crops is None or wide_enough:
        return detections
    for detection in crops.faces(rgb):
        if not _overlaps(detection, detections):
            detections.append(detection)
    return detections


def assign_detections(tracks: list[Track], detections, frame_index: int, fps: float = FPS, keep_mesh: bool = False):
    """Link one frame's detections (from FaceTracker.faces) to tracks, starting new
    tracks as needed. Returns the tracks that were updated, in detection order.
    keep_mesh stores the 478 landmarks for drawing in the review window."""
    used = set()
    updated = []
    for points4, mouth_gap, box, mesh in detections:
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        width = box[2] - box[0]
        best, best_distance = None, None
        for track in tracks:
            if track.id in used or frame_index - track.frames[-1] > fps:  # lost for > 1 s: don't reattach
                continue
            track_x, track_y, track_width = track.center()
            distance = np.hypot(center_x - track_x, center_y - track_y)
            close_enough = distance < 0.6 * max(width, track_width)
            if close_enough and (best_distance is None or distance < best_distance):
                best, best_distance = track, distance
        if best is None:
            best = Track(id=len(tracks))
            tracks.append(best)
        used.add(best.id)
        best.frames.append(frame_index)
        best.points4.append(points4)
        best.mouth_open.append(float(mouth_gap))
        best.boxes.append(box)
        if keep_mesh:
            best.mesh.append(np.clip(np.round(mesh * MESH_SCALE), -32768, 32767).astype(np.int16))
        updated.append(best)
    return updated


def face_width(track: Track) -> float:
    """Median face width of one track, in pixels."""
    if not track.boxes:
        return 0.0
    return float(np.median([box[2] - box[0] for box in track.boxes]))


def seen_stretches(track: Track, min_frames: int = 10) -> list[tuple[int, int]]:
    """Index ranges into the track arrays for consecutive frames the face was seen.

    A missing frame ends the stretch. The gap is not filled in for lip reading.
    """
    stretches = []
    start = 0
    frames = track.frames
    for index in range(1, len(frames) + 1):
        if index == len(frames) or frames[index] != frames[index - 1] + 1:
            if index - start >= min_frames:
                stretches.append((start, index))
            start = index
    return stretches


def _track_place(track: Track):
    """Average centre and width of one track."""
    boxes = np.array(track.boxes)
    center_x = (boxes[:, 0] + boxes[:, 2]).mean() / 2
    center_y = (boxes[:, 1] + boxes[:, 3]).mean() / 2
    width = (boxes[:, 2] - boxes[:, 0]).mean()
    return center_x, center_y, width


def join_broken_tracks(tracks: list[Track], min_track: int = 8) -> list[Track]:
    """Join pieces of one person into one track.

    The tracker starts a new track when a face is lost for more than a second
    or jumps. Pieces that never share a frame, and sit in about the same place
    at about the same size, are treated as that same person. Tracks shorter
    than `min_track` frames stay as they are.
    """
    listed = sorted((track for track in tracks if len(track.frames) >= min_track),
                    key=lambda track: -len(track.frames))
    short = [track for track in tracks if len(track.frames) < min_track]
    groups: list[list[Track]] = []
    claimed: set[int] = set()
    for seed in listed:
        if seed.id in claimed:
            continue
        group = [seed]
        claimed.add(seed.id)
        used_frames = set(seed.frames)
        seed_x, seed_y, seed_width = _track_place(seed)
        for track in listed:
            if track.id in claimed:
                continue
            center_x, center_y, width = _track_place(track)
            # A small face can move more than its own width between the frames
            # where the landmarker finds it. 1.5 widths still keeps two people apart.
            same_place = np.hypot(center_x - seed_x, center_y - seed_y) < 1.5 * max(seed_width, width)
            similar_size = 0.5 < width / max(seed_width, 1e-6) < 2.0
            if used_frames.isdisjoint(track.frames) and same_place and similar_size:
                group.append(track)
                claimed.add(track.id)
                used_frames.update(track.frames)
        groups.append(group)

    joined = []
    for group in groups:
        keeper = max(group, key=lambda track: len(track.frames))
        if len(group) == 1:
            joined.append(keeper)
            continue
        one = Track(id=keeper.id)
        seen = set()
        order = sorted(
            (frame, piece_index, point_index)
            for piece_index, track in enumerate(group)
            for point_index, frame in enumerate(track.frames)
        )
        for frame, piece_index, point_index in order:
            if frame in seen:
                continue
            seen.add(frame)
            piece = group[piece_index]
            one.frames.append(frame)
            one.points4.append(piece.points4[point_index])
            one.mouth_open.append(piece.mouth_open[point_index])
            one.boxes.append(piece.boxes[point_index])
            if point_index < len(piece.mesh):
                one.mesh.append(piece.mesh[point_index])
        joined.append(one)
    return joined + short


def track_faces(path, max_faces: int = 4, fps: float = FPS):
    """Return (tracks, n_frames, frames) where frames is the list of 25 fps RGB frames."""
    tracker = FaceTracker(max_faces)
    crops = CropFaceFinder()
    tracks: list[Track] = []
    frames = []
    try:
        for i, (t, rgb) in enumerate(read_frames(path, fps)):
            frames.append(rgb)
            assign_detections(tracks, detect_faces(tracker, rgb, t, crops), i, fps)
    finally:
        tracker.close()
        crops.close()
    return join_broken_tracks(tracks), len(frames), frames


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
    """For frame i of pts (n, 4, 2): (warp, smoothed points).
    warp maps the frame onto the average face, or is None if no transform could be fitted."""
    import cv2

    frame_count = len(pts)
    # Average nearby frames, then shift that average back onto this frame's centre
    # so the mouth stays put while the jitter is smoothed.
    radius = min(smooth // 2, i, frame_count - 1 - i)
    smoothed = pts[i - radius:i + radius + 1].mean(0)
    smoothed += pts[i].mean(0) - smoothed.mean(0)
    warp = cv2.estimateAffinePartial2D(smoothed, stable_ref, method=cv2.LMEDS)[0]
    return warp, smoothed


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
    opening = np.full(n_frames, np.nan)
    opening[np.array(track.frames)] = track.mouth_open
    scores = np.full(n_frames, np.nan)
    for frame in range(n_frames):
        nearby = opening[max(0, frame - window // 2):frame + window // 2 + 1]
        nearby = nearby[~np.isnan(nearby)]
        if len(nearby) >= window // 3:
            scores[frame] = float(np.std(nearby))
    return scores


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
