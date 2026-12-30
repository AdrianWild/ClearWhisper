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
        output_index, previous_frame = 0, None
        # Each decoded frame fills every output slot up to its own time.
        for decoded_frame in container.decode(container.streams.video[0]):
            time_s = float(decoded_frame.time)
            image = decoded_frame.to_ndarray(format="rgb24")
            # Emit every 1/fps slot up to this decoded frame, using the nearer of this frame and the previous one.
            while output_index / fps <= time_s:
                output_time = output_index / fps
                # The first decoded frame is the only choice. Later slots take whichever frame is closer in time.
                if previous_frame is None or abs(time_s - output_time) <= abs(previous_frame[0] - output_time):
                    nearer = image
                else:
                    nearer = previous_frame[1]
                yield output_time, nearer
                output_index += 1
            previous_frame = (time_s, image)
        # The last decoded frame still covers one more slot when that slot is within half a frame of it.
        if previous_frame is not None and output_index / fps <= previous_frame[0] + 0.5 / fps:
            yield output_index / fps, previous_frame[1]


@dataclass
class Track:
    """One person, as the frames, points, and boxes where that face was seen."""

    id: int
    frames: list[int] = field(default_factory=list)
    points4: list[np.ndarray] = field(default_factory=list)   # (4, 2) pixel coords
    mouth_open: list[float] = field(default_factory=list)     # lip gap / face height
    boxes: list[tuple] = field(default_factory=list)          # left, top, right, bottom
    mesh: list[np.ndarray] = field(default_factory=list)      # (478, 2) int16, pixels * MESH_SCALE (optional)

    def center(self):
        """Centre and width of the latest box: (x, y, width)."""
        left, top, right, bottom = self.boxes[-1]
        return (left + right) / 2, (top + bottom) / 2, right - left


@contextlib.contextmanager
def quiet_native_stderr():
    """MediaPipe's native code logs to stderr directly; silence it while it loads/unloads."""
    try:
        saved_stderr = os.dup(2)
    except OSError:
        # stderr cannot be copied, so the native log is left as it is.
        yield
        return
    null_device = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_device, 2)
    try:
        yield
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        os.close(null_device)


class FaceTracker:
    """MediaPipe face landmarker, run in video mode so each frame can use the last."""

    def __init__(self, max_faces: int = 4):
        """Load the face landmarker, which can follow up to max_faces faces."""
        import mediapipe as mediapipe_module
        from mediapipe.tasks.python import BaseOptions, vision

        self.mediapipe = mediapipe_module
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO, num_faces=max_faces,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4)
        with quiet_native_stderr():
            self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def faces(self, rgb: np.ndarray, time_s: float):
        """Detections on one frame: (4 alignment points, mouth opening, box, 478 landmarks)."""
        height, width = rgb.shape[:2]
        image = self.mediapipe.Image(
            image_format=self.mediapipe.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, int(round(time_s * 1000)))
        detections = []
        # Each face MediaPipe found on this frame becomes one detection.
        for landmarks in result.face_landmarks:
            detections.append(_points_from_landmarks(landmarks, width, height))
        return detections

    def close(self):
        """Close the face landmarker."""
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
        """Prepare the crop finder. It stays empty when the small-face model is missing."""
        self.detector = None
        self.landmarker = None
        self.mediapipe = None
        # Without the YuNet model this finder stays empty and detect_faces uses the full frame only.
        if not YUNET.exists():
            return
        import cv2
        import mediapipe as mediapipe_module
        from mediapipe.tasks.python import BaseOptions, vision

        self.opencv = cv2
        self.mediapipe = mediapipe_module
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 20)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4)
        with quiet_native_stderr():
            self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def faces(self, rgb: np.ndarray):
        """Detections in whole-picture pixels. Empty when the small-face model is missing."""
        # The small-face model was not loaded, so there is nothing to search with.
        if self.detector is None or self.landmarker is None:
            return []
        height, width = rgb.shape[:2]
        self.detector.setInputSize((width, height))
        bgr = self.opencv.cvtColor(rgb, self.opencv.COLOR_RGB2BGR)
        _detect_status, found = self.detector.detect(bgr)
        # YuNet returns no rows when it finds no face.
        if found is None:
            return []
        detections = []
        # Each YuNet box is searched again inside a crop around that face.
        for row in found:
            box_left, box_top, box_width, box_height = [float(value) for value in row[:4]]
            # Keep the head and shoulders. A tight crop loses the face the landmarker expects.
            margin_x, margin_y = 0.8 * box_width, 0.7 * box_height
            crop_left = max(0, int(box_left - margin_x))
            crop_top = max(0, int(box_top - margin_y))
            crop_right = min(width, int(box_left + box_width + margin_x))
            crop_bottom = min(height, int(box_top + box_height + margin_y + 0.4 * box_height))
            # A crop smaller than this holds too little of the face to read landmarks.
            if crop_right - crop_left < 48 or crop_bottom - crop_top < 48:
                continue
            crop = np.ascontiguousarray(rgb[crop_top:crop_bottom, crop_left:crop_right])
            image = self.mediapipe.Image(image_format=self.mediapipe.ImageFormat.SRGB, data=crop)
            result = self.landmarker.detect(image)
            # YuNet can find a face whose landmarks the landmarker then misses.
            if not result.face_landmarks:
                continue
            alignment, mouth_opening, box, points = _points_from_landmarks(
                result.face_landmarks[0], crop.shape[1], crop.shape[0])
            shift = np.array([crop_left, crop_top], dtype=float)
            detections.append((
                alignment + shift,
                mouth_opening,
                (box[0] + crop_left, box[1] + crop_top, box[2] + crop_left, box[3] + crop_top),
                points + shift,
            ))
        return detections

    def close(self):
        # A finder that never loaded has no landmarker to close.
        """Close the crop finder when it loaded a landmarker."""
        if self.landmarker is not None:
            with quiet_native_stderr():
                self.landmarker.close()
            self.landmarker = None


def _face_width(detection) -> float:
    """Width of one detection's box, in pixels."""
    box = detection[2]
    return float(box[2] - box[0])


def _overlaps(detection, others) -> bool:
    """True when this face centre already sits inside another detection."""
    box = detection[2]
    center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    # The face counts as already found when its centre lies inside another detection's box.
    for other in others:
        other_box = other[2]
        if other_box[0] <= center_x <= other_box[2] and other_box[1] <= center_y <= other_box[3]:
            return True
    return False


def detect_faces(tracker: FaceTracker, rgb: np.ndarray, time_s: float, crop_finder: CropFaceFinder | None = None):
    """Full-frame landmarks, plus a crop search when the faces found are missing or small."""
    detections = tracker.faces(rgb, time_s)
    wide_enough = detections and max(_face_width(detection) for detection in detections) >= CROP_SEARCH_PX
    # A wide face is already clear on the full frame, and a missing finder cannot search a crop.
    if crop_finder is None or wide_enough:
        return detections
    # A crop search can recover a small face the full frame missed.
    for detection in crop_finder.faces(rgb):
        # A face whose centre already sits in a full-frame box is the same person.
        if not _overlaps(detection, detections):
            detections.append(detection)
    return detections


def assign_detections(tracks: list[Track], detections, frame_index: int, fps: float = FPS, keep_mesh: bool = False):
    """Link one frame's detections (from FaceTracker.faces) to tracks, starting new
    tracks as needed. Returns the tracks that were updated, in detection order.
    keep_mesh stores the 478 landmarks for drawing in the review window."""
    used_track_ids = set()
    updated = []
    # Each detection on this frame joins the nearest track, or starts a new one.
    for points4, mouth_gap, box, mesh in detections:
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        width = box[2] - box[0]
        nearest_track, nearest_distance = None, None
        # Look for the closest track that is still free and was seen within the last second.
        for track in tracks:
            already_taken = track.id in used_track_ids
            lost_too_long = frame_index - track.frames[-1] > fps  # lost for > 1 s: don't reattach
            if already_taken or lost_too_long:
                continue
            track_x, track_y, track_width = track.center()
            distance = np.hypot(center_x - track_x, center_y - track_y)
            close_enough = distance < 0.6 * max(width, track_width)
            if close_enough and (nearest_distance is None or distance < nearest_distance):
                nearest_track, nearest_distance = track, distance
        # No track is close enough, so this face starts a new track.
        if nearest_track is None:
            nearest_track = Track(id=len(tracks))
            tracks.append(nearest_track)
        used_track_ids.add(nearest_track.id)
        nearest_track.frames.append(frame_index)
        nearest_track.points4.append(points4)
        nearest_track.mouth_open.append(float(mouth_gap))
        nearest_track.boxes.append(box)
        # The review window draws the full mesh, so it is kept only when asked for.
        if keep_mesh:
            scaled_mesh = np.clip(np.round(mesh * MESH_SCALE), -32768, 32767).astype(np.int16)
            nearest_track.mesh.append(scaled_mesh)
        updated.append(nearest_track)
    return updated


def face_width(track: Track) -> float:
    """Median face width of one track, in pixels."""
    # A track with no box has no width to measure.
    if not track.boxes:
        return 0.0
    return float(np.median([box[2] - box[0] for box in track.boxes]))


def seen_stretches(track: Track, min_frames: int = 10) -> list[tuple[int, int]]:
    """Index ranges into the track arrays for consecutive frames the face was seen.

    A missing frame ends the stretch. The gap is not filled in for lip reading.
    """
    stretches = []
    stretch_start = 0
    frames = track.frames
    # Walk the seen frames. A jump in the frame number, or the end, closes a stretch.
    for position in range(1, len(frames) + 1):
        at_end = position == len(frames)
        if at_end or frames[position] != frames[position - 1] + 1:
            # A stretch shorter than min_frames is too short to lip-read.
            if position - stretch_start >= min_frames:
                stretches.append((stretch_start, position))
            stretch_start = position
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
    short_tracks = [track for track in tracks if len(track.frames) < min_track]
    groups: list[list[Track]] = []
    claimed: set[int] = set()
    # The longest tracks seed the groups, so a short piece joins the person it matches.
    for seed in listed:
        # A track already joined to an earlier seed is not the start of a new person.
        if seed.id in claimed:
            continue
        group = [seed]
        claimed.add(seed.id)
        used_frames = set(seed.frames)
        seed_x, seed_y, seed_width = _track_place(seed)
        # Each later track joins this person when it sits in the same place and never shares a frame.
        for track in listed:
            # A track already claimed by this group or an earlier one is left alone.
            if track.id in claimed:
                continue
            center_x, center_y, width = _track_place(track)
            # A small face can move more than its own width between the frames
            # where the landmarker finds it. 1.5 widths still keeps two people apart.
            same_place = np.hypot(center_x - seed_x, center_y - seed_y) < 1.5 * max(seed_width, width)
            similar_size = 0.5 < width / max(seed_width, 1e-6) < 2.0
            never_shared_a_frame = used_frames.isdisjoint(track.frames)
            if never_shared_a_frame and same_place and similar_size:
                group.append(track)
                claimed.add(track.id)
                used_frames.update(track.frames)
        groups.append(group)

    joined = []
    # Each group becomes one track. A group of one is already that track.
    for group in groups:
        keeper = max(group, key=lambda track: len(track.frames))
        # One piece needs no merge. Its own id and frames stay as they are.
        if len(group) == 1:
            joined.append(keeper)
            continue
        merged = Track(id=keeper.id)
        seen_frames = set()
        order = sorted(
            (frame, piece_index, point_index)
            for piece_index, track in enumerate(group)
            for point_index, frame in enumerate(track.frames)
        )
        # Frames are copied in time order. The first piece to claim a frame keeps it.
        for frame, piece_index, point_index in order:
            # Two pieces can name the same frame. The earlier one in this order already stored it.
            if frame in seen_frames:
                continue
            seen_frames.add(frame)
            piece = group[piece_index]
            merged.frames.append(frame)
            merged.points4.append(piece.points4[point_index])
            merged.mouth_open.append(piece.mouth_open[point_index])
            merged.boxes.append(piece.boxes[point_index])
            # The mesh is kept only when that piece stored one for this frame.
            if point_index < len(piece.mesh):
                merged.mesh.append(piece.mesh[point_index])
        joined.append(merged)
    return joined + short_tracks


# Frame copies kept for this process. Each one is deleted when the process ends.
_FRAME_COPIES: list = []


def track_faces(path, max_faces: int = 4, fps: float = FPS):
    """Return (tracks, n_frames, frames) for the 25 fps frames.

    `frames` can be indexed and sliced like a list. When the copy fits on disk,
    the frames are read from that copy and are not all held in memory. A caller
    that keeps a frame must copy it, the same way a list frame can be overwritten
    by a later step only if the caller kept the same array.
    """
    import atexit
    import shutil
    import tempfile

    from .frames import FrameStore

    tracker = FaceTracker(max_faces)
    crop_finder = CropFaceFinder()
    tracks: list[Track] = []
    folder = Path(tempfile.mkdtemp(prefix="clearwhisper_frames_"))
    store = FrameStore(folder)
    store.begin()
    try:
        # Each decoded frame is tracked, then written to the copy.
        for frame_index, (time_s, rgb) in enumerate(read_frames(path, fps)):
            assign_detections(tracks, detect_faces(tracker, rgb, time_s, crop_finder), frame_index, fps)
            # A failed copy stops further writes. Tracking itself continues.
            if not store.failed:
                store.append(rgb)
    finally:
        tracker.close()
        crop_finder.close()
    # The copy holds every frame, so the caller can read them back from disk.
    if not store.failed and store.finish():
        frames = store.view()
        _FRAME_COPIES.append(store)
        atexit.register(shutil.rmtree, folder, True)
        return join_broken_tracks(tracks), len(frames), frames
    store.abort()
    shutil.rmtree(folder, ignore_errors=True)
    # The copy failed partway. Decode the file again so every frame is in the list.
    frames = [rgb for _time_s, rgb in read_frames(path, fps)]
    return join_broken_tracks(tracks), len(frames), frames


def main_track(tracks: list[Track], n_frames: int):
    """The track present in the most frames (single-speaker footage)."""
    # No track means no face was found.
    if not tracks:
        return None
    return max(tracks, key=lambda track: len(track.frames))


def _filled_points(track: Track, n_frames: int) -> np.ndarray | None:
    """Points for every frame: linear interpolation over gaps, edge frames held."""
    # A track that was never seen has no points to fill.
    if not track.frames:
        return None
    seen_frames = np.array(track.frames)
    seen_points = np.stack(track.points4)  # (seen frames, 4, 2)
    filled = np.empty((n_frames, 4, 2))
    all_frames = np.arange(n_frames)
    # Each of the 4 alignment points is filled separately, one coordinate at a time.
    for point_index in range(4):
        # Fill this point's horizontal and vertical coordinates.
        for axis in range(2):
            filled[:, point_index, axis] = np.interp(all_frames, seen_frames, seen_points[:, point_index, axis])
    return filled


def stable_reference() -> np.ndarray:
    """The 4 alignment points (eyes, nose, mouth) on Auto-AVSR's average face (256x256)."""
    average_points = np.load(MEAN_FACE)
    return np.vstack([
        average_points[36:42].mean(0),
        average_points[42:48].mean(0),
        average_points[31:36].mean(0),
        average_points[48:68].mean(0),
    ])


def crop_transform(points: np.ndarray, frame_index: int, average_face: np.ndarray, smooth: int = 12):
    """For one frame of points (n, 4, 2): (warp, smoothed points).
    warp maps the frame onto the average face, or is None if no transform could be fitted."""
    import cv2

    frame_count = len(points)
    # Average nearby frames, then shift that average back onto this frame's centre
    # so the mouth stays put while the jitter is smoothed.
    radius = min(smooth // 2, frame_index, frame_count - 1 - frame_index)
    smoothed = points[frame_index - radius:frame_index + radius + 1].mean(0)
    smoothed += points[frame_index].mean(0) - smoothed.mean(0)
    warp = cv2.estimateAffinePartial2D(smoothed, average_face, method=cv2.LMEDS)[0]
    return warp, smoothed


def _crop_origin(warp: np.ndarray, smoothed_points: np.ndarray, size: int):
    """Top-left corner of the mouth patch on the warped 256x256 face."""
    half = size // 2
    mouth_x, mouth_y = smoothed_points[3] @ warp[:, :2].T + warp[:, 2]
    left = int(round(np.clip(mouth_x - half, 0, 256 - size)))
    top = int(round(np.clip(mouth_y - half, 0, 256 - size)))
    return left, top


def crop_frame(rgb: np.ndarray, warp: np.ndarray, smoothed_points: np.ndarray, size: int = 96) -> np.ndarray:
    """The size x size grey mouth patch of one frame."""
    import cv2

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warped = cv2.warpAffine(grey, warp, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    left, top = _crop_origin(warp, smoothed_points, size)
    return warped[top:top + size, left:left + size]


def crop_quad(warp: np.ndarray, smoothed_points: np.ndarray, size: int = 96) -> np.ndarray:
    """Corners (4, 2) of the mouth patch in frame pixels (top-left, top-right, bottom-right, bottom-left)."""
    left, top = _crop_origin(warp, smoothed_points, size)
    corners = np.array([[left, top], [left + size, top], [left + size, top + size], [left, top + size]], dtype=float)
    return (corners - warp[:, 2]) @ np.linalg.inv(warp[:, :2]).T


def mouth_crops_from_points(frames, points: np.ndarray, size: int = 96, smooth: int = 12) -> np.ndarray:
    """Grey (n, size, size) uint8 mouth patches. frames: iterable of n RGB frames;
    points: (n, 4, 2) alignment points, one set per frame."""
    frame_count = len(points)
    average_face = stable_reference()
    crops = np.zeros((frame_count, size, size), dtype=np.uint8)
    # Each frame is warped onto the average face and its mouth patch is cut out.
    for frame_index, rgb in enumerate(frames):
        # More frames than points: the extra frames have no mouth to crop.
        if frame_index >= frame_count:
            break
        warp, smoothed_points = crop_transform(points, frame_index, average_face, smooth)
        # A frame whose warp could not be fitted keeps an empty patch.
        if warp is None:
            continue
        crops[frame_index] = crop_frame(rgb, warp, smoothed_points, size)
    return crops


def mouth_crops(frames: list[np.ndarray], track: Track, size: int = 96, smooth: int = 12) -> np.ndarray:
    """Grey (n_frames, 96, 96) uint8 mouth patches for one track, Auto-AVSR style."""
    return mouth_crops_from_points(frames, _filled_points(track, len(frames)), size, smooth)


def speaking_score(track: Track, n_frames: int, window: int = 25) -> np.ndarray:
    """Per-frame 'is this mouth moving like speech' score: local spread of the
    mouth-opening signal over ~1 s. NaN where the face wasn't seen."""
    opening = np.full(n_frames, np.nan)
    opening[np.array(track.frames)] = track.mouth_open
    scores = np.full(n_frames, np.nan)
    half_window = window // 2
    # Each frame is scored from the mouth openings within half a window on either side.
    for frame_index in range(n_frames):
        nearby = opening[max(0, frame_index - half_window):frame_index + half_window + 1]
        seen = nearby[~np.isnan(nearby)]
        # Too few seen frames in the window leave the score unknown.
        if len(seen) >= window // 3:
            scores[frame_index] = float(np.std(seen))
    return scores


def write_debug_video(path, frames, tracks: list[Track], crops: np.ndarray | None = None, fps: float = FPS):
    """Frames with each tracked face boxed (main track green), mouth crop inset top-left."""
    import av
    import cv2

    height, width = frames[0].shape[:2]
    faces_by_frame: dict[int, list] = {}
    # Each track's boxes and points are filed under the frame they were seen on.
    for track in tracks:
        # File this track's box and points under each frame it was seen on.
        for frame_index, box, points in zip(track.frames, track.boxes, track.points4):
            faces_by_frame.setdefault(frame_index, []).append((track.id, box, points))
    main_face = main_track(tracks, len(frames))
    with av.open(str(path), "w") as output:
        video_stream = output.add_stream("libx264", rate=int(fps))
        video_stream.width = width - width % 2
        video_stream.height = height - height % 2
        video_stream.pix_fmt = "yuv420p"
        # Each frame is drawn with its faces, then encoded.
        for frame_index, rgb in enumerate(frames):
            picture = rgb.copy()
            # Every face seen on this frame gets a box, a label, and its 4 alignment points.
            for track_id, box, points in faces_by_frame.get(frame_index, []):
                # The main face is green. Every other face is orange.
                if main_face and track_id == main_face.id:
                    colour = (0, 200, 0)
                else:
                    colour = (200, 120, 0)
                cv2.rectangle(picture, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), colour, 2)
                cv2.putText(picture, f"face {track_id}", (int(box[0]), max(12, int(box[1]) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
                # The 4 alignment points are drawn on the face.
                for point in points:
                    cv2.circle(picture, (int(point[0]), int(point[1])), 2, (255, 0, 0), -1)
            # The mouth patch, when given, is shown in the top-left corner.
            if crops is not None and frame_index < len(crops):
                patch = cv2.cvtColor(crops[frame_index], cv2.COLOR_GRAY2RGB)
                patch_side = min(96, height // 3)
                picture[:patch_side, :patch_side] = cv2.resize(patch, (patch_side, patch_side))
            encoded_frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(picture[:video_stream.height, :video_stream.width]), format="rgb24")
            # The encoder can emit more than one packet for a frame.
            for packet in video_stream.encode(encoded_frame):
                output.mux(packet)
        # Flush the frames the encoder still holds.
        for packet in video_stream.encode():
            output.mux(packet)
