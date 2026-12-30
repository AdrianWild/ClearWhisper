"""Decoded 25 fps frames kept on disk so a later step can read them again.

The review window finds faces, crops mouths, and sometimes builds a playable
copy. Each of those steps used to decode the same file. This store writes the
resampled frames once. A later step reads that copy.

The raw frames are large. A 1080p minute is several gigabytes. When the copy
would pass the size limit, the store gives up and the caller decodes the file
again. The frames themselves stay the same either way.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Four gigabytes. Above this, decoding again is cheaper than filling the disk.
CACHE_LIMIT_BYTES = 4 * 1024 ** 3


class FrameStore:
    """One file's 25 fps RGB frames, written during the first decode."""

    def __init__(self, folder: Path, limit: int = CACHE_LIMIT_BYTES):
        """Prepare the disk copy of the frames, with a size limit."""
        self.folder = Path(folder)
        self.limit = int(limit)
        self.raw_path = self.folder / "frames.rgb"
        self.meta_path = self.folder / "frames.json"
        self.ready = False
        self.failed = False
        self._count = 0
        self._shape: tuple[int, ...] | None = None
        self._file = None
        self._bytes = 0
        self._view = None
        self._view_count = 0

    @property
    def count(self) -> int:
        """Frames written so far. A finished copy reports the same count."""
        if self.failed:
            return 0
        return self._count

    def begin(self) -> None:
        """Start a new copy. A previous partial copy is discarded."""
        self.abort()
        self.failed = False
        self.folder.mkdir(parents=True, exist_ok=True)
        self._file = self.raw_path.open("wb")
        self._count = 0
        self._bytes = 0
        self._shape = None

    def append(self, rgb: np.ndarray) -> bool:
        """Add one frame. Returns False when the copy cannot be kept."""
        # A copy that already failed, or was never started, takes no more frames.
        if self.failed or self._file is None:
            return False
        frame = np.ascontiguousarray(rgb)
        # A frame that is not height by width by 3 colour channels cannot be stored.
        if frame.ndim != 3 or frame.shape[2] != 3:
            self.abort()
            return False
        # The first frame sets the picture size. A later frame of another size ends the copy.
        if self._shape is None:
            self._shape = tuple(frame.shape)
        elif tuple(frame.shape) != self._shape:
            self.abort()
            return False
        # The copy stops when the next frame would pass the size limit.
        if self._bytes + frame.nbytes > self.limit:
            self.abort()
            return False
        self._file.write(frame.tobytes())
        # A reader maps the file again when it asks for a frame written after its last map.
        self._bytes += frame.nbytes
        self._count += 1
        return True

    def finish(self) -> bool:
        """Close the copy and mark it ready for reading."""
        # An empty, failed, or never-started copy cannot be marked ready.
        if self.failed or self._file is None or self._count == 0 or self._shape is None:
            self.abort()
            return False
        self._file.close()
        self._file = None
        meta = {
            "frames": self._count,
            "height": int(self._shape[0]),
            "width": int(self._shape[1]),
            "fps": 25.0,
        }
        self.meta_path.write_text(json.dumps(meta))
        self.ready = True
        return True

    def abort(self) -> None:
        """Drop an unfinished or oversized copy."""
        self.ready = False
        self.failed = True
        self._count = 0
        self._shape = None
        self._view = None
        self._view_count = 0
        if self._file is not None:
            self._file.close()
            self._file = None
        # Both the raw frames and the shape note are removed when they exist.
        for path in (self.raw_path, self.meta_path):
            if path.exists():
                path.unlink()

    def _meta(self) -> dict | None:
        """Shape of the frames written so far, or None when nothing can be read."""
        # A failed or empty copy can still be read when a finished copy left its shape note.
        if self.failed or self._count == 0 or self._shape is None:
            if self.ready and self.meta_path.exists():
                return json.loads(self.meta_path.read_text())
            return None
        # A reader maps the file, so bytes still in the write buffer are flushed first.
        if self._file is not None:
            self._file.flush()
        # A finished copy reads the shape note written at the end.
        if self.ready and self.meta_path.exists():
            return json.loads(self.meta_path.read_text())
        return {
            "frames": self._count,
            "height": int(self._shape[0]),
            "width": int(self._shape[1]),
            "fps": 25.0,
        }

    def _mapped(self):
        """The stored frames as a read-only memory map, with the shape note."""
        stored = self._meta()
        if stored is None:
            raise ValueError("no frames are stored yet")
        frames = np.memmap(
            self.raw_path, dtype=np.uint8, mode="r",
            shape=(stored["frames"], stored["height"], stored["width"], 3),
        )
        return frames, stored

    def view(self):
        """The frames written so far as one read-only array of shape (frames, height, width, 3).

        The array reads the file on demand, so holding it does not load the
        video into memory. A frame stays valid only while the copy exists.
        None when nothing can be read yet.
        """
        stored = self._meta()
        if stored is None:
            return None
        count = int(stored["frames"])
        # The map is opened again when more frames have been written since the last map.
        if self._view is None or self._view_count != count:
            self._view, _stored = self._mapped()
            self._view_count = count
        return self._view

    def __iter__(self):
        """Yield (time, rgb) pairs written so far. Each rgb array is a copy, safe to keep."""
        stored = self._meta()
        frames = self.view()
        if stored is None or frames is None:
            return
        fps = float(stored["fps"])
        # Each stored frame is handed out as its own copy.
        for frame_index in range(len(frames)):
            yield frame_index / fps, np.array(frames[frame_index], copy=True)

    def frame(self, frame_index: int) -> np.ndarray | None:
        """One stored frame, or None when the index is outside the frames written so far."""
        stored = self._meta()
        # An index before the first frame, or past the frames written so far, has no picture.
        if stored is None or frame_index < 0 or frame_index >= int(stored["frames"]):
            return None
        frames, _stored = self._mapped()
        return np.array(frames[frame_index], copy=True)

    def __len__(self) -> int:
        """Return how many frames the finished copy holds."""
        stored = self._meta()
        return 0 if stored is None else int(stored["frames"])
