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
        if self.failed or self._file is None:
            return False
        frame = np.ascontiguousarray(rgb)
        if frame.ndim != 3 or frame.shape[2] != 3:
            self.abort()
            return False
        if self._shape is None:
            self._shape = tuple(frame.shape)
        elif tuple(frame.shape) != self._shape:
            self.abort()
            return False
        if self._bytes + frame.nbytes > self.limit:
            self.abort()
            return False
        self._file.write(frame.tobytes())
        # A later step may read this frame before the copy is finished.
        self._file.flush()
        self._bytes += frame.nbytes
        self._count += 1
        return True

    def finish(self) -> bool:
        """Close the copy and mark it ready for reading."""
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
        if self._file is not None:
            self._file.close()
            self._file = None
        for path in (self.raw_path, self.meta_path):
            if path.exists():
                path.unlink()

    def _meta(self) -> dict | None:
        """Shape of the frames written so far, or None when nothing can be read."""
        if self.failed or self._count == 0 or self._shape is None:
            if self.ready and self.meta_path.exists():
                return json.loads(self.meta_path.read_text())
            return None
        if self._file is not None:
            self._file.flush()
        if self.ready and self.meta_path.exists():
            return json.loads(self.meta_path.read_text())
        return {
            "frames": self._count,
            "height": int(self._shape[0]),
            "width": int(self._shape[1]),
            "fps": 25.0,
        }

    def _mapped(self):
        meta = self._meta()
        if meta is None:
            raise ValueError("no frames are stored yet")
        frames = np.memmap(
            self.raw_path, dtype=np.uint8, mode="r",
            shape=(meta["frames"], meta["height"], meta["width"], 3),
        )
        return frames, meta

    def __iter__(self):
        """Yield (time, rgb) pairs written so far. Each rgb array is a copy, safe to keep."""
        if self._meta() is None:
            return
        frames, meta = self._mapped()
        fps = float(meta["fps"])
        for index in range(int(meta["frames"])):
            yield index / fps, np.array(frames[index], copy=True)

    def frame(self, index: int) -> np.ndarray | None:
        """One stored frame, or None when the index is outside the frames written so far."""
        meta = self._meta()
        if meta is None or index < 0 or index >= int(meta["frames"]):
            return None
        frames, _ = self._mapped()
        return np.array(frames[index], copy=True)

    def __len__(self) -> int:
        meta = self._meta()
        return 0 if meta is None else int(meta["frames"])
