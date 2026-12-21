"""ClearWhisper library code. The command-line entry point is clearwhisper.py."""
import contextlib as _contextlib
import os as _os


@_contextlib.contextmanager
def _quiet_stderr():
    try:
        fd = _os.dup(2)
    except OSError:
        yield
        return
    devnull = _os.open(_os.devnull, _os.O_WRONLY)
    _os.dup2(devnull, 2)
    try:
        yield
    finally:
        _os.dup2(fd, 2)
        _os.close(fd)
        _os.close(devnull)


# PyAV and OpenCV each bundle their own copy of FFmpeg's device library. When the second
# one loads, macOS prints two alarming "Class AVFFrameReceiver is implemented in both ..."
# lines. Neither copy's device code is used here, so the warning is noise: load both now,
# once, with the message hidden.
with _quiet_stderr():
    for _name in ("av", "cv2"):
        try:
            __import__(_name)
        except ImportError:
            pass
