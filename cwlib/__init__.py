"""ClearWhisper library code. The command-line entry point is clearwhisper.py."""
import contextlib as _contextlib
import os as _os


@_contextlib.contextmanager
def _quiet_stderr():
    """Hide standard error while the wrapped code runs."""
    try:
        saved_stderr = _os.dup(2)
    except OSError:
        yield
        return
    null_device = _os.open(_os.devnull, _os.O_WRONLY)
    _os.dup2(null_device, 2)
    try:
        yield
    finally:
        _os.dup2(saved_stderr, 2)
        _os.close(saved_stderr)
        _os.close(null_device)


# PyAV and OpenCV each bundle their own copy of FFmpeg's device library. When the second
# one loads, macOS prints two alarming "Class AVFFrameReceiver is implemented in both ..."
# lines. Neither copy's device code is used here, so the warning is noise: load both now,
# once, with the message hidden.
with _quiet_stderr():
    # Load each decoder once, with its startup message hidden.
    for module_name in ("av", "cv2"):
        try:
            __import__(module_name)
        except ImportError:
            # A missing decoder is reported later, when a file is opened.
            pass
