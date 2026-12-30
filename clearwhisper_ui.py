#!/usr/bin/env python3
"""ClearWhisper review window: watch the video with the face mesh drawn on it, pick
(and correct) the lips to read, and see every recognised word with its percentage
lined up above the spectrogram.

    .venv/bin/python clearwhisper_ui.py [video] [--language en] [--port 8765] [--no-browser]

Opens in your browser. Everything stays on this machine: the page is served on
127.0.0.1 only, needs the one-time key in the address it prints, and loads nothing
from the Internet. Models come from the local cache (tools/setup_models.py);
--online lets missing ones download.
"""
from __future__ import annotations

import argparse
import atexit
import json
import mimetypes
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Started with some other Python (e.g. plain `python3`)? Switch to the project's own,
# which is the one that has the libraries installed.
def venv_python(root: Path = ROOT) -> Path:
    """The project's own Python, which is the interpreter that has the libraries."""
    if sys.platform == "win32":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


project_python = venv_python()
# A different interpreter is replaced by the project's own, when that one exists.
if project_python.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    os.execv(str(project_python), [str(project_python), str(Path(__file__).resolve()), *sys.argv[1:]])

if "--online" not in sys.argv:
    # Each offline flag is set only when the caller has not already set it.
    for offline_flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
        os.environ.setdefault(offline_flag, "1")

from cwlib.pipeline import Models  # noqa: E402
from cwlib.session import MEDIA_EXT, Busy, Session  # noqa: E402

PAGE = ROOT / "ui" / "index.html"


class App:
    """One review server: the loaded models, the open file, and the saved section lengths."""

    def __init__(self, model: str, language: str | None):
        """Load the models and remember the starting language and section lengths."""
        self.models = Models(whisper_size=model)
        self.language = language
        self.sections = {"length": 0, "sound": True, "faces": True, "lips": True, "translate": True}
        self.weights = {"whisper": model, "lips": "auto_avsr", "av": False, "av_model": "off"}
        self.token = secrets.token_urlsafe(16)
        self.session: Session | None = None
        self.lock = threading.Lock()
        self.temp_folder = Path(tempfile.mkdtemp(prefix="clearwhisper_ui_"))
        atexit.register(shutil.rmtree, self.temp_folder, ignore_errors=True)
        self.count = 0
        footage = Path.home() / "ClearWhisper-footage"
        self.start_dir = footage if footage.is_dir() else Path.home()

    def open(self, path: Path, language: str | None):
        """Open a file and start its assessment. A file already being assessed is refused."""
        path = path.expanduser().resolve()
        # A missing file is refused before a session is started.
        if not path.is_file():
            raise ValueError(f"{path} not found")
        with self.lock:
            # A file already being assessed is left running.
            if self.session and self.session.busy:
                raise Busy(self.session.stage)
            self.count += 1
            work = self.temp_folder / str(self.count)
            work.mkdir()
            self.start_dir = path.parent
            self.session = Session(path, self.models, language or None, work, sections=self.sections)
            self.session.analyze()

    def set_sections(self, body: dict):
        """Save the assessment length and which steps run.

        `rerun` assesses the open file again. If that file is still being
        assessed and the saved choice changed, the current assessment stops
        and starts again with the new length.
        """
        from cwlib.sections import clean_sections
        from cwlib.weights import clean_weights

        sections = clean_sections(body)
        weight_keys = ("whisper", "av", "av_model", "lip_reader")
        weights = clean_weights(body, current=self.weights["whisper"]) if any(key in body for key in weight_keys) else dict(self.weights)
        with self.lock:
            session = self.session
            changed = session is not None and (session.sections != sections or self.weights != weights)
            self.sections = sections
            self.weights = weights
            self.models.set_whisper_size(weights["whisper"])
            self.models.set_lip_model(weights["lips"])
            self.models.set_av_model(weights["av_model"])
        restart = bool(body.get("rerun")) or (session is not None and session.busy and changed)
        # The saved choice is kept. The open file is assessed again only when asked, or when a running assessment changed.
        if not restart:
            return
        if session is None:
            raise ValueError("no file is open")
        # A running assessment is stopped and waited out before the file is opened again.
        if session.busy:
            session.request_stop()
            # Wait until the running assessment has stopped.
            while session.busy:
                time.sleep(0.05)
        self.open(session.path, session.language)

    def listing(self, folder: str | None) -> dict:
        """Folders and media files in one directory, for the Open file dialog."""
        base = Path(folder).expanduser() if folder else self.start_dir
        # A path that is not a folder falls back to the home folder.
        if not base.is_dir():
            base = Path.home()
        base = base.resolve()
        folders, files = [], []
        try:
            # Each entry is listed unless its name starts with a dot.
            for entry in sorted(base.iterdir(), key=lambda path: path.name.lower()):
                if entry.name.startswith("."):
                    continue
                try:
                    # A folder is listed by name. A media file is listed with its size.
                    if entry.is_dir():
                        folders.append(entry.name)
                    elif entry.suffix.lower() in MEDIA_EXT:
                        files.append({"name": entry.name, "size": entry.stat().st_size})
                except OSError:
                    continue
        except PermissionError:
            return {"dir": str(base), "parent": str(base.parent), "dirs": [], "files": [],
                    "error": "this program does not have permission to read that folder"}
        return {"dir": str(base), "parent": str(base.parent) if base.parent != base else None,
                "dirs": folders, "files": files}


class Server(ThreadingHTTPServer):
    """The review server. Each request runs on its own thread."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Browsers routinely drop connections mid-request (seeking in the video, a new
        # file replacing the old one, closing the tab). That is not an error worth printing.
        """Ignore a dropped browser connection, and report any other server error."""
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(app: App):
    """HTTP routes. GET serves the page, media, and poll results. POST changes the open file.

    /api/state          busy flag, stage, progress, and revision counters
    /api/words          sound, lip, and combined words
    /api/faces          listed faces
    /api/selection      picked faces and mouth points
    /api/mesh           binary face mesh for one track
    /api/open           open a file
    /api/sections       save section lengths, optionally assess again
    /api/select         choose faces
    /api/lips           read the picked lips
    /api/reference      cancel a song or a noise reference
    /api/find           watch for words in the Combined transcript and tag the matches
    """
    class Handler(BaseHTTPRequestHandler):
        """One review-window request."""
        protocol_version = "HTTP/1.1"

        def log_message(self, *_arguments):  # quiet
            """Drop the default request log. The review window prints its own lines."""
            pass

        # ---- helpers
        def _send(self, code, body: bytes, content_type: str, extra: dict | None = None):
            """Send one response, with any extra headers the route needs."""
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            # Extra headers, such as the spectrogram size, are sent with the response.
            for header_name, header_value in (extra or {}).items():
                self.send_header(header_name, header_value)
            self.end_headers()
            # A HEAD request gets the headers and no body.
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, payload, code=200):
            """Send one JSON response."""
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _fail(self, code, message):
            """Send one JSON error."""
            self._json({"error": message}, code)

        def _allowed(self, query) -> bool:
            """True when the request is local and carries the one-time key."""
            host = (self.headers.get("Host") or "").split(":")[0]
            # Only this machine may open the review window.
            if host not in ("127.0.0.1", "localhost"):
                return False
            given = self.headers.get("X-CW-Key") or (query.get("k") or [""])[0]
            return secrets.compare_digest(given, app.token)

        def _session(self) -> Session:
            """The open file, or an error when none is open."""
            if app.session is None:
                raise ValueError("no file is open")
            return app.session

        def _media(self, path: Path):
            """Send the playable file, honouring a byte range when the browser asks for one."""
            size = path.stat().st_size
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            byte_range = self.headers.get("Range")
            code = 200
            # A Range header asks for part of the file, which the player uses when seeking.
            if byte_range and byte_range.startswith("bytes="):
                range_start, _, range_end = byte_range[6:].split(",")[0].partition("-")
                try:
                    # A range with no start is the last bytes of the file.
                    if range_start == "":
                        start = max(0, size - int(range_end))
                    else:
                        start = int(range_start)
                        end = min(size - 1, int(range_end)) if range_end else size - 1
                except ValueError:
                    start, end = 0, size - 1
                # A range outside the file is refused.
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as media_file:
                media_file.seek(start)
                remaining = end - start + 1
                # The file is sent in pieces so a large video is not held in memory.
                while remaining > 0:
                    chunk = media_file.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    remaining -= len(chunk)

        # ---- routes
        def do_HEAD(self):
            """Answer a HEAD request the same way as the matching GET."""
            self.do_GET()

        def do_GET(self):
            """Serve the page, the media, and the poll results."""
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            # A request without the key, or from another machine, is refused.
            if not self._allowed(query):
                return self._send(403, b"Open the address printed in the terminal (it includes the key).",
                                  "text/plain")
            try:
                if parsed.path == "/":
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8",
                                      {"Content-Security-Policy":
                                       "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                       "img-src 'self' blob: data:; media-src 'self'; connect-src 'self'"})
                if parsed.path == "/eclectic-logo.png":
                    return self._send(200, (ROOT / "ui" / "eclectic-logo.png").read_bytes(), "image/png")
                if parsed.path == "/api/state":
                    session = app.session
                    payload = {"open": session is not None, "default_language": app.language or "",
                               **(session.state() if session else {})}
                    payload["sections"] = dict(app.sections)
                    payload["weights"] = dict(app.weights)
                    return self._json(payload)
                if parsed.path == "/api/ls":
                    return self._json(app.listing((query.get("dir") or [None])[0]))
                session = self._session()
                if parsed.path == "/media":
                    if session.media_path is None:
                        return self._fail(404, "not ready")
                    return self._media(session.media_path)
                if parsed.path == "/api/spec":
                    if session.spec is None:
                        return self._fail(404, "no spectrogram")
                    return self._send(200, session.spec.tobytes(), "application/octet-stream",
                                      {"X-Bins": str(session.spec.shape[0]), "X-Cols": str(session.spec.shape[1]),
                                       "X-Dt": repr(session.spec_dt)})
                if parsed.path == "/api/words":
                    return self._json(session.words_payload())
                if parsed.path == "/api/faces":
                    return self._json(session.faces_payload())
                if parsed.path == "/api/selection":
                    return self._json(session.selection_payload())
                if parsed.path == "/api/mesh":
                    return self._send(200, session.mesh_bytes(int(query["track"][0])), "application/octet-stream")
                if parsed.path == "/api/thumb":
                    thumbnail = session.thumbs.get(int(query["track"][0]))
                    return self._send(200, thumbnail, "image/jpeg") if thumbnail else self._fail(404, "no thumbnail")
                if parsed.path == "/api/crop.png":
                    crop = session.crop_png(int(query["frame"][0]))
                    return self._send(200, crop, "image/png") if crop else self._fail(404, "no crop here")
                return self._fail(404, "not found")
            except (ValueError, KeyError) as error:
                return self._fail(400, str(error))
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            """Apply a change to the open file."""
            parsed = urlparse(self.path)
            # A request without the key is refused before the body is read.
            if not self._allowed({}):
                return self._send(403, b"forbidden", "text/plain")
            site = self.headers.get("Sec-Fetch-Site")
            # A write from another site is refused. A request with no such header is allowed.
            if site and site not in ("same-origin", "none"):
                return self._send(403, b"forbidden", "text/plain")
            try:
                body_length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(body_length) or b"{}") if body_length else {}
                if parsed.path == "/api/quit":
                    self._json({"ok": True})
                    self.wfile.flush()
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if parsed.path == "/api/open":
                    app.open(Path(body["path"]), body.get("language") or None)
                    return self._json({"ok": True})
                if parsed.path == "/api/sections":
                    app.set_sections(body)
                    return self._json({"ok": True, "sections": dict(app.sections), "weights": dict(app.weights)})
                session = self._session()
                if parsed.path == "/api/select":
                    session.select(body.get("ids") or [])
                elif parsed.path == "/api/keyframe":
                    session.set_keyframe(int(body["track"]), int(body["frame"]), body.get("pts"))
                elif parsed.path == "/api/clear_keyframes":
                    session.clear_keyframes(int(body["track"]))
                elif parsed.path == "/api/manual":
                    return self._json({"ok": True, "id": session.add_manual(int(body["frame"]), float(body["x"]),
                                                                            float(body["y"]))})
                elif parsed.path == "/api/focus":
                    session.focus(body["x0"], body["y0"], body["x1"], body["y1"])
                elif parsed.path == "/api/lips":
                    session.read_lips()
                elif parsed.path == "/api/reference":
                    kind = body.get("kind") or ""
                    session.apply_reference(Path(body["path"]).expanduser(), kind)
                elif parsed.path == "/api/reference/clear":
                    session.clear_reference()
                elif parsed.path == "/api/find":
                    return self._json(session.set_find(body.get("queries") or []))
                elif parsed.path == "/api/save":
                    try:
                        return self._json({"ok": True, "paths": session.save(bool(body.get("overwrite")))})
                    except FileExistsError as error:
                        return self._json({"error": "files exist", "exists": list(error.args)}, 409)
                else:
                    return self._fail(404, "not found")
                return self._json({"ok": True})
            except Busy as error:
                return self._fail(409, f"Still working ({error}). Try again when it finishes.")
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                return self._fail(400, str(error))

    return Handler


def main() -> int:
    """Start the review server and open the page."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--model", default="small", help="Whisper size (default small)")
    parser.add_argument("--language", default="en", help="e.g. en (default); 'auto' to detect")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--online", action="store_true", help="allow downloading missing models")
    parser.add_argument("--reference", type=Path, default=None,
                        help="song, playback capture, or same-time background or atmosphere noise to cancel")
    parser.add_argument("--reference-kind", choices=["music", "noise"], default="music")
    args = parser.parse_args()

    language = None if args.language in ("auto", "") else args.language
    app = App(args.model, language)
    server = None
    # The first free port in the next 20 is used.
    for port in range(args.port, args.port + 20):
        try:
            server = Server(("127.0.0.1", port), make_handler(app))
            break
        except OSError:
            continue
    # No free port means the window cannot start.
    if server is None:
        print(f"error: no free port in {args.port}-{args.port + 19}", file=sys.stderr)
        return 1
    server.daemon_threads = True
    # A reference with no recording has nothing to cancel against.
    if args.reference and not args.video:
        print("error: --reference needs a recording to open", file=sys.stderr)
        return 1
    if args.video:
        try:
            app.open(args.video, language)
            if args.reference:
                if app.session is None:
                    raise ValueError("no file is open")
                # The first analysis is already running. Wait, then cancel.
                while app.session.busy:
                    time.sleep(0.2)
                if app.session.error:
                    raise ValueError(app.session.error)
                app.session.apply_reference(args.reference, args.reference_kind)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/?k={app.token}"
    print(f"ClearWhisper review window: {url}\nPress Ctrl-C here to close it.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()          # returns when Exit is pressed in the window
        print("Closed from the window.", flush=True)
    except KeyboardInterrupt:
        pass
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
