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
from http import HTTPStatus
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


_VENV_PY = venv_python()
if _VENV_PY.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    os.execv(str(_VENV_PY), [str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]])

if "--online" not in sys.argv:
    for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
        os.environ.setdefault(_k, "1")

from cwlib.pipeline import Models  # noqa: E402
from cwlib.session import MEDIA_EXT, Busy, Session  # noqa: E402

PAGE = ROOT / "ui" / "index.html"


class App:
    """One review server: the loaded models, the open file, and the saved section lengths."""

    def __init__(self, model: str, language: str | None):
        self.models = Models(whisper_size=model)
        self.language = language
        self.sections = {"length": 0, "sound": True, "faces": True, "lips": True, "translate": True}
        self.weights = {"whisper": model, "lips": "auto_avsr", "av": False, "av_model": "off"}
        self.token = secrets.token_urlsafe(16)
        self.session: Session | None = None
        self.lock = threading.Lock()
        self.tmp = Path(tempfile.mkdtemp(prefix="clearwhisper_ui_"))
        atexit.register(shutil.rmtree, self.tmp, ignore_errors=True)
        self.count = 0
        footage = Path.home() / "ClearWhisper-footage"
        self.start_dir = footage if footage.is_dir() else Path.home()

    def open(self, path: Path, language: str | None):
        """Open a file and start its assessment. A file already being assessed is refused."""
        path = path.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"{path} not found")
        with self.lock:
            if self.session and self.session.busy:
                raise Busy(self.session.stage)
            self.count += 1
            work = self.tmp / str(self.count)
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
        if not restart:
            return
        if session is None:
            raise ValueError("no file is open")
        if session.busy:
            session.request_stop()
            while session.busy:
                time.sleep(0.05)
        self.open(session.path, session.language)

    def listing(self, d: str | None) -> dict:
        """Folders and media files in one directory, for the Open file dialog."""
        base = Path(d).expanduser() if d else self.start_dir
        if not base.is_dir():
            base = Path.home()
        base = base.resolve()
        dirs, files = [], []
        try:
            for e in sorted(base.iterdir(), key=lambda x: x.name.lower()):
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir():
                        dirs.append(e.name)
                    elif e.suffix.lower() in MEDIA_EXT:
                        files.append({"name": e.name, "size": e.stat().st_size})
                except OSError:
                    continue
        except PermissionError:
            return {"dir": str(base), "parent": str(base.parent), "dirs": [], "files": [],
                    "error": "this program does not have permission to read that folder"}
        return {"dir": str(base), "parent": str(base.parent) if base.parent != base else None,
                "dirs": dirs, "files": files}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Browsers routinely drop connections mid-request (seeking in the video, a new
        # file replacing the old one, closing the tab). That is not an error worth printing.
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
    """
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        # ---- helpers
        def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _fail(self, code, msg):
            self._json({"error": msg}, code)

        def _allowed(self, q) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            if host not in ("127.0.0.1", "localhost"):
                return False
            given = self.headers.get("X-CW-Key") or (q.get("k") or [""])[0]
            return secrets.compare_digest(given, app.token)

        def _session(self) -> Session:
            if app.session is None:
                raise ValueError("no file is open")
            return app.session

        def _media(self, path: Path):
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            code = 200
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].split(",")[0].partition("-")
                try:
                    if a == "":
                        start = max(0, size - int(b))
                    else:
                        start = int(a)
                        end = min(size - 1, int(b)) if b else size - 1
                except ValueError:
                    start, end = 0, size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        # ---- routes
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._allowed(q):
                return self._send(403, b"Open the address printed in the terminal (it includes the key).",
                                  "text/plain")
            try:
                if u.path == "/":
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8",
                                      {"Content-Security-Policy":
                                       "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                       "img-src 'self' blob: data:; media-src 'self'; connect-src 'self'"})
                if u.path == "/eclectic-logo.png":
                    return self._send(200, (ROOT / "ui" / "eclectic-logo.png").read_bytes(), "image/png")
                if u.path == "/api/state":
                    s = app.session
                    payload = {"open": s is not None, "default_language": app.language or "",
                               **(s.state() if s else {})}
                    payload["sections"] = dict(app.sections)
                    payload["weights"] = dict(app.weights)
                    return self._json(payload)
                if u.path == "/api/ls":
                    return self._json(app.listing((q.get("dir") or [None])[0]))
                s = self._session()
                if u.path == "/media":
                    if s.media_path is None:
                        return self._fail(404, "not ready")
                    return self._media(s.media_path)
                if u.path == "/api/spec":
                    if s.spec is None:
                        return self._fail(404, "no spectrogram")
                    return self._send(200, s.spec.tobytes(), "application/octet-stream",
                                      {"X-Bins": str(s.spec.shape[0]), "X-Cols": str(s.spec.shape[1]),
                                       "X-Dt": repr(s.spec_dt)})
                if u.path == "/api/words":
                    return self._json(s.words_payload())
                if u.path == "/api/faces":
                    return self._json(s.faces_payload())
                if u.path == "/api/selection":
                    return self._json(s.selection_payload())
                if u.path == "/api/mesh":
                    return self._send(200, s.mesh_bytes(int(q["track"][0])), "application/octet-stream")
                if u.path == "/api/thumb":
                    b = s.thumbs.get(int(q["track"][0]))
                    return self._send(200, b, "image/jpeg") if b else self._fail(404, "no thumbnail")
                if u.path == "/api/crop.png":
                    b = s.crop_png(int(q["frame"][0]))
                    return self._send(200, b, "image/png") if b else self._fail(404, "no crop here")
                return self._fail(404, "not found")
            except (ValueError, KeyError) as e:
                return self._fail(400, str(e))
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            u = urlparse(self.path)
            if not self._allowed({}):
                return self._send(403, b"forbidden", "text/plain")
            site = self.headers.get("Sec-Fetch-Site")
            if site and site not in ("same-origin", "none"):
                return self._send(403, b"forbidden", "text/plain")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                if u.path == "/api/quit":
                    self._json({"ok": True})
                    self.wfile.flush()
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if u.path == "/api/open":
                    app.open(Path(body["path"]), body.get("language") or None)
                    return self._json({"ok": True})
                if u.path == "/api/sections":
                    app.set_sections(body)
                    return self._json({"ok": True, "sections": dict(app.sections), "weights": dict(app.weights)})
                s = self._session()
                if u.path == "/api/select":
                    s.select(body.get("ids") or [])
                elif u.path == "/api/keyframe":
                    s.set_keyframe(int(body["track"]), int(body["frame"]), body.get("pts"))
                elif u.path == "/api/clear_keyframes":
                    s.clear_keyframes(int(body["track"]))
                elif u.path == "/api/manual":
                    return self._json({"ok": True, "id": s.add_manual(int(body["frame"]), float(body["x"]),
                                                                      float(body["y"]))})
                elif u.path == "/api/focus":
                    s.focus(body["x0"], body["y0"], body["x1"], body["y1"])
                elif u.path == "/api/lips":
                    s.read_lips()
                elif u.path == "/api/reference":
                    kind = body.get("kind") or ""
                    s.apply_reference(Path(body["path"]).expanduser(), kind)
                elif u.path == "/api/reference/clear":
                    s.clear_reference()
                elif u.path == "/api/save":
                    try:
                        return self._json({"ok": True, "paths": s.save(bool(body.get("overwrite")))})
                    except FileExistsError as e:
                        return self._json({"error": "files exist", "exists": list(e.args)}, 409)
                else:
                    return self._fail(404, "not found")
                return self._json({"ok": True})
            except Busy as e:
                return self._fail(409, f"Still working ({e}). Try again when it finishes.")
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                return self._fail(400, str(e))

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path, nargs="?")
    p.add_argument("--model", default="small", help="Whisper size (default small)")
    p.add_argument("--language", default="en", help="e.g. en (default); 'auto' to detect")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--online", action="store_true", help="allow downloading missing models")
    p.add_argument("--reference", type=Path, default=None,
                   help="song, playback capture, or same-time background or atmosphere noise to cancel")
    p.add_argument("--reference-kind", choices=["music", "noise"], default="music")
    args = p.parse_args()

    language = None if args.language in ("auto", "") else args.language
    app = App(args.model, language)
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = Server(("127.0.0.1", port), make_handler(app))
            break
        except OSError:
            continue
    if server is None:
        print(f"error: no free port in {args.port}-{args.port + 19}", file=sys.stderr)
        return 1
    server.daemon_threads = True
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
                    import time
                    time.sleep(0.2)
                if app.session.error:
                    raise ValueError(app.session.error)
                app.session.apply_reference(args.reference, args.reference_kind)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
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
