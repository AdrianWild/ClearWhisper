#!/usr/bin/env python3
"""Build a source release of ClearWhisper for macOS or Linux.

    .venv/bin/python tools/make_release.py --platform linux
    .venv/bin/python tools/make_release.py --platform macos
    .venv/bin/python tools/make_release.py --platform both

The same program goes into both archives. The platform chooses the archive
name and a BUILD.txt that points at that machine's release note. The
virtualenv, footage, and downloaded weights stay out. Create those on the
machine that will run the release.

Works on macOS and on Linux. Needs git and the Python standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORMS = ("macos", "linux")
REQUIRED = (
    "clearwhisper.py",
    "clearwhisper_ui.py",
    "ui/index.html",
    "ui/eclectic-logo.png",
    "requirements.txt",
    "LICENSE",
    "README.md",
    "VERSION",
    "releases/macos.md",
    "releases/linux.md",
    "tools/setup_models.py",
    "tools/make_release.py",
    "models/confidence_small.json",
    "models/confidence_vsr.json",
)


def git_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    names = [n for n in out.decode().split("\0") if n]
    if not names:
        raise SystemExit("error: git ls-files returned no files")
    return names


def head_id() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except subprocess.CalledProcessError:
        return "unknown"


def release_version() -> str:
    path = ROOT / "VERSION"
    if not path.is_file():
        raise SystemExit("error: VERSION is missing")
    version = path.read_text().strip()
    if not version:
        raise SystemExit("error: VERSION is empty")
    return version


def build_text(platform: str, commit: str) -> str:
    note = f"releases/{platform}.md"
    other = "linux" if platform == "macos" else "macos"
    machine = "Apple Silicon, macOS 15 or newer" if platform == "macos" else "Linux x86_64 with AVX2, Ubuntu 24.04"
    return (
        f"ClearWhisper source release for {platform}\n"
        f"Version: {release_version()}\n"
        f"Commit: {commit}\n"
        f"Machine: {machine}\n"
        f"Install notes: {note}\n"
        f"The same source also runs on {other}. Those notes are releases/{other}.md.\n"
        "This archive does not contain the virtualenv, the footage, or the downloaded model weights.\n"
    )


def archive_name(platform: str, commit: str) -> str:
    return f"clearwhisper-{platform}-{commit}.tar.gz"


def build_one(platform: str, out_dir: Path, files: list[str], commit: str) -> Path:
    if platform not in PLATFORMS:
        raise SystemExit(f"error: platform must be macos or linux, not {platform}")
    missing = [name for name in REQUIRED if name not in files or not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("error: release is missing " + ", ".join(missing))

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / archive_name(platform, commit)
    prefix = f"clearwhisper-{platform}-{commit}"
    build = build_text(platform, commit)

    with tarfile.open(dest, "w:gz") as tar:
        for name in files:
            path = ROOT / name
            if not path.is_file():
                continue
            tar.add(path, arcname=f"{prefix}/{name}")
        info = tarfile.TarInfo(name=f"{prefix}/BUILD.txt")
        data = build.encode()
        info.size = len(data)
        tar.addfile(info, fileobj=io.BytesIO(data))

    with tarfile.open(dest, "r:gz") as tar:
        members = set(tar.getnames())
    for name in REQUIRED:
        if f"{prefix}/{name}" not in members:
            dest.unlink(missing_ok=True)
            raise SystemExit(f"error: {dest.name} is missing {name}")
    if f"{prefix}/BUILD.txt" not in members:
        dest.unlink(missing_ok=True)
        raise SystemExit(f"error: {dest.name} is missing BUILD.txt")
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--platform", choices=("macos", "linux", "both"), required=True)
    p.add_argument("--out-dir", type=Path, default=ROOT / "releases" / "dist")
    args = p.parse_args()

    files = git_files()
    commit = head_id()
    platforms = PLATFORMS if args.platform == "both" else (args.platform,)
    written = []
    for platform in platforms:
        dest = build_one(platform, args.out_dir, files, commit)
        written.append(dest)
        print(f"{dest}  {dest.stat().st_size} bytes  sha256 {sha256(dest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
