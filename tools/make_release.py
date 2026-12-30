#!/usr/bin/env python3
"""Build a source release of ClearWhisper for macOS, Linux, or Windows.

    python tools/make_release.py --platform linux
    python tools/make_release.py --platform macos
    python tools/make_release.py --platform windows
    python tools/make_release.py --platform all

The same program goes into every archive. The platform chooses the archive
name and a BUILD.txt that points at that machine's release note. The
virtualenv, footage, and downloaded weights stay out. Create those on the
machine that will run the release.

The archive command runs on macOS, Linux, and Windows. Needs git and the
Python standard library. `--platform both` still writes the macOS and Linux
archives.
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
PLATFORMS = ("macos", "linux", "windows")
MACHINES = {
    "macos": "Apple Silicon, macOS 15 or newer",
    "linux": "Linux x86_64 with AVX2, Ubuntu 24.04",
    "windows": "Windows x86_64 with AVX2, Windows 10 or newer",
}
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
    "releases/windows.md",
    "tools/setup_models.py",
    "tools/make_release.py",
    "models/confidence_small.json",
    "models/confidence_vsr.json",
)


def git_files() -> list[str]:
    """Return the paths git tracks, which are the files that go into a release."""
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    names = [name for name in output.decode().split("\0") if name]
    # An empty list means this is not a git checkout.
    if not names:
        raise SystemExit("error: git ls-files returned no files")
    return names


def head_id() -> str:
    """Return the short commit id, or unknown when git cannot read it."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except subprocess.CalledProcessError:
        return "unknown"


def release_version() -> str:
    """Return the version written in VERSION."""
    path = ROOT / "VERSION"
    # A missing or empty VERSION cannot name the release.
    if not path.is_file():
        raise SystemExit("error: VERSION is missing")
    version = path.read_text().strip()
    if not version:
        raise SystemExit("error: VERSION is empty")
    return version


def build_text(platform: str, commit: str) -> str:
    """Return the BUILD.txt text for one platform."""
    note = f"releases/{platform}.md"
    others = [name for name in PLATFORMS if name != platform]
    other_notes = " and ".join(f"releases/{name}.md" for name in others)
    return (
        f"ClearWhisper source release for {platform}\n"
        f"Version: {release_version()}\n"
        f"Commit: {commit}\n"
        f"Machine: {MACHINES[platform]}\n"
        f"Install notes: {note}\n"
        f"The same source is also released for {' and '.join(others)}. Those notes are {other_notes}.\n"
        "This archive does not contain the virtualenv, the footage, or the downloaded model weights.\n"
    )


def archive_name(platform: str, commit: str) -> str:
    """Return the archive file name for one platform and commit."""
    return f"clearwhisper-{platform}-{commit}.tar.gz"


def build_one(platform: str, out_dir: Path, files: list[str], commit: str) -> Path:
    """Write one platform archive and return its path."""
    # An unknown platform is refused before any file is written.
    if platform not in PLATFORMS:
        raise SystemExit(f"error: platform must be macos, linux, or windows, not {platform}")
    missing = [name for name in REQUIRED if name not in files or not (ROOT / name).is_file()]
    # A release that lacks a required file is refused.
    if missing:
        raise SystemExit("error: release is missing " + ", ".join(missing))

    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / archive_name(platform, commit)
    prefix = f"clearwhisper-{platform}-{commit}"
    build = build_text(platform, commit)

    with tarfile.open(destination, "w:gz") as archive:
        # Each tracked file that still exists is added under the release folder.
        for name in files:
            path = ROOT / name
            # A tracked path that is not a file is skipped.
            if not path.is_file():
                continue
            archive.add(path, arcname=f"{prefix}/{name}")
        info = tarfile.TarInfo(name=f"{prefix}/BUILD.txt")
        data = build.encode()
        info.size = len(data)
        archive.addfile(info, fileobj=io.BytesIO(data))

    with tarfile.open(destination, "r:gz") as archive:
        members = set(archive.getnames())
    # The finished archive must hold every required file.
    for name in REQUIRED:
        if f"{prefix}/{name}" not in members:
            destination.unlink(missing_ok=True)
            raise SystemExit(f"error: {destination.name} is missing {name}")
    # BUILD.txt is written by this tool and must be present.
    if f"{prefix}/BUILD.txt" not in members:
        destination.unlink(missing_ok=True)
        raise SystemExit(f"error: {destination.name} is missing BUILD.txt")
    return destination


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        # Read the file in chunks so a large archive is not loaded at once.
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def platforms_for(choice: str) -> tuple[str, ...]:
    """Return the platforms named by the --platform choice."""
    # all writes every platform. both writes macOS and Linux.
    if choice == "all":
        return PLATFORMS
    if choice == "both":
        return ("macos", "linux")
    return (choice,)


def main() -> int:
    """Build the requested release archives and print each path, size, and checksum."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", choices=("macos", "linux", "windows", "both", "all"), required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "releases" / "dist")
    args = parser.parse_args()

    files = git_files()
    commit = head_id()
    written = []
    # Write one archive for each requested platform.
    for platform in platforms_for(args.platform):
        destination = build_one(platform, args.out_dir, files, commit)
        written.append(destination)
        print(f"{destination}  {destination.stat().st_size} bytes  sha256 {sha256(destination)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
