"""Release archives for macOS, Linux, and Windows. No models needed."""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clearwhisper_ui import venv_python  # noqa: E402
from tools.make_release import PLATFORMS, REQUIRED, archive_name, build_one, git_files, head_id  # noqa: E402


def test_release_archives_contain_the_program(tmp_path: Path):
    files = git_files()
    commit = head_id()
    for platform in PLATFORMS:
        dest = build_one(platform, tmp_path, files, commit)
        assert dest.name == archive_name(platform, commit)
        prefix = f"clearwhisper-{platform}-{commit}"
        with tarfile.open(dest, "r:gz") as tar:
            names = set(tar.getnames())
            build = tar.extractfile(f"{prefix}/BUILD.txt").read().decode()
        for name in REQUIRED:
            assert f"{prefix}/{name}" in names
        assert f"source release for {platform}" in build
        assert "Version: 2026.12.22" in build
        assert f"releases/{platform}.md" in build
        for other in PLATFORMS:
            if other != platform:
                assert f"releases/{other}.md" in build


def test_windows_venv_python_uses_scripts(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert venv_python(ROOT) == ROOT / ".venv" / "Scripts" / "python.exe"
    monkeypatch.setattr(sys, "platform", "linux")
    assert venv_python(ROOT) == ROOT / ".venv" / "bin" / "python"
