from __future__ import annotations

import os
from pathlib import Path

import pytest

from pablo.errors import ErrorCode
from pablo.safety.pathjail import JailError, PathJail


def test_accepts_inside_paths_including_new_files(workspace: Path) -> None:
    jail = PathJail(workspace)
    (workspace / "src").mkdir()
    assert jail.check("src") == (workspace / "src").resolve()
    assert jail.check("src/new_file.py") == (workspace / "src" / "new_file.py").resolve()
    assert jail.check(workspace / "a.txt") == (workspace / "a.txt").resolve()


def test_rejects_parent_escape(workspace: Path) -> None:
    jail = PathJail(workspace)
    with pytest.raises(JailError) as err:
        jail.check("../outside.txt")
    assert err.value.code == ErrorCode.PATH_OUTSIDE_WORKSPACE


def test_rejects_absolute_outside(workspace: Path, tmp_path: Path) -> None:
    with pytest.raises(JailError):
        PathJail(workspace).check(tmp_path / "other.txt")


def test_rejects_sibling_with_same_prefix(tmp_path: Path) -> None:
    work = tmp_path / "work"
    evil = tmp_path / "work-evil"
    work.mkdir()
    evil.mkdir()
    with pytest.raises(JailError):
        PathJail(work).check(evil / "x.txt")


def test_rejects_symlink_escape(workspace: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    try:
        os.symlink(outside, workspace / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    with pytest.raises(JailError):
        PathJail(workspace).check("link/secret.txt")


@pytest.mark.parametrize("name", [".env", ".env.local", "deploy.pem", "id_rsa", ".ssh/config"])
def test_protected_files_denied(workspace: Path, name: str) -> None:
    with pytest.raises(JailError) as err:
        PathJail(workspace).check(name)
    assert err.value.code == ErrorCode.PERMISSION_DENIED


def test_null_byte_rejected(workspace: Path) -> None:
    with pytest.raises(JailError):
        PathJail(workspace).check("a\x00b")
