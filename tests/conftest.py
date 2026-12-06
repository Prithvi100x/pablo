from __future__ import annotations

from pathlib import Path

import pytest

from pablo.tools.base import ToolContext, ToolRegistry
from pablo.tools.edit import EditFile, WriteFile
from pablo.tools.files import ListDir, ReadFile
from pablo.tools.shell import RunCommand


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext.create(workspace)


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    for tool in (ReadFile(), ListDir(), WriteFile(), EditFile(), RunCommand()):
        reg.register(tool)
    return reg
