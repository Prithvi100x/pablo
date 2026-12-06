"""The standard tool set."""

from __future__ import annotations

from pablo.tools.base import ToolRegistry
from pablo.tools.browser import BrowseWeb
from pablo.tools.control import Finish
from pablo.tools.edit import EditFile, WriteFile
from pablo.tools.files import ListDir, ReadFile
from pablo.tools.notes import SaveNote
from pablo.tools.shell import RunCommand


def build_default_registry(*, browser: bool = False) -> ToolRegistry:
    """The standard tools; `browser=True` adds browse_web (off by default: small context)."""
    registry = ToolRegistry()
    for tool in (
        ReadFile(),
        ListDir(),
        WriteFile(),
        EditFile(),
        RunCommand(),
        SaveNote(),
        Finish(),
    ):
        registry.register(tool)
    if browser:
        registry.register(BrowseWeb())
    return registry
