"""System prompts. Short and imperative: small models follow short instructions best."""

from __future__ import annotations

from pathlib import Path

from pablo.platform.shells import describe_environment
from pablo.tools.base import ToolRegistry, describe_args


def build_system_prompt(workspace: Path, registry: ToolRegistry, protocol: str) -> str:
    lines = [
        "You are PABLO, a careful assistant for code and files. You work in the user's workspace.",
        describe_environment(workspace),
        "RULES:",
        "- Make one tool call per reply.",
        "- Read a file before you edit it. Prefer small edits over rewriting whole files.",
        "- Check your work by running tests or commands when they exist.",
        "- Use note(text) to save facts you will need later (paths, commands, decisions).",
        "- If a tool returns an error, read its HINT and change your approach. Do not repeat it.",
        "- When the task is done, call finish(summary). If no tool is needed, just answer.",
    ]
    if protocol in ("text", "json"):
        lines.append("TOOLS:")
        for name in registry.names():
            tool = registry.get(name)
            if tool is not None:
                lines.append(f"- {name}: {tool.description} Args: {describe_args(tool.args_model)}")
    if protocol == "text":
        lines += [
            "Reply with exactly one block and nothing else:",
            "ACTION: <tool_name>",
            "ARGS: <one line of JSON>",
            'Example:\nACTION: read_file\nARGS: {"path": "src/app.py"}',
        ]
    elif protocol == "json":
        lines += [
            "Reply with exactly one JSON object and nothing else:",
            '{"tool": "<tool_name>", "args": {...}}',
            'Example: {"tool": "read_file", "args": {"path": "src/app.py"}}',
        ]
    return "\n".join(lines)
