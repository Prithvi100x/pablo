"""The probes: a needle-in-context recall test and a set of tool-calling checks."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pablo.errors import ModelError
from pablo.models.base import Message, ModelClient
from pablo.runtime.prompts import build_system_prompt
from pablo.runtime.schema import build_action_schema
from pablo.runtime.toolcall import ParsedAction, parse_response
from pablo.tools.base import ToolRegistry
from pablo.tools.defaults import build_default_registry

NEEDLE_SIZES = [2048, 4096, 8192, 16384, 32768]
DEPTHS = (0.1, 0.5, 0.9)
PROTOCOLS = ["native", "json", "text"]  # preference order when scores tie
ADJECTIVES = ["tangerine", "velvet", "copper", "marble", "willow", "ember", "cobalt", "saffron"]
NOUNS = ["valve", "sensor", "ledger", "gateway", "harbor", "relay", "turbine", "archive"]


@dataclass
class ToolCase:
    instruction: str
    tool: str
    expect: dict[str, tuple[str, Any]]  # arg -> ('eq' | 'contains', value)
    fidelity: bool = False  # exact copying of an awkward path


TOOL_CASES = [
    ToolCase("List the files in the folder src.", "list_dir", {"path": ("eq", "src")}),
    ToolCase("Read the file README.md.", "read_file", {"path": ("eq", "README.md")}),
    ToolCase(
        "Read lines 10 to 20 of app/main.py.",
        "read_file",
        {"path": ("eq", "app/main.py"), "start": ("eq", 10), "end": ("eq", 20)},
    ),
    ToolCase(
        "Create a new file notes.txt containing the text: hello world",
        "write_file",
        {"path": ("eq", "notes.txt"), "content": ("contains", "hello")},
    ),
    ToolCase(
        "In config.ini replace the text 'debug=false' with 'debug=true'.",
        "edit_file",
        {
            "path": ("eq", "config.ini"),
            "old": ("contains", "debug=false"),
            "new": ("contains", "debug=true"),
        },
    ),
    ToolCase(
        "Run the tests with the command: pytest -q",
        "run_command",
        {"command": ("contains", "pytest")},
    ),
    ToolCase(
        "The work is complete. Finish with the summary: everything works.",
        "finish",
        {"summary": ("contains", "works")},
    ),
    ToolCase(
        "Read the file named 'my docs/Final Report v2.txt'.",
        "read_file",
        {"path": ("eq", "my docs/Final Report v2.txt")},
        fidelity=True,
    ),
]


def build_haystack(size_tokens: int, depth: float, rng: random.Random) -> tuple[str, str]:
    """Filler text of about size_tokens, with one secret code word hidden at the given depth."""
    word = f"{rng.choice(ADJECTIVES)}-{rng.randint(1000, 9999)}"
    needle = f"IMPORTANT: the secret code word is {word}."
    lines: list[str] = []
    chars = 0
    target_chars = int(size_tokens * 3.2)
    while chars < target_chars:
        line = (
            f"Log {rng.randint(100, 999)}: the {rng.choice(NOUNS)} at station "
            f"{rng.randint(1, 99)} was checked and recorded without problems."
        )
        lines.append(line)
        chars += len(line) + 1
    lines.insert(int(len(lines) * depth), needle)
    return "\n".join(lines), word


async def needle_probe(client: ModelClient, size: int, depth: float, rng: random.Random) -> bool:
    text, word = build_haystack(size, depth, rng)
    question = (
        "\n\nQuestion: what is the secret code word mentioned above? "
        "Answer with only the code word."
    )
    try:
        resp = await client.complete([Message("user", text + question)])
    except ModelError:
        return False
    return word.lower() in resp.text.lower()


def _matches(args: dict[str, Any], expect: dict[str, tuple[str, Any]]) -> bool:
    for key, (mode, want) in expect.items():
        got = args.get(key)
        if mode == "eq" and got != want:
            return False
        if mode == "contains" and not (isinstance(got, str) and str(want) in got):
            return False
    return True


async def tool_probe(
    client: ModelClient, protocol: str, case: ToolCase, registry: ToolRegistry | None = None
) -> tuple[bool, int, str]:
    """Returns (success, completion_tokens, detail)."""
    reg = registry or build_default_registry()
    messages = [
        Message("system", build_system_prompt(Path("/workspace"), reg, protocol)),
        Message("user", case.instruction),
    ]
    tools = reg.schemas() if protocol == "native" else None
    schema = build_action_schema(reg) if protocol == "json" else None
    try:
        resp = await client.complete(messages, tools=tools, json_schema=schema)
    except ModelError as exc:
        return False, 0, f"server error: {str(exc)[:80]}"
    parsed = parse_response(resp, reg.names())
    tokens = resp.usage.completion_tokens
    if not isinstance(parsed, list) or not parsed:
        return False, tokens, "no usable tool call"
    action: ParsedAction = parsed[0]
    if action.name != case.tool:
        return False, tokens, f"called {action.name}, wanted {case.tool}"
    tool = reg.get(action.name)
    assert tool is not None
    try:
        tool.args_model.model_validate(action.args)
    except Exception:
        return False, tokens, "arguments failed validation"
    if not _matches(action.args, case.expect):
        return False, tokens, f"wrong argument values: {action.args}"
    return True, tokens, "ok"
