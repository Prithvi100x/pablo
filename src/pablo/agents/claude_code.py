"""Claude Code as a second harness: one subtask, run headless with `claude -p`, in a sandbox.

Pablo stays in charge. Claude Code gets the subtask, the handoffs from earlier subtasks and the
last failure, and works in a throwaway copy of the workspace (see `agents/sandbox.py`). It may read
and edit files there, but it is not allowed to run shell commands or reach the web: those would
bypass Pablo's `PermissionEngine`. Pablo's verifier runs the check command, and the changes reach
the real workspace only through Pablo's own permission check and approval prompt.

Needs the `claude` CLI installed and signed in (`claude` once, which opens the browser to log in,
or ANTHROPIC_API_KEY). Tests use a fake `claude` executable, never the real service.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pablo.agents.worker import Handoff, WorkerResult, format_handoffs
from pablo.memory.ledger import LedgerTask
from pablo.models.base import Usage
from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv_async
from pablo.safety.env import build_child_env
from pablo.safety.redact import redact

ALLOWED_TOOLS = ("Read", "Edit", "Write", "MultiEdit", "Glob", "Grep", "LS")
DENIED_TOOLS = ("Bash", "WebFetch", "WebSearch", "NotebookEdit", "Task")
# Only what the claude CLI needs to find its login; nothing else from the parent environment.
AUTH_ENV = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "AWS_PROFILE",
    "AWS_REGION", "ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION",
)  # fmt: skip


@dataclass
class ClaudeSettings:
    executable: str | None = None  # default: $PABLO_CLAUDE_BIN, then `claude` on PATH
    model: str | None = None  # e.g. "sonnet" or "opus"; None: the CLI's own default
    max_turns: int = 30
    timeout: float = 900.0
    # Anthropic-compatible server instead of Anthropic's (Ollama: http://localhost:11434), as
    # `ollama launch claude` does. Then `model` names a local model, e.g. "qwen3:4b".
    endpoint: str | None = None


def find_claude(settings: ClaudeSettings | None = None) -> str | None:
    """Path of the claude CLI, or None when it is not installed."""
    wanted = (settings.executable if settings else None) or os.environ.get("PABLO_CLAUDE_BIN")
    if wanted:
        return shutil.which(wanted) or (wanted if Path(wanted).is_file() else None)
    return shutil.which("claude")  # WINDOWS-VERIFY: npm installs claude.cmd


def claude_prompt(task: LedgerTask, handoffs: list[Handoff], failure: str) -> str:
    done_when = (
        f"the command `{task.contract['cmd']}` would succeed (Pablo runs it after you finish)"
        if task.contract
        else "the subtask is complete"
    )
    lines = [
        "You are one worker in a team run by another agent harness (Pablo).",
        "Do exactly ONE subtask in the current directory by reading and editing files.",
        "You cannot run shell commands here; Pablo verifies your work afterwards.",
        "When you are done, reply with a two-line summary of what you changed.",
        f"SUBTASK: {task.title}",
        f"DONE WHEN: {done_when}",
    ]
    if handoffs:
        lines += ["EARLIER SUBTASKS (already done, do not redo):", format_handoffs(handoffs)]
    if failure:
        lines += ["YOUR PREVIOUS ATTEMPT FAILED:", failure, "Try a different approach."]
    return "\n".join(lines)


def claude_argv(exe: str, prompt: str, settings: ClaudeSettings) -> list[str]:
    argv = [
        exe, "-p", prompt, "--output-format", "json", "--permission-mode", "acceptEdits",
        "--allowedTools", ",".join(ALLOWED_TOOLS), "--disallowedTools", ",".join(DENIED_TOOLS),
        "--max-turns", str(settings.max_turns),
    ]  # fmt: skip
    if settings.model:
        argv += ["--model", settings.model]
    return argv


def claude_env(settings: ClaudeSettings | None = None) -> dict[str, str]:
    extra = {k: v for k, v in os.environ.items() if k in AUTH_ENV}
    if settings is not None and settings.endpoint:
        # a local server: no Anthropic login is used or sent anywhere
        for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
                    "CLAUDE_CODE_USE_VERTEX"):  # fmt: skip
            extra.pop(key, None)
        extra["ANTHROPIC_BASE_URL"] = settings.endpoint.rstrip("/")
        extra["ANTHROPIC_AUTH_TOKEN"] = extra.get("ANTHROPIC_AUTH_TOKEN") or "ollama"
        extra["ANTHROPIC_API_KEY"] = ""
    return build_child_env(extra=extra)


def parse_claude_output(stdout: str) -> dict[str, Any] | None:
    """The final `result` object of `--output-format json` (also accepts a list or JSON lines)."""
    text = stdout.strip()
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except json.JSONDecodeError:
        for line in text.splitlines():
            try:
                candidates.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    flat: list[Any] = []
    for item in candidates:
        flat.extend(item if isinstance(item, list) else [item])
    results = [x for x in flat if isinstance(x, dict) and x.get("type") == "result"]
    return results[-1] if results else None


def _usage(data: dict[str, Any]) -> Usage:
    raw = data.get("usage") or {}
    prompt = sum(
        int(raw.get(k) or 0)
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    return Usage(prompt, int(raw.get("output_tokens") or 0))


async def run_claude_worker(
    settings: ClaudeSettings,
    workdir: Path,
    task: LedgerTask,
    handoffs: list[Handoff],
    *,
    failure: str = "",
) -> WorkerResult:
    """Run one subtask with Claude Code in `workdir` (a sandbox). Never raises."""
    exe = find_claude(settings)
    if exe is None:
        return WorkerResult(
            "error",
            "the claude CLI is not installed (npm install -g @anthropic-ai/claude-code)",
            0, Usage(0, 0), [], 0,
        )  # fmt: skip
    argv = claude_argv(exe, claude_prompt(task, handoffs, failure), settings)
    try:
        proc = await run_argv_async(
            argv, cwd=workdir, env=claude_env(settings), timeout=settings.timeout
        )
    except OSError as exc:
        return WorkerResult("error", f"could not start claude: {exc}", 0, Usage(0, 0), [], 0)
    out = decode_output(proc.stdout)
    data = parse_claude_output(out)
    if proc.timed_out:
        return WorkerResult(
            "budget", f"claude did not finish within {settings.timeout:.0f}s", 0, Usage(0, 0), [], 0
        )
    if data is None:
        err = redact(decode_output(proc.stderr) or out).strip()[-300:]
        return WorkerResult(
            "error", f"claude exited {proc.exit_code} without a result: {err}", 0,
            Usage(0, 0), [], 0,
        )  # fmt: skip
    summary = redact(str(data.get("result") or "")).strip()[:1200]
    turns = int(data.get("num_turns") or 0)
    subtype = str(data.get("subtype") or "")
    if data.get("is_error") or proc.exit_code != 0 or subtype not in ("", "success"):
        status = "budget" if subtype == "error_max_turns" else "error"
        why = summary or subtype or f"exit {proc.exit_code}"
        return WorkerResult(status, f"claude: {why}", turns, _usage(data), [], 0)
    return WorkerResult("finished", summary or "(no summary)", turns, _usage(data), [], 0)
