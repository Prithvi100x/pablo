"""One place that wires a model client, tools, permissions and context into an AgentLoop.

Used by the CLI, the eval runner, the self-check and the team workers, so they all behave alike.
"""

from __future__ import annotations

from dataclasses import dataclass

from pablo.context.builder import ContextBuilder
from pablo.context.compaction import Compactor
from pablo.context.repomap import RepoMap
from pablo.models.base import ModelClient
from pablo.runtime import verify
from pablo.runtime.budget import Budget
from pablo.runtime.loop import AgentLoop, Approver, FinishCheck, Observer, Snapshotter
from pablo.runtime.prompts import build_system_prompt
from pablo.runtime.state import AgentState
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.defaults import build_default_registry


@dataclass
class HarnessOptions:
    """Feature switches. The eval harness turns them off one at a time (ablations)."""

    mode: Mode = Mode.ASK
    context_builder: bool = True
    repair: bool = True
    notes: bool = True
    repo_map: bool = True
    max_steps: int = 30
    summarizer: str | None = None  # None: use the model profile's setting
    tools: bool = True  # False: one model reply, no tools, no loop (the "LLM only" baseline)
    browser: bool = False  # add the browse_web tool (a headless browser on this computer)
    # team mode only:
    parallel: int = 1  # independent subtasks running at the same time
    engines: str = "pablo"  # "pablo", "claude" or "pablo+claude" (both on every attempt)
    claude_model: str | None = None  # passed to `claude --model`; None: its default
    claude_endpoint: str | None = None  # Anthropic-compatible server for Claude Code (Ollama)
    prefer: str | None = (
        None  # engine that wins a tie; None: pablo on a local endpoint, else claude
    )
    # verify first (runtime/verify.py); single agent only, team workers switch them off:
    auto_check: bool = False  # no --check given: find the project's tests (asks before running)
    failures_first: bool = False  # run the check first and put its output in the request
    draft_first: bool = False  # one raw-style reply, scored in a copy, applied only if better


def command_check(command: str, ctx: ToolContext, timeout: float = 300) -> FinishCheck:
    """A finish check that runs the person's own command (trusted: they typed it)."""
    return verify.command_check(command, ctx, timeout)


def make_loop(
    client: ModelClient,
    ctx: ToolContext,
    *,
    options: HarnessOptions | None = None,
    state: AgentState | None = None,
    observers: list[Observer] | None = None,
    approver: Approver | None = None,
    snapshots: Snapshotter | None = None,
    permissions: PermissionEngine | None = None,
    repo: RepoMap | None = None,
    run_id: str = "r_local",
    role: str = "worker",
    task_id: str | None = None,
    text_reply_finishes: bool = True,
    extra_prompt: str = "",
    budget: Budget | None = None,
    first_step: int = 1,
    check: str | None = None,
) -> AgentLoop:
    opts = options or HarnessOptions()
    registry = build_default_registry(browser=opts.browser)
    profile = client.profile
    prompt = build_system_prompt(ctx.workspace, registry, profile.tool_protocol)
    if extra_prompt:
        prompt += "\n" + extra_prompt
    builder = compactor = None
    if opts.context_builder:
        schemas = registry.schemas() if profile.tool_protocol == "native" else []
        builder = ContextBuilder(
            profile,
            client.count_tokens,
            prompt,
            schemas,
            notes=ctx.notes if opts.notes else None,
            repo=(repo or RepoMap(ctx.workspace)) if opts.repo_map else None,
        )
        use_model = (opts.summarizer or profile.summarizer) == "model"
        compactor = Compactor(builder, client if use_model else None)
    return AgentLoop(
        client,
        registry,
        ctx,
        system_prompt=prompt,
        state=state,
        budget=budget or Budget(max_steps=opts.max_steps),
        permissions=permissions or PermissionEngine(opts.mode, ctx.jail, ctx.shell.name),
        approver=approver,
        observers=observers,
        snapshots=snapshots,
        run_id=run_id,
        role=role,
        task_id=task_id,
        text_reply_finishes=text_reply_finishes,
        builder=builder,
        compactor=compactor,
        max_repairs=2 if opts.repair else 0,
        first_step=first_step,
        finish_check=command_check(check, ctx) if check else None,
        prelude=_prelude(opts, check),
    )


def _prelude(opts: HarnessOptions, check: str | None) -> verify.VerifyFirst | None:
    """Verify first, when switched on. Without any switch the loop behaves exactly as before."""
    extra = opts.failures_first or opts.draft_first
    if not (opts.auto_check or (check and extra)):
        return None
    return verify.VerifyFirst(
        given=check, auto=opts.auto_check, failures_first=opts.failures_first,
        draft=opts.draft_first,
    )  # fmt: skip
