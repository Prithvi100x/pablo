"""More commands: check, calibrate, eval, context, rewind, fork, diff-run, audit."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

import pablo.cli as cli
from pablo.agents.claude_code import find_claude
from pablo.agents.orchestrator import parse_engines
from pablo.agents.receipts import audit as run_audit
from pablo.calibrate.profile_io import model_card, write_profile
from pablo.calibrate.runner import calibrate as run_calibration
from pablo.cli import (
    ContextOpt,
    EndpointOpt,
    InteractiveOpt,
    ModelOpt,
    ModeOpt,
    ProfileOpt,
    ProfilesFileOpt,
    ProtocolOpt,
    SnapshotsOpt,
    StepsOpt,
    WorkspaceOpt,
    app,
    build_session,
    console,
    run_blocking,
)
from pablo.config import ConfigError, resolve_profile
from pablo.context.builder import ContextManifest
from pablo.evals.report import compare_markdown, save_result, summarize, to_markdown
from pablo.evals.runner import (
    comparison_configs,
    run_ablation,
    run_suite,
    standard_ablations,
)
from pablo.evals.tasks import load_tasks
from pablo.harness import HarnessOptions
from pablo.memory.session import find_session, last_step, load_events
from pablo.memory.snapshots import SnapshotStore
from pablo.memory.timetravel import diff_runs, fork_transcript, snapshot_for_step
from pablo.models.base import ModelProfile
from pablo.safety.permissions import Mode
from pablo.selfcheck import FAIL, OK, SKIP, WARN, CheckResult, run_live_checks, run_offline_checks
from pablo.tools.base import ToolContext
from pablo.ui import render_manifest

SYMBOL = {OK: ("✓", "green"), FAIL: ("✗", "red"), SKIP: ("–", "dim"), WARN: ("!", "yellow")}


def _profile_or_exit(
    workspace: Path,
    model: str | None,
    endpoint: str | None,
    profile: str | None,
    profiles_file: Path | None,
    context: int | None,
    protocol: str | None,
) -> ModelProfile:
    try:
        chosen = resolve_profile(
            workspace=workspace.resolve(),
            profile=profile,
            profiles_file=profiles_file,
            model=model,
            endpoint=endpoint,
            context=context,
        )
    except ConfigError as exc:
        raise cli._fail(str(exc)) from exc
    if protocol:
        if protocol not in cli.PROTOCOLS:
            raise cli._fail(f"--protocol must be one of: {', '.join(cli.PROTOCOLS)}")
        chosen = replace(chosen, tool_protocol=protocol)
    return chosen


def _session_events(workspace: Path, ref: str) -> tuple[Path, list[dict[str, Any]]]:
    path = find_session(workspace.resolve() / ".pablo", ref)
    if path is None:
        raise cli._fail(f"no single saved session matches '{ref}' (see: pablo sessions)")
    return path, load_events(path)


# ---------------------------------------------------------------- check
@app.command()
def check(
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    protocol: str | None = ProtocolOpt,
) -> None:
    """Test that Pablo works on this computer. Add --model to test your real model too."""
    console.print("[bold]Checking Pablo on this computer (no AI model needed)...[/bold]")
    results = run_blocking(run_offline_checks())
    live = bool(model or profile)
    if live:
        chosen = _profile_or_exit(
            workspace, model, endpoint, profile, profiles_file, context, protocol
        )
        console.print(f"[bold]Checking your model: {escape(chosen.model)} ...[/bold]")
        results += run_blocking(run_live_checks(chosen, cli.make_client))
    _print_checks(results)
    counts = {s: sum(r.status == s for r in results) for s in (OK, FAIL, WARN, SKIP)}
    console.print(
        f"\n{counts[OK]} passed · {counts[FAIL]} failed · "
        f"{counts[WARN]} warnings · {counts[SKIP]} skipped"
    )
    if counts[FAIL]:
        console.print("[red]Something is not working. Send me this output and I will fix it.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Pablo works on this computer.[/green]")
    if not live:
        console.print("To also test your real model:  pablo check --model <model-name>")


def _print_checks(results: list[CheckResult]) -> None:
    table = Table(show_header=False, box=None, pad_edge=False)
    tips: list[str] = []
    for r in results:
        symbol, style = SYMBOL[r.status]
        table.add_row(Text(symbol, style=style), Text(r.name), Text(r.detail, style="dim"))
        if r.tip and r.status in (FAIL, WARN):
            tips.append(f"{r.name}: {r.tip}")
    console.print(table)
    for tip in tips:
        console.print(Text(f"tip: {tip}", style="yellow"))


# ---------------------------------------------------------------- calibrate
@app.command()
def calibrate(
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    max_context: int = typer.Option(16384, "--max-context", help="Largest context size to test."),
    quick: bool = typer.Option(False, "--quick", help="Test up to 4096 tokens only."),
    save: bool = typer.Option(True, "--save/--no-save", help="Write the tuned profile."),
    name: str | None = typer.Option(None, "--name", help="Name for the saved profile."),
) -> None:
    """Measure a model (real context size, best tool-calling mode) and save a tuned profile."""
    base = _profile_or_exit(workspace, model, endpoint, profile, profiles_file, context, None)
    console.print(
        f"Calibrating {escape(base.model)}. This asks the model a few dozen short questions."
    )
    client = cli.make_client(base)

    async def go() -> Any:
        try:
            return await run_calibration(
                client,
                max_context=max_context,
                quick=quick,
                progress=lambda m: console.print(f"  {escape(m)}"),
            )
        finally:
            aclose = getattr(client, "aclose", None)
            if aclose is not None:
                await aclose()

    result = run_blocking(go())
    tuned = result.to_profile(base, name=name or base.name)
    table = Table("measurement", "result")
    table.add_row("usable context", f"{result.usable_tokens or 'unknown'} tokens")
    for size, recall in sorted(result.recall.items()):
        table.add_row(f"  recall at {size}", f"{recall:.0%}")
    for proto, score in result.protocol_scores.items():
        table.add_row(f"tool calling: {proto}", f"{score:.0%}")
    table.add_row("best mode", result.best_protocol)
    table.add_row("exact path copying", f"{result.fidelity:.0%}")
    table.add_row("speed", f"{result.tokens_per_second or '?'} tokens/s")
    console.print(table)
    for warning in result.warnings:
        console.print(Text(f"warning: {warning}", style="yellow"))
    if save:
        state_dir = workspace.resolve() / ".pablo"
        write_profile(state_dir / "profiles.toml", tuned)
        card = state_dir / "model-cards" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", tuned.name) + ".md")
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text(model_card(result, tuned), encoding="utf-8")
        console.print(
            f"Saved profile '{escape(tuned.name)}' and a model card ({escape(str(card))})."
        )
        console.print(f'Use it with:  pablo run "..." --profile {escape(tuned.name)}')


# ---------------------------------------------------------------- eval
@app.command("eval")
def eval_command(
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    protocol: str | None = ProtocolOpt,
    tasks: str | None = typer.Option(None, "--tasks", help="Comma-separated task ids."),
    tier: str | None = typer.Option(None, "--tier", help="easy, medium or hard."),
    runs: int = typer.Option(3, "--runs", min=1, help="Runs per task (models vary, so repeat)."),
    out: Path | None = typer.Option(None, "--out", help="Where to save results."),
    list_only: bool = typer.Option(False, "--list", help="List the tasks and exit."),
    team: bool = typer.Option(False, "--team", help="Use plan, workers and verifier."),
    ablate: bool = typer.Option(
        False, "--ablate", help="Compare the full harness with features off."
    ),
    timeout: float = typer.Option(900.0, "--timeout", help="Seconds allowed per run."),
    compare: bool = typer.Option(
        False,
        "--compare",
        help="LLM only vs bare loop vs Pablo vs team (and Claude Code rows when installed).",
    ),
    parallel: int = typer.Option(3, "--parallel", min=1, max=8, help="Parallel subtasks (team)."),
    engine: str = typer.Option(
        "pablo", "--engine", help="pablo, claude or pablo+claude (both on every attempt)."
    ),
    claude_model: str | None = typer.Option(None, "--claude-model", help="Model for Claude Code."),
    claude_endpoint: str | None = typer.Option(
        None, "--claude-endpoint", help="Local server for Claude Code, e.g. http://localhost:11434."
    ),
) -> None:
    """Score the agent on built-in tasks (pass rate, steps, tokens), several runs each."""
    chosen_tasks = load_tasks()
    if tier:
        chosen_tasks = [t for t in chosen_tasks if t.tier == tier]
    if tasks:
        wanted = {x.strip() for x in tasks.split(",")}
        unknown = wanted - {t.id for t in chosen_tasks}
        if unknown:
            raise cli._fail(
                f"unknown task ids: {', '.join(sorted(unknown))} (see: pablo eval --list)"
            )
        chosen_tasks = [t for t in chosen_tasks if t.id in wanted]
    if list_only:
        table = Table("id", "tier", "goal")
        for t in chosen_tasks:
            table.add_row(Text(t.id), Text(t.tier), Text(t.goal[:80]))
        console.print(table)
        return
    if not chosen_tasks:
        raise cli._fail("no tasks selected")
    base = _profile_or_exit(workspace, model, endpoint, profile, profiles_file, context, protocol)
    out_dir = out or workspace.resolve() / ".pablo" / "evals"
    try:
        engines = parse_engines(engine)
    except ValueError as exc:
        raise cli._fail(str(exc)) from exc
    has_claude = find_claude() is not None
    if "claude" in engines and not has_claude:
        raise cli._fail(
            "the claude CLI was not found",
            "Install it: npm install -g @anthropic-ai/claude-code, then run `claude` to sign in.",
        )
    opts = HarnessOptions(
        mode=Mode.AUTO_EDIT, parallel=parallel, engines="+".join(engines),
        claude_model=claude_model or (base.model if claude_endpoint else None),
        claude_endpoint=claude_endpoint,
    )  # fmt: skip
    say = lambda m: console.print(Text(m, style="dim"))  # noqa: E731
    console.print(Text(f"Running {len(chosen_tasks)} tasks × {runs} runs on {base.model}..."))
    if compare and not has_claude:
        console.print(
            Text("claude CLI not found: the Claude Code rows are left out.", style="pablo.warn")
        )
    if ablate or compare:
        if compare:
            configs = comparison_configs(
                replace(opts, engines="pablo"), claude=has_claude, parallel=parallel
            )
        else:
            configs = standard_ablations(opts) + ([("team mode", opts, True)] if team else [])
        results = run_blocking(
            run_ablation(
                chosen_tasks,
                cli.make_client,
                base,
                configs,
                runs=runs,
                timeout=timeout,
                progress=say,
            )
        )
        folder = out_dir / ("compare" if compare else "ablation")
        for name, result in results.items():
            save_result(result, folder / re.sub(r"\W+", "_", name).strip("_").lower())
        markdown = compare_markdown(results)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "table.md").write_text(markdown, encoding="utf-8")
        console.print(Text(markdown))
        console.print(Text(f"Saved: {folder}"))
        return
    result = run_blocking(
        run_suite(
            chosen_tasks,
            cli.make_client,
            base,
            runs=runs,
            options=opts,
            orchestrate=team,
            timeout=timeout,
            progress=say,
        )  # fmt: skip
    )
    json_path, md_path = save_result(result, out_dir)
    console.print(Text(to_markdown(result)))
    console.print(f"Saved: {escape(str(json_path))}")
    if summarize(result.records)["pass_rate"] < 1.0:
        console.print("Failed runs list the checks that failed in the saved JSON file.")


# ---------------------------------------------------------------- context glass and time travel
def _find_manifest(workspace: Path, ref: str, step: int | None) -> tuple[str, ContextManifest, int]:
    path, events = _session_events(workspace, ref)
    steps = [e for e in events if e.get("type") == "step"]
    if not steps:
        raise cli._fail("that session has no steps yet")
    chosen = next((e for e in steps if e["step_id"] == step), None) if step else steps[-1]
    if chosen is None:
        raise cli._fail(f"no step {step} in that session (steps 1 to {last_step(events)})")
    if not chosen.get("manifest_ref"):
        raise cli._fail("no saved prompt for that step (it ended before calling the model)")
    manifest_path = workspace.resolve() / ".pablo" / "sessions" / chosen["manifest_ref"]
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return path.stem, ContextManifest.from_dict(data), int(chosen["step_id"])


@app.command()
def context_glass(
    run: str = typer.Argument("last", help="'last' or a run id (see: pablo sessions)."),
    step: int | None = typer.Option(None, "--step", "-s", help="Which step (default: the last)."),
    text: bool = typer.Option(False, "--text", help="Also print the full text of every item."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Show exactly what the model saw at a step, and why each piece was included."""
    run_id, manifest, _ = _find_manifest(workspace, run, step)
    console.print(f"Session {escape(run_id)}")
    render_manifest(console, manifest)
    if text:
        for i, item in enumerate(manifest.items, 1):
            console.print(Text(f"\n── {i}. {item.slot} ({item.tokens} tokens)", style="bold cyan"))
            console.print(Text(item.text))


app.registered_commands[-1].name = "context"


@app.command()
def rewind(
    step: int = typer.Option(..., "--step", "-s", help="Go back to just after this step."),
    run: str = typer.Argument("last", help="'last' or a run id."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Restore the files to just after a step of a past run."""
    _, events = _session_events(workspace, run)
    ref = snapshot_for_step(events, step)
    snaps = SnapshotStore(workspace.resolve())
    if ref is None or not snaps.available:
        raise cli._fail(
            "no snapshot for that step (git is needed, and the run must have changed files)"
        )
    if not snaps.restore(ref):
        raise cli._fail(f"restore failed: {snaps.last_error[:200]}")
    console.print(f"Files restored to just after step {step}.")
    console.print(
        f'To continue from here with another model:  pablo fork "..." --step {step} --model <name>'
    )


@app.command()
def fork(
    task: str = typer.Argument(
        "Continue the task from where you left off.", help="What to do next."
    ),
    step: int = typer.Option(..., "--step", "-s", help="Fork from just after this step."),
    source: str = typer.Option("last", "--from", help="'last' or a run id to fork."),
    restore: bool = typer.Option(True, "--restore/--no-restore", help="Also restore the files."),
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    protocol: str | None = ProtocolOpt,
    mode: Mode = ModeOpt,
    max_steps: int = StepsOpt,
    interactive: bool | None = InteractiveOpt,
    snapshots: bool = SnapshotsOpt,
) -> None:
    """Continue a past run from a step, optionally with a different model."""
    path, events = _session_events(workspace, source)
    meta = next((e for e in events if e.get("type") == "meta"), {})
    if not (model or profile):
        model, endpoint = meta.get("model"), endpoint or meta.get("endpoint")
    forked = fork_transcript(
        workspace.resolve() / ".pablo", events, path.stem, step, note=task[:200]
    )
    if restore:
        ref = snapshot_for_step(events, step)
        snaps = SnapshotStore(workspace.resolve())
        if ref and snaps.available and snaps.restore(ref):
            console.print(f"Files restored to just after step {step}.")
        else:
            console.print("[yellow]No snapshot restored: files were left as they are.[/yellow]")
    session = build_session(
        workspace=workspace, model=model, endpoint=endpoint, profile=profile,
        profiles_file=profiles_file, context=context, mode=mode, max_steps=max_steps,
        interactive=interactive, snapshots=snapshots, resume=forked.run_id, protocol=protocol,
        store=None,
    )  # fmt: skip
    console.print(
        f"Forked {escape(path.stem)} at step {step} into {escape(forked.run_id)}"
        f" using {escape(session.profile.name)}."
    )
    result = run_blocking(session.run_task(task))
    if result.status != "finished":
        raise typer.Exit(code=1)


@app.command("diff-run")
def diff_run_command(
    a: str = typer.Argument(..., help="First run id."),
    b: str = typer.Argument(..., help="Second run id."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Compare two runs step by step and show where they first differ."""
    _, events_a = _session_events(workspace, a)
    _, events_b = _session_events(workspace, b)
    rows, first = diff_runs(events_a, events_b)
    table = Table("step", "run A", "run B", "")
    for r in rows:
        table.add_row(
            Text(str(r.index)), Text(r.a[:48]), Text(r.b[:48]), Text("=" if r.same else "≠")
        )
    console.print(table)
    console.print(
        "The runs are identical." if first is None else f"The runs first differ at step {first}."
    )


@app.command()
def audit(workspace: Path = WorkspaceOpt) -> None:
    """Re-run the checks behind every proof receipt to see if the proof still holds."""
    root = workspace.resolve()
    rows = asyncio.run(run_audit(root / ".pablo", ToolContext.create(root)))
    if not rows:
        console.print("no receipts yet: they are written by `pablo run --team`")
        return
    table = Table("receipt", "status", "detail")
    bad = False
    for r in rows:
        style = {"ok": "green", "regressed": "red", "files-missing": "red"}.get(r.status, "yellow")
        table.add_row(Text(r.receipt), Text(r.status, style=style), Text(r.detail))
        bad = bad or r.status in ("regressed", "files-missing")
    console.print(table)
    if bad:
        raise typer.Exit(code=1)
