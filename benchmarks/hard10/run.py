"""hard10: the same 4B model with and without Pablo's harness, on 10 harder coding tasks.

    .venv/bin/python benchmarks/hard10/run.py --model qwen3:4b-instruct
    .venv/bin/python benchmarks/hard10/run.py --report-only benchmarks/hard10/results/<run>

Configurations (everything else is identical: model, server, client, profile, goal text,
starting files, hidden grader, time limit, a fresh folder per run):
  A  raw    one request, no tools: the goal and every starting file in, full file contents out
            (Pablo's existing "LLM only" eval path, HarnessOptions(tools=False)).
  B  pablo  Pablo's single-agent harness with its defaults (HarnessOptions()).

Only existing Pablo functions are used (load_tasks, run_once, run_checks, score_output). To
record test counts, the grader is wrapped here so that after each run it also runs the task's
visible unittest suite once more; the pass/fail grading itself is unchanged.
Every run is appended to runs.jsonl as soon as it ends; report.md is generated from that file.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import pablo
import pablo.evals.runner as eval_runner
from pablo.agents.progress import score_output
from pablo.cli import make_client
from pablo.config import resolve_profile
from pablo.evals.tasks import Check, EvalTask, load_tasks, run_checks
from pablo.harness import HarnessOptions
from pablo.models.base import Message, ModelProfile
from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv
from pablo.safety.env import build_child_env
from pablo.safety.permissions import Mode

HERE = Path(__file__).resolve().parent
CONFIGS: dict[str, tuple[str, HarnessOptions]] = {
    "raw": ("A: raw 4B (one reply, no tools)", HarnessOptions(mode=Mode.AUTO_EDIT, tools=False)),
    "pablo": ("B: 4B + Pablo harness", HarnessOptions(mode=Mode.AUTO_EDIT)),
    # added after the baseline: B with verify first (runtime/verify.py), `pablo run --verify`
    "verify": (
        "C: 4B + Pablo, verify first",
        HarnessOptions(mode=Mode.AUTO_EDIT, auto_check=True, failures_first=True, draft_first=True),
    ),
}

# ------------------------------------------------------------------ grading with test counts
_original_run_checks = run_checks
_last: dict[str, Any] = {}


def _recording_run_checks(task: EvalTask, workspace: Path) -> list[tuple[Check, bool, str]]:
    graded = _original_run_checks(task, workspace)
    proc = run_argv(
        [sys.executable, "-m", "unittest", "-q"], cwd=workspace, env=build_child_env(), timeout=60
    )
    out = decode_output(proc.stdout) + decode_output(proc.stderr)
    score = score_output(proc.exit_code, out)
    total = score.passed - score.neg_failed - score.neg_errors
    _last["tests_passed"], _last["tests_total"] = score.passed, total
    _last["checks"] = [{"check": c.label(), "ok": ok, "why": why[:300]} for c, ok, why in graded]
    return graded


setattr(eval_runner, "run_checks", _recording_run_checks)  # noqa: B010


def category(rec: dict[str, Any]) -> str:
    """One short reason a run failed."""
    if rec["passed"]:
        return "passed"
    status = rec["status"]
    if status == "timeout":
        return "timeout"
    if status == "error":
        summary = rec["summary"]
        if "JSON" in summary:
            return "reply was not usable JSON"
        return "error: " + str(summary).split(":")[0][:40]
    failed = [c["check"] for c in rec.get("checks", []) if not c["ok"]]
    guard = [c for c in failed if c.startswith("file_contains")]
    if guard:
        return "edited the tests or data"
    visible = any("unittest" in c for c in failed)
    hidden = any(c.startswith("command: -c") or "cli.py" in c for c in failed)
    if status in ("budget", "stuck"):
        return f"stopped ({status}), tests fail" if visible else f"stopped ({status})"
    if visible:
        return "visible tests fail"
    if hidden:
        return "visible tests pass, hidden checks fail"
    return "other check failed"


# ------------------------------------------------------------------ environment
def environment(profile: ModelProfile) -> dict[str, Any]:
    env: dict[str, Any] = {
        "pablo_version": pablo.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "profile": {
            "model": profile.model,
            "endpoint": profile.endpoint,
            "context_window": profile.context_window,
            "temperature": profile.temperature,
            "max_output_tokens": profile.max_output_tokens,
            "tool_protocol": profile.tool_protocol,
        },
    }
    if sys.platform == "darwin":
        for key in ("hw.model", "hw.memsize"):
            with contextlib.suppress(OSError):
                env[key] = subprocess.run(
                    ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
                ).stdout.strip()
    base = profile.endpoint.rstrip("/").removesuffix("/v1")
    try:
        with httpx.Client(timeout=5) as http:
            env["ollama_version"] = http.get(f"{base}/api/version").json().get("version")
            tags = http.get(f"{base}/api/tags").json().get("models", [])
            match = [m for m in tags if m.get("name") == profile.model]
            if match:
                env["model_digest"] = match[0].get("digest")
                env["model_size_bytes"] = match[0].get("size")
                env["model_details"] = match[0].get("details")
    except (httpx.HTTPError, ValueError):
        env["ollama_version"] = "unknown (not an Ollama server?)"
    return env


# ------------------------------------------------------------------ running
async def warm_up(profile: ModelProfile) -> float:
    """Load the model once so the first counted run does not pay for it. Not recorded."""
    client = make_client(profile)
    started = time.monotonic()
    try:
        await client.complete([Message("user", "Reply with the single word OK.")])
    finally:
        aclose = getattr(client, "aclose", None)
        if aclose is not None:
            await aclose()
    return time.monotonic() - started


async def run_all(
    tasks: list[EvalTask],
    profile: ModelProfile,
    runs: int,
    timeout: float,
    out: Path,
    keys: list[str],
) -> None:
    log = out / "runs.jsonl"
    done = set()
    if log.exists():  # resume: skip what was already recorded
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["config"], r["run"]))
    print(f"warm-up: {await warm_up(profile):.1f}s (not counted)", flush=True)
    total = len(tasks) * runs * len(keys)
    count = len(done)
    for task in tasks:
        for run in range(1, runs + 1):
            # alternate which setup goes first, so a slower machine later on hits both alike
            order = keys if run % 2 else list(reversed(keys))
            for key in order:
                if (task.id, key, run) in done:
                    continue
                _last.clear()
                opts = CONFIGS[key][1]
                rec = await eval_runner.run_once(
                    task, make_client, profile, opts, run_index=run, timeout=timeout
                )
                row = {
                    "config": key, **asdict(rec), "tests_passed": _last.get("tests_passed"),
                    "tests_total": _last.get("tests_total"), "checks": _last.get("checks", []),
                    "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }  # fmt: skip
                row["category"] = category(row)
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                count += 1
                tests = f"{row['tests_passed']}/{row['tests_total']} tests"
                verdict = "PASS" if rec.passed else f"fail ({row['category']})"
                print(
                    f"[{count}/{total}] {task.id} run {run} {key}: {verdict}, {tests}, "
                    f"{rec.seconds:.0f}s, {rec.tokens} tokens",
                    flush=True,
                )


# ------------------------------------------------------------------ report
def _exact_two_sided(b: int, c: int) -> float:
    """McNemar's exact test on paired runs (b: only B passed, c: only A passed)."""
    n = b + c
    if n == 0:
        return 1.0
    tail: float = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _median(values: list[float]) -> str:
    return f"{statistics.median(values):.0f}" if values else "-"


def write_report(out: Path) -> Path:
    rows = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()]
    meta = json.loads((out / "meta.json").read_text())
    tasks = list(dict.fromkeys(r["task_id"] for r in rows))
    tiers = {r["task_id"]: r["tier"] for r in rows}
    by = {(r["task_id"], r["config"], r["run"]): r for r in rows}
    keys = [k for k in CONFIGS if any(r["config"] == k for r in rows)]

    def sel(key: str, task: str | None = None) -> list[dict[str, Any]]:
        return [r for r in rows if r["config"] == key and (task is None or r["task_id"] == task)]

    lines = [
        "# hard10 benchmark: raw 4B vs 4B + Pablo",
        "",
        f"Started {meta['started']}. Runs per task: {meta['runs']}. "
        f"Time limit per run: {meta['timeout']:.0f}s. Recorded runs: {len(rows)}.",
        "",
        "Numbers are generated from `runs.jsonl` by `benchmarks/hard10/run.py`. Nothing was "
        "typed by hand.",
        "",
        "## Setups",
        "",
        "| | what runs |",
        "| --- | --- |",
        "| A: raw | One request, no tools: the goal and every starting file in, full new file "
        "contents out, applied as given. It cannot run anything. |",
        "| B: Pablo | Pablo's single-agent harness with its defaults (tools, context builder, "
        "repair, notes, repo map), auto-edit mode, the task's step limit. |",
        "| C: verify first | B plus `auto_check`, `failures_first` and `draft_first` "
        "(`pablo run --verify`): it finds and runs the visible tests, shows their failures "
        "first, tries a one-reply draft scored in a copy, and accepts finish only when the tests "
        "pass. Added after the A/B baseline. |",
        "",
        "Identical for both: model, Ollama server and settings, client and profile, goal text, "
        "starting files, hidden grader, time limit, a fresh folder for every run. A run passes "
        "only if every check passes: the visible unittest suite (with its test count), hidden "
        "assertions neither setup sees, and checks that the tests were not edited.",
        "",
        "## Summary",
        "",
        "| | " + " | ".join(CONFIGS[k][0] for k in keys) + " |",
        "| --- | " + " | ".join("---" for _ in keys) + " |",
    ]

    def row(label: str, fn: Any) -> None:
        lines.append(f"| {label} | " + " | ".join(str(fn(k)) for k in keys) + " |")

    def rate(k: str) -> str:
        rs = sel(k)
        n = sum(r["passed"] for r in rs)
        return f"{n}/{len(rs)} ({100 * n / len(rs):.0f}%)" if rs else "-"

    def solved(k: str, need: int) -> str:
        hits = sum(1 for t in tasks if sum(r["passed"] for r in sel(k, t)) >= need)
        return f"{hits}/{len(tasks)}"

    def tests(k: str) -> str:
        rs = [r for r in sel(k) if r["tests_total"]]
        p = sum(r["tests_passed"] or 0 for r in rs)
        t = sum(r["tests_total"] or 0 for r in rs)
        return f"{p}/{t} ({100 * p / t:.0f}%)" if t else "-"

    row("runs passed", rate)
    row("tasks passed at least once", lambda k: solved(k, 1))
    row(f"tasks passed in all {meta['runs']} runs", lambda k: solved(k, meta["runs"]))
    row("visible unit tests passing (all runs)", tests)
    row("median seconds per run", lambda k: _median([r["seconds"] for r in sel(k)]))
    row("total minutes", lambda k: f"{sum(r['seconds'] for r in sel(k)) / 60:.1f}")
    row("mean tokens per run", lambda k: f"{statistics.mean(r['tokens'] for r in sel(k)):.0f}")
    row("mean steps per run", lambda k: f"{statistics.mean(r['steps'] for r in sel(k)):.1f}")

    lines.append("")
    for first, second in [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]:
        pairs = [
            (by[(t, first, n)], by[(t, second, n)])
            for t in tasks
            for n in range(1, meta["runs"] + 1)
            if (t, first, n) in by and (t, second, n) in by
        ]
        only_2 = sum(1 for a, b in pairs if b["passed"] and not a["passed"])
        only_1 = sum(1 for a, b in pairs if a["passed"] and not b["passed"])
        lines.append(
            f"- {first} vs {second}, paired runs (same task, same run number): {len(pairs)}. "
            f"Only {second} passed: {only_2}. Only {first} passed: {only_1}. Exact McNemar "
            f"test, two-sided p = {_exact_two_sided(only_2, only_1):.4f}."
        )
    letters = {k: CONFIGS[k][0].split(":")[0] for k in keys}
    head = [f"{letters[k]} passed" for k in keys] + [f"{letters[k]} tests" for k in keys]
    head += [f"{letters[k]} median s" for k in keys]
    lines += [
        "",
        "## Per task",
        "",
        "| task | tier | " + " | ".join(head) + " |",
        "| --- | --- | " + " | ".join("---" for _ in head) + " |",
    ]
    for t in tasks:
        cells = [t, tiers[t]]
        for k in keys:
            rs = sel(k, t)
            cells.append(f"{sum(r['passed'] for r in rs)}/{len(rs)}")
        for k in keys:
            rs = [r for r in sel(k, t) if r["tests_total"]]
            p = sum(r["tests_passed"] or 0 for r in rs)
            n = sum(r["tests_total"] or 0 for r in rs)
            cells.append(f"{p}/{n}" if n else "-")
        for k in keys:
            cells.append(_median([r["seconds"] for r in sel(k, t)]))
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Why runs failed",
        "",
        "| reason | " + " | ".join(letters[k] for k in keys) + " |",
        "| --- | " + " | ".join("---" for _ in keys) + " |",
    ]
    counts = {k: Counter(r["category"] for r in sel(k) if not r["passed"]) for k in keys}
    for reason in sorted(set().union(*counts.values())):
        lines.append(f"| {reason} | " + " | ".join(str(counts[k][reason]) for k in keys) + " |")

    env = meta["environment"]
    lines += [
        "",
        "## Environment",
        "",
        "```",
        json.dumps(env, indent=2),
        "```",
        "",
        "## Caveats",
        "",
        f"- {meta['runs']} runs per task at temperature {env['profile']['temperature']}; the "
        "model is not seeded, so results vary between runs. Small differences are noise; see the "
        "paired test above.",
        "- A sees every starting file in its one request (it cannot read files); B must find and "
        "read them with tools. B can run the visible tests itself; A cannot run anything. That "
        "is the harness being measured.",
        "- One machine, one model, 10 tasks written for this benchmark. Not a general ranking.",
        "",
        "## Every run",
        "",
        "| task | setup | run | result | status | tests | s | tokens | steps | failure |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        bad = "; ".join(c["check"] for c in r.get("checks", []) if not c["ok"])
        lines.append(
            f"| {r['task_id']} | {r['config']} | {r['run']} | "
            f"{'pass' if r['passed'] else 'fail'} | {r['status']} | "
            f"{r['tests_passed']}/{r['tests_total']} | {r['seconds']:.0f} | {r['tokens']} | "
            f"{r['steps']} | {bad.replace('|', '/')[:120]} |"
        )
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ command line
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--endpoint", default="http://localhost:11434/v1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--tasks", help="comma-separated task ids (default: all 10)")
    parser.add_argument("--out", type=Path, help="results folder (default: results/<time>)")
    parser.add_argument("--report-only", type=Path, help="only regenerate report.md")
    parser.add_argument(
        "--configs", default="raw,pablo", help=f"which setups to run ({', '.join(CONFIGS)})"
    )
    args = parser.parse_args()
    if args.report_only:
        print(write_report(args.report_only))
        return 0
    tasks = load_tasks(HERE / "tasks")
    if args.tasks:
        wanted = {x.strip() for x in args.tasks.split(",")}
        tasks = [t for t in tasks if t.id in wanted]
    profile = resolve_profile(
        workspace=Path.cwd(), profile=None, profiles_file=None, model=args.model,
        endpoint=args.endpoint,
    )  # fmt: skip
    out = args.out or HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if not meta_path.exists():
        meta = {
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "runs": args.runs, "timeout": args.timeout, "tasks": [t.id for t in tasks],
            "configs": {k: v[0] for k, v in CONFIGS.items()},
            "options": {k: asdict(v[1]) for k, v in CONFIGS.items()},
            "environment": environment(profile),
        }  # fmt: skip
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"results: {out}", flush=True)
    keys = [k.strip() for k in args.configs.split(",") if k.strip()]
    unknown = [k for k in keys if k not in CONFIGS]
    if unknown:
        parser.error(f"unknown setups: {', '.join(unknown)}")
    asyncio.run(run_all(tasks, profile, args.runs, args.timeout, out, keys))
    print(write_report(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
