"""Turn eval records into numbers, tables and files."""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pablo.evals.runner import RunRecord, SuiteResult


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 1) if values else 0.0


def summarize(records: list[RunRecord]) -> dict[str, Any]:
    by_task: dict[str, list[RunRecord]] = {}
    for r in records:
        by_task.setdefault(r.task_id, []).append(r)
    tasks = {
        tid: {
            "tier": rs[0].tier,
            "runs": len(rs),
            "passes": sum(r.passed for r in rs),
            "mean_steps": _mean([r.steps for r in rs]),
            "mean_tokens": _mean([r.tokens for r in rs]),
            "mean_seconds": _mean([r.seconds for r in rs]),
        }
        for tid, rs in by_task.items()
    }
    by_run: dict[int, list[bool]] = {}
    for r in records:
        by_run.setdefault(r.run, []).append(r.passed)
    run_rates = [sum(v) / len(v) for v in by_run.values()]
    tiers = {}
    for tier in ("easy", "medium", "hard"):
        rs = [r for r in records if r.tier == tier]
        if rs:
            tiers[tier] = round(sum(r.passed for r in rs) / len(rs), 3)
    return {
        "runs": len(records),
        "pass_rate": round(sum(r.passed for r in records) / len(records), 3) if records else 0.0,
        "spread": round(statistics.pstdev(run_rates), 3) if len(run_rates) > 1 else 0.0,
        "mean_steps": _mean([r.steps for r in records]),
        "mean_tokens": _mean([r.tokens for r in records]),
        "mean_seconds": _mean([r.seconds for r in records]),
        "repairs": sum(r.repairs for r in records),
        "stuck": sum(r.status == "stuck" for r in records),
        "timeouts": sum(r.status == "timeout" for r in records),
        "errors": sum(r.status == "error" for r in records),
        "by_tier": tiers,
        "tasks": tasks,
    }


def to_markdown(result: SuiteResult) -> str:
    s = summarize(result.records)
    rows = "\n".join(
        f"| {tid} | {t['tier']} | {t['passes']}/{t['runs']} | {t['mean_steps']} "
        f"| {t['mean_tokens']:.0f} |"
        for tid, t in sorted(s["tasks"].items(), key=lambda kv: (kv[1]["tier"], kv[0]))
    )
    tiers = ", ".join(f"{k} {v:.0%}" for k, v in s["by_tier"].items())
    return (
        f"# Eval results: {result.model}\n\n"
        f"- Pass rate: **{s['pass_rate']:.0%}** over {s['runs']} runs "
        f"(spread between runs: ±{s['spread']:.0%})\n- By tier: {tiers}\n"
        f"- Mean steps {s['mean_steps']}, tokens {s['mean_tokens']:.0f}, "
        f"seconds {s['mean_seconds']}\n"
        f"- Format repairs: {s['repairs']}; stuck: {s['stuck']}; timeouts: {s['timeouts']}; "
        f"errors: {s['errors']}\n- Config: {json.dumps(result.config)}\n\n"
        f"| task | tier | passes | steps | tokens |\n| --- | --- | --- | --- | --- |\n{rows}\n"
    )


def compare_markdown(results: dict[str, SuiteResult]) -> str:
    """Side-by-side table for an ablation: what each feature is worth."""
    rows, base = [], None
    for name, result in results.items():
        s = summarize(result.records)
        base = base if base is not None else s["pass_rate"]
        delta = (
            f"{(s['pass_rate'] - base) * 100:+.0f} pts"
            if name != next(iter(results))
            else "baseline"
        )
        rows.append(
            f"| {name} | {s['pass_rate']:.0%} | {delta} | ±{s['spread']:.0%} | {s['mean_steps']} | "
            f"{s['mean_tokens']:.0f} | {s['repairs']} | {s['stuck']} |"
        )
    head = "| setup | pass rate | vs first | spread | steps | tokens | repairs | stuck |\n"
    return head + "| --- | --- | --- | --- | --- | --- | --- | --- |\n" + "\n".join(rows) + "\n"


def save_result(result: SuiteResult, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = re.sub(r"[^0-9]", "", result.started)[:14]
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.model)
    json_path = out_dir / f"{stamp}-{name}.json"
    md_path = out_dir / f"{stamp}-{name}.md"
    payload = {
        "model": result.model,
        "config": result.config,
        "started": result.started,
        "summary": summarize(result.records),
        "records": [asdict(r) for r in result.records],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(result), encoding="utf-8")
    return json_path, md_path
