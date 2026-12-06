from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from pablo.evals.report import compare_markdown, save_result, summarize, to_markdown
from pablo.evals.runner import (
    RunRecord,
    SuiteResult,
    run_ablation,
    run_once,
    run_suite,
    standard_ablations,
)
from pablo.evals.tasks import TIERS, EvalTask, apply_solution, load_tasks, materialize, run_checks
from pablo.harness import HarnessOptions
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response

TASKS = load_tasks()
BY_ID = {t.id: t for t in TASKS}
PROFILE = ModelProfile("fake-eval", "http://x/v1", "m", context_window=8192)


def finish(summary: str = "done") -> object:
    return tool_response("finish", {"summary": summary}, "f")


# ---------- the task suite itself ----------
def test_suite_shape() -> None:
    assert len(TASKS) >= 15 and len({t.id for t in TASKS}) == len(TASKS)
    assert {t.tier for t in TASKS} == set(TIERS)
    assert all(t.checks and t.solution and t.goal.strip() for t in TASKS)
    assert [t.tier for t in TASKS] == sorted((t.tier for t in TASKS), key=TIERS.index)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_every_task_fails_at_the_start_and_passes_with_its_reference_solution(
    task: EvalTask, tmp_path: Path
) -> None:
    start = tmp_path / "start"
    materialize(task, start)
    before = run_checks(task, start)
    assert not all(ok for _, ok, _ in before), "the task is already solved at the start"
    solved = tmp_path / "solved"
    materialize(task, solved)
    apply_solution(task, solved)
    failures = [(c.label(), why) for c, ok, why in run_checks(task, solved) if not ok]
    assert failures == [], failures


def test_checks_reject_near_misses(tmp_path: Path) -> None:
    task = BY_ID["fix_failing_test"]
    wrong = tmp_path / "w"
    materialize(task, wrong)
    (wrong / "test_calc.py").write_text(
        "print('i deleted the test')\n"
    )  # cheating changes the test
    (wrong / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    assert not all(ok for _, ok, _ in run_checks(task, wrong))
    extract = BY_ID["extract_constant"]
    half = tmp_path / "h"
    materialize(extract, half)
    (half / "shop.py").write_text(
        "TAX_RATE = 0.07\n\n\ndef price_with_tax(p):\n    return p * (1 + 0.07)\n\n\n"
        "def tax_only(p):\n    return p * 0.07\n\n\n"
        "print(round(price_with_tax(100), 2), round(tax_only(100), 2))\n"
    )
    assert not all(ok for _, ok, _ in run_checks(extract, half))  # constant defined but not used


def test_load_tasks_from_a_custom_folder(tmp_path: Path) -> None:
    (tmp_path / "x.toml").write_text(
        'id = "x"\ntier = "easy"\ngoal = "g"\n[[checks]]\ntype = "file_exists"\npath = "a"\n'
        '[[solution]]\nop = "write"\npath = "a"\ncontent = "1"\n'
    )
    assert [t.id for t in load_tasks(tmp_path)] == ["x"]


# ---------- running tasks ----------
def factory(*scripts: list[Step]):  # type: ignore[no-untyped-def]
    clients: list[FakeModelClient] = []

    def make(profile: ModelProfile) -> FakeModelClient:
        script = scripts[min(len(clients), len(scripts) - 1)]
        client = FakeModelClient(list(script), profile)
        clients.append(client)
        return client

    return make


GREETING_OK: list[Step] = [
    tool_response("write_file", {"path": "greeting.txt", "content": "Hello, Pablo!\n"}, "w"),
    finish(),  # type: ignore[list-item]
]


async def test_passing_run_is_graded_by_outcome() -> None:
    rec = await run_once(BY_ID["create_greeting"], factory(GREETING_OK), PROFILE, HarnessOptions())
    assert rec.passed and rec.status == "finished" and rec.steps == 2 and rec.failed_checks == []
    assert rec.tokens > 0 and rec.seconds >= 0


async def test_model_claiming_success_without_doing_the_work_fails() -> None:
    liar: list[Step] = [finish("all done, the file is created")]  # type: ignore[list-item]
    rec = await run_once(BY_ID["create_greeting"], factory(liar), PROFILE, HarnessOptions())
    assert rec.status == "finished" and not rec.passed
    assert "greeting.txt" in rec.failed_checks[0]


async def test_wrong_content_lists_the_failed_check() -> None:
    wrong: list[Step] = [
        tool_response("write_file", {"path": "greeting.txt", "content": "hello pablo"}, "w"),
        finish(),  # type: ignore[list-item]
    ]
    rec = await run_once(BY_ID["create_greeting"], factory(wrong), PROFILE, HarnessOptions())
    assert not rec.passed and "got 'hello pablo'" in rec.failed_checks[0]


async def test_commands_and_repairs_are_counted() -> None:
    bad_then_good: list[Step] = [
        tool_response("nope_tool", {}, "x"),
        tool_response("run_command", {"command": "echo hi"}, "c1"),
        *GREETING_OK,
    ]
    rec = await run_once(
        BY_ID["create_greeting"], factory(bad_then_good), PROFILE, HarnessOptions()
    )
    assert rec.passed and rec.repairs == 1 and rec.steps == 3


async def test_errors_and_timeouts_are_results_not_crashes() -> None:
    def explode(messages: object) -> object:
        raise RuntimeError("server on fire")

    rec = await run_once(BY_ID["create_greeting"], factory([explode]), PROFILE, HarnessOptions())  # type: ignore[list-item]
    assert rec.status == "error" and "server on fire" in rec.summary and not rec.passed

    class Slow(FakeModelClient):
        async def complete(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            await asyncio.sleep(5)
            return await super().complete(*args, **kwargs)

    rec = await run_once(
        BY_ID["create_greeting"],
        lambda p: Slow(list(GREETING_OK), p),
        PROFILE,
        HarnessOptions(),
        timeout=0.05,
    )
    assert rec.status == "timeout" and not rec.passed


async def test_a_timeout_is_never_a_pass_even_if_the_files_are_right() -> None:
    class StallsAfterWriting(FakeModelClient):
        answered = 0

        async def complete(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.answered += 1
            if self.answered > 1:  # the file is already written; it never says it is done
                await asyncio.sleep(5)
            return await super().complete(*args, **kwargs)

    rec = await run_once(
        BY_ID["create_greeting"],
        lambda p: StallsAfterWriting(list(GREETING_OK), p),
        PROFILE,
        HarnessOptions(),
        timeout=0.5,
    )
    assert rec.status == "timeout" and not rec.passed
    assert rec.failed_checks == ["timeout: the run did not finish in time"]


async def test_each_run_gets_a_fresh_folder() -> None:
    first = await run_once(
        BY_ID["create_greeting"], factory(GREETING_OK), PROFILE, HarnessOptions()
    )
    liar = await run_once(BY_ID["create_greeting"], factory([finish()]), PROFILE, HarnessOptions())  # type: ignore[list-item]
    assert first.passed and not liar.passed  # nothing leaked from the first run into the second


async def test_team_mode_runs_through_the_orchestrator() -> None:
    script: list[Step] = [text_response("not a plan"), *GREETING_OK]
    rec = await run_once(
        BY_ID["create_greeting"], factory(script), PROFILE, HarnessOptions(), orchestrate=True
    )
    assert rec.passed and rec.status == "finished"


async def test_suite_aggregates_runs_and_reports(tmp_path: Path) -> None:
    ok, bad = GREETING_OK, [finish()]  # type: ignore[list-item]
    scripts = [ok, ok, bad, ok]  # run 1: greeting passes; run 2: greeting fails ... per call order
    tasks = [BY_ID["create_greeting"]]
    messages: list[str] = []
    result = await run_suite(tasks, factory(*scripts), PROFILE, runs=3, progress=messages.append)
    assert len(result.records) == 3 and len(messages) == 3 and "PASS" in messages[0]
    s = summarize(result.records)
    assert s["runs"] == 3 and s["pass_rate"] == round(2 / 3, 3) and s["spread"] > 0
    assert s["tasks"]["create_greeting"]["passes"] == 2 and s["by_tier"] == {
        "easy": round(2 / 3, 3)
    }
    md = to_markdown(result)
    assert "67%" in md and "create_greeting" in md and "2/3" in md
    json_path, md_path = save_result(result, tmp_path / "out")
    saved = json.loads(json_path.read_text())
    assert saved["summary"]["runs"] == 3 and len(saved["records"]) == 3 and md_path.exists()
    assert json_path.name.endswith("fake-eval.json")


async def test_ablation_compares_configurations() -> None:
    tasks = [BY_ID["create_greeting"]]
    configs = standard_ablations(HarnessOptions())
    assert [c[0] for c in configs] == [
        "full harness", "no context builder", "no repair loop", "no notes or repo map"
    ]  # fmt: skip
    assert configs[1][1].context_builder is False and configs[2][1].repair is False
    results = await run_ablation(tasks, factory(GREETING_OK), PROFILE, configs[:3], runs=1)
    table = compare_markdown(results)
    assert "full harness | 100% | baseline" in table and "no repair loop" in table
    assert table.count("\n") == 5


def test_empty_and_odd_summaries() -> None:
    assert summarize([])["pass_rate"] == 0.0
    rec = RunRecord("t", "easy", 1, True, "finished", 1, 10, 0.1, 0, "")
    assert summarize([rec])["spread"] == 0.0
    result = SuiteResult("m/odd:name", {}, [rec], "2026-01-01T00:00:00")
    assert "Eval results" in to_markdown(result)
