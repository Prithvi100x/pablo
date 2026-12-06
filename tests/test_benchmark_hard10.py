"""The hard10 benchmark (benchmarks/hard10) is fair: every task fails as given, passes with its
reference solution, and rejects near misses (a partial fix, an edited test, a kept alias)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pablo.evals.tasks import EvalTask, apply_solution, load_tasks, materialize, run_checks

FOLDER = Path(__file__).resolve().parent.parent / "benchmarks" / "hard10" / "tasks"
TASKS = load_tasks(FOLDER)
BY_ID = {t.id: t for t in TASKS}


def passes(task: EvalTask, folder: Path) -> bool:
    return all(ok for _, ok, _ in run_checks(task, folder))


def solved(task: EvalTask, folder: Path) -> Path:
    materialize(task, folder)
    apply_solution(task, folder)
    return folder


def test_ten_tasks_with_hidden_checks() -> None:
    assert len(TASKS) == 10 and len(BY_ID) == 10
    for task in TASKS:
        commands = [c for c in task.checks if c.type == "command"]
        assert any(c.stdout_contains == "hidden ok" for c in commands), task.id
        assert any(c.stdout_contains.startswith("Ran ") for c in commands), task.id
        assert "unittest" in task.goal and task.solution


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_fails_as_given_and_passes_with_the_reference(task: EvalTask, tmp_path: Path) -> None:
    start = tmp_path / "start"
    materialize(task, start)
    assert not passes(task, start)
    assert passes(task, solved(task, tmp_path / "solved"))


def test_a_partial_fix_fails(tmp_path: Path) -> None:
    task = BY_ID["cart_three_bugs"]
    folder = tmp_path / "w"
    materialize(task, folder)
    apply_solution(EvalTask(**{**task.__dict__, "solution": task.solution[:2]}), folder)
    assert not passes(task, folder)  # the letter-case bug is still there


def test_keeping_an_alias_fails(tmp_path: Path) -> None:
    task = BY_ID["rename_across_files"]
    folder = solved(task, tmp_path / "w")
    shapes = folder / "geometry" / "shapes.py"
    shapes.write_text(shapes.read_text() + "\ncalc_area = rectangle_area\n")
    assert not passes(task, folder)


def test_deleting_a_test_fails(tmp_path: Path) -> None:
    task = BY_ID["intervals_calendar"]
    folder = solved(task, tmp_path / "w")
    test = folder / "test_calendar.py"
    test.write_text(test.read_text().replace("def test_empty_day", "def _skipped_empty_day"))
    assert not passes(task, folder)


def test_only_visible_tests_is_not_enough(tmp_path: Path) -> None:
    """Hard-coding the visible examples passes the visible tests but not the hidden checks."""
    task = BY_ID["parse_duration"]
    folder = solved(task, tmp_path / "w")
    (folder / "duration.py").write_text(
        "KNOWN = {'1h30m': 5400, '45s': 45, '2h5s': 7205, '0s': 0, '1h2m3s': 3723}\n"
        "def parse_duration(text):\n"
        "    key = text.strip().lower()\n"
        "    if key not in KNOWN:\n"
        "        raise ValueError(text)\n"
        "    return KNOWN[key]\n"
        "def format_duration(seconds):\n"
        "    if seconds < 0:\n"
        "        raise ValueError(seconds)\n"
        "    return {3725: '1h2m5s', 3600: '1h', 65: '1m5s', 0: '0s'}[seconds]\n"
    )
    results = {c.stdout_contains: ok for c, ok, _ in run_checks(task, folder)}
    assert results["Ran 5 tests"] and not results["hidden ok"]
