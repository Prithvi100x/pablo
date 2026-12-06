"""Regression guard for sandboxed attempts: is a candidate better or worse than before?

The person's own `--check` (trusted) is run in every candidate's sandbox and once on the starting
copy. Its result is turned into a comparable score. pytest and unittest summaries give counts;
any other command still gives pass/fail by exit code. A candidate that scores lower than the start,
or whose changed Python files do not even compile, is never applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pablo.agents.sandbox import Change

_PYTEST = re.compile(r"(\d+) (passed|failed|errors?|xfailed|xpassed)\b")
_UNITTEST_RAN = re.compile(r"Ran (\d+) tests?")
_UNITTEST_BAD = re.compile(r"(failures|errors)=(\d+)")


@dataclass(frozen=True, order=True)
class Score:
    """Higher is better. Compared field by field: passing first, then fewer broken, then more ok."""

    ok: int  # 1 when the command exited 0
    neg_errors: int  # minus collection/import errors (a broken file is worse than a failing test)
    neg_failed: int
    passed: int

    def describe(self) -> str:
        if self.neg_errors == self.neg_failed == self.passed == 0:
            return "passes" if self.ok else "fails"
        parts = [f"{self.passed} passed", f"{-self.neg_failed} failed"]
        if self.neg_errors:
            parts.append(f"{-self.neg_errors} errors")
        return ", ".join(parts)


def score_output(exit_code: int | None, output: str) -> Score:
    ok = 1 if exit_code == 0 else 0
    counts = {"passed": 0, "failed": 0, "error": 0}
    found = False
    for number, word in _PYTEST.findall(output):
        key = "error" if word.startswith("error") else word
        if key in counts:
            counts[key] = int(number)  # the last summary line wins
            found = True
    if not found and (ran := _UNITTEST_RAN.findall(output)):
        bad = {k: int(v) for k, v in _UNITTEST_BAD.findall(output)}
        counts["failed"], counts["error"] = bad.get("failures", 0), bad.get("errors", 0)
        counts["passed"] = max(0, int(ran[-1]) - counts["failed"] - counts["error"])
    return Score(ok, -counts["error"], -counts["failed"], counts["passed"])


def broken_python(changes: list[Change]) -> list[str]:
    """Changed .py files that do not compile (for example literal '\\n' written into code)."""
    broken = []
    for change in changes:
        if change.kind == "deleted" or not change.path.endswith(".py"):
            continue
        try:
            compile(change.content or b"", change.path, "exec")
        except (SyntaxError, ValueError):
            broken.append(change.path)
    return broken
