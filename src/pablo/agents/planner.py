"""Planner: turn a goal into a few small subtasks. Always returns a usable plan, because a small
model often produces an unusable one; the fallback is a single task for the whole goal."""

from __future__ import annotations

import json
import re
from typing import Any

from pablo.memory.ledger import LedgerTask, validate_plan
from pablo.models.base import Message, ModelClient, Usage
from pablo.runtime.toolcall import tolerant_json_loads

MAX_TASKS = 6
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "check": {"type": "string"},
                },
                "required": ["id", "title", "depends_on"],
            },
        }
    },
    "required": ["tasks"],
}
PLANNER_SYSTEM = (
    "You are the PLANNER. Split the goal into {n} or fewer small subtasks, in order.\n"
    "Each subtask must be doable in a few steps by one worker.\n"
    'Reply with only JSON: {{"tasks": [{{"id": "t1", "title": "...", "depends_on": [], '
    '"check": "<optional shell command that exits 0 when this subtask is done>"}}]}}\n'
    'Use "check" only for a command you are sure exists, such as the tests the user mentioned. '
    "Use depends_on for subtasks that need an earlier one finished first."
)


def _first_json_list(text: str) -> list[Any] | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
    return None


def parse_plan(
    text: str, done_ids: set[str], max_tasks: int = MAX_TASKS
) -> list[LedgerTask] | None:
    data = tolerant_json_loads(text)
    items = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = _first_json_list(text)
    if not isinstance(items, list):
        return None
    tasks: list[LedgerTask] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("title"), str):
            return None
        deps = item.get("depends_on", [])
        check = item.get("check")
        tasks.append(
            LedgerTask(
                id=str(item.get("id") or f"t{i + 1}"),
                title=item["title"].strip(),
                depends_on=[str(d) for d in deps] if isinstance(deps, list) else [],
                contract={"cmd": check.strip(), "expect_exit": 0, "trusted": False}
                if isinstance(check, str) and check.strip()
                else None,
            )
        )
    return None if validate_plan(tasks, done_ids, max_tasks) else tasks


def fallback_plan(goal: str, global_check: str | None) -> list[LedgerTask]:
    contract = {"cmd": global_check, "expect_exit": 0, "trusted": True} if global_check else None
    return [LedgerTask("t1", goal.strip()[:200], contract=contract)]


async def make_plan(
    client: ModelClient,
    goal: str,
    repo_text: str,
    *,
    done: list[LedgerTask] | None = None,
    failure_note: str = "",
    global_check: str | None = None,
    id_prefix: str = "",
) -> tuple[list[LedgerTask], bool, Usage]:
    """Returns (tasks, used_fallback, usage)."""
    done = done or []
    prompt = f"GOAL: {goal}\n"
    if repo_text:
        prompt += f"\nPROJECT FILES:\n{repo_text[:2500]}\n"
    if done:
        prompt += "\nALREADY DONE:\n" + "\n".join(f"- {t.id}: {t.title}" for t in done) + "\n"
    if failure_note:
        prompt += f"\nA PREVIOUS ATTEMPT FAILED:\n{failure_note[:800]}\n"
        prompt += "Plan the remaining work differently.\n"
    messages = [Message("system", PLANNER_SYSTEM.format(n=MAX_TASKS)), Message("user", prompt)]
    usage = Usage(0, 0)
    tasks: list[LedgerTask] | None = None
    try:
        resp = await client.complete(messages, json_schema=PLAN_SCHEMA)
        usage = resp.usage
        tasks = parse_plan(resp.text, {t.id for t in done})
    except Exception:  # a model error must not stop the whole run; fall back instead
        tasks = None
    if tasks is None:
        tasks = fallback_plan(goal, global_check)
        used_fallback = True
    else:
        used_fallback = False
    if id_prefix:  # keep ids unique when re-planning
        mapping = {t.id: f"{id_prefix}{t.id}" for t in tasks}
        for task in tasks:
            task.depends_on = [mapping.get(d, d) for d in task.depends_on]
            task.id = mapping[task.id]
    return tasks, used_fallback, usage
