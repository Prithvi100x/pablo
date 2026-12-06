"""Builds the prompt for every step from structured state, within a token budget.

The prompt is REBUILT each step, not appended to: stable system prompt first (so server-side
prefix caching works), then notes, a project map and a rolling summary, then the newest steps.
Tool calls are never separated from their results because history is kept in whole groups.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from pablo.context.repomap import RepoMap
from pablo.context.truncate import fit_tokens
from pablo.memory.notes import NotesStore
from pablo.models.base import Message, ModelProfile
from pablo.runtime.state import AgentState, Group

SHARES = {"task": 0.07, "notes": 0.10, "repo": 0.25, "recent": 0.25, "summary": 0.05}
RESERVE_SHARE = 0.10
OLD_RESULT_TOKENS = 300
MIN_CAP = 48
SAFETY = 0.95  # trimmed-text token counts are estimates
TASK_LIMIT_SHARE = 0.25  # a long request may use up to this share of the window


@dataclass
class ContextItem:
    slot: str  # system | tools | notes | repo | summary | task | recent
    text: str
    tokens: int
    reason: str  # why it is in the prompt; shown by Context Glass
    pinned: bool = False


@dataclass
class ContextManifest:
    step_id: int
    items: list[ContextItem]
    budget: dict[str, int]
    usable: int
    total_tokens: int
    dropped: list[dict[str, Any]] = field(default_factory=list)
    over_budget: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "items": [vars(i) for i in self.items],
            "budget": self.budget,
            "usable": self.usable,
            "total_tokens": self.total_tokens,
            "dropped": self.dropped,
            "over_budget": self.over_budget,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextManifest:
        items = [ContextItem(**i) for i in data["items"]]
        return cls(
            data["step_id"], items, data["budget"], data["usable"], data["total_tokens"],
            data.get("dropped", []), data.get("over_budget", False),
        )  # fmt: skip

    def by_slot(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for item in self.items:
            totals[item.slot] = totals.get(item.slot, 0) + item.tokens
        return totals


@dataclass
class _Plan:
    system_content: str
    items: list[ContextItem]
    kept: dict[int, Group]
    task_idx: int | None
    dropped: list[int]
    caps: dict[str, int]
    over_budget: bool


def is_observation(message: Message) -> bool:
    return message.role == "tool" or (
        message.role == "user" and message.content.startswith("Result of ")
    )


class ContextBuilder:
    def __init__(
        self,
        profile: ModelProfile,
        count: Callable[[str], int],
        system_prompt: str,
        tool_schemas: list[dict[str, Any]],
        *,
        notes: NotesStore | None = None,
        repo: RepoMap | None = None,
    ) -> None:
        self.profile = profile
        self.count = count
        self.system_prompt = system_prompt
        self.tool_schemas = tool_schemas
        self.tools_tokens = count(json.dumps(tool_schemas)) if tool_schemas else 0
        self.system_tokens = count(system_prompt)
        self.notes = notes
        self.repo = repo

    # ---- sizes ----
    def caps(self) -> dict[str, int]:
        usable = self.profile.usable_context
        avail = max(
            0, usable - int(usable * RESERVE_SHARE) - self.system_tokens - self.tools_tokens
        )
        avail = int(avail * SAFETY)
        total = sum(SHARES.values())
        return {k: max(MIN_CAP, int(avail * v / total)) for k, v in SHARES.items()}

    def _group_tokens(self, group: Group) -> int:
        total = 0
        for m in group:
            total += self.count(m.content) + 4
            for call in m.tool_calls:
                total += self.count(json.dumps(call.args)) + self.count(call.name) + 4
        return total

    def _mask(self, group: Group, max_result_tokens: int) -> Group:
        """Shorten tool results in a group (observation masking), keeping every message."""
        out = []
        for m in group:
            if is_observation(m):
                m = replace(m, content=fit_tokens(m.content, max_result_tokens, self.count))
            out.append(m)
        return out

    # ---- planning ----
    def _plan(self, state: AgentState) -> _Plan:
        count = self.count
        caps = self.caps()
        items: list[ContextItem] = [
            ContextItem(
                "system", self.system_prompt, self.system_tokens, "stable instructions (cacheable)"
            )
        ]
        if self.tools_tokens:
            items.append(
                ContextItem(
                    "tools",
                    f"({len(self.tool_schemas)} tool definitions)",
                    self.tools_tokens,
                    "tools the model may call",
                )  # fmt: skip
            )
        task_idx = state.task_index()
        task_group = state.history[task_idx] if task_idx is not None else []
        task_text = task_group[0].content if task_group else ""

        sections: list[str] = []
        notes_tokens = repo_tokens = summary_tokens = 0
        if self.notes is not None:
            notes = sorted(self.notes.all(), key=lambda n: not n.pinned)  # pinned first, stable
            lines = [f"- {n.text}" for n in notes]
            text = fit_tokens("\n".join(lines), caps["notes"], count, keep="head")
            if text:
                notes_tokens = count(text)
                sections.append("## NOTES (facts you saved)\n" + text)
                items.append(
                    ContextItem(
                        "notes",
                        text,
                        notes_tokens,
                        f"{len(lines)} saved notes, pinned first",
                        pinned=any(n.pinned for n in notes),
                    )  # fmt: skip
                )
        if self.repo is not None:
            text = self.repo.render(task_text, caps["repo"], count)
            if text:
                repo_tokens = count(text)
                sections.append("## PROJECT FILES (most relevant first)\n" + text)
                items.append(
                    ContextItem("repo", text, repo_tokens, "files ranked by match to the task")
                )
        if state.summary:
            text = fit_tokens(state.summary, caps["summary"], count, keep="tail")
            summary_tokens = count(text)
            sections.append("## EARLIER STEPS (summary)\n" + text)
            items.append(
                ContextItem(
                    "summary",
                    text,
                    summary_tokens,
                    f"{state.summarized_upto} older messages folded into a summary",
                )  # fmt: skip
            )
        system_content = "\n\n".join([self.system_prompt, *sections])

        # the current task is always sent (trimmed only if gigantic)
        task_tokens = 0
        kept: dict[int, Group] = {}
        if task_idx is not None:
            task_limit = max(caps["task"], int(self.profile.usable_context * TASK_LIMIT_SHARE))
            masked_task = [replace(task_group[0], content=fit_tokens(task_text, task_limit, count))]
            task_tokens = self._group_tokens(masked_task)
            kept[task_idx] = masked_task
            items.append(
                ContextItem("task", masked_task[0].content, task_tokens, "the current request")
            )

        # leftover budget from smaller slots goes to recent history
        # (a long task request borrows from the same pool, so the total never exceeds the budget)
        remaining = (
            caps["recent"]
            + (caps["notes"] - notes_tokens)
            + (caps["repo"] - repo_tokens)
            + (caps["summary"] - summary_tokens)
            + (caps["task"] - task_tokens)
        )
        remaining = max(0, remaining)
        candidates = [
            i for i in range(len(state.history) - 1, state.summarized_upto - 1, -1) if i != task_idx
        ]
        dropped: list[int] = []
        for pos, i in enumerate(candidates):
            limit = OLD_RESULT_TOKENS if pos >= 2 else max(120, remaining // 2)
            group = self._mask(state.history[i], limit)
            size = self._group_tokens(group)
            if size > remaining and not [k for k in kept if k != task_idx]:
                shrink = max(60, remaining // 3)  # the newest group must fit: shrink harder
                group = self._mask(state.history[i], shrink)
                size = self._group_tokens(group)
            if size > remaining:
                dropped.extend(candidates[pos:])
                break
            kept[i] = group
            remaining -= size
            items.append(
                ContextItem(
                    "recent",
                    "\n".join(m.content for m in group),
                    size,
                    f"step {state.steps[i]}" if state.steps[i] else "earlier request",
                )
            )
        used = sum(i.tokens for i in items)
        over = used > self.profile.usable_context
        return _Plan(system_content, items, kept, task_idx, dropped, caps, over)

    def overflow_upto(self, state: AgentState) -> int:
        """Groups before this index no longer fit and should be folded into the summary."""
        plan = self._plan(state)
        return max(plan.dropped) + 1 if plan.dropped else state.summarized_upto

    # ---- building ----
    def build(self, state: AgentState, step_id: int = 0) -> tuple[list[Message], ContextManifest]:
        plan = self._plan(state)
        messages = [Message("system", plan.system_content)]
        for index in sorted(plan.kept):
            messages.extend(plan.kept[index])
        if len(messages) > 1 and messages[1].role != "user":
            # some chat templates require the first non-system message to come from the user
            messages.insert(
                1, Message("user", "(earlier conversation omitted; see the summary above)")
            )
        total = sum(i.tokens for i in plan.items)
        budget = {**plan.caps, "usable": self.profile.usable_context}
        dropped = [
            {"group": i, "tokens": self._group_tokens(state.history[i]), "reason": "did not fit"}
            for i in plan.dropped
        ]
        manifest = ContextManifest(step_id, plan.items, budget, self.profile.usable_context, total,
                                   dropped, plan.over_budget)  # fmt: skip
        return messages, manifest
