"""Conversation state. History is stored in groups so a tool call is never split from its result."""

from __future__ import annotations

from dataclasses import dataclass, field

from pablo.models.base import Message

Group = list[Message]


@dataclass
class AgentState:
    history: list[Group] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)  # 'user' or 'turn', parallel to history
    steps: list[int] = field(default_factory=list)  # step that produced each group (0 for user)
    baseline_snapshot: str | None = None
    summary: str = ""  # rolling summary of groups before summarized_upto
    summarized_upto: int = 0

    def add_user(self, text: str) -> Group:
        group = [Message("user", text)]
        self.history.append(group)
        self.kinds.append("user")
        self.steps.append(0)
        return group

    def add_group(self, messages: Group, step: int = 0) -> None:
        self.history.append(list(messages))
        self.kinds.append("turn")
        self.steps.append(step)

    def messages(self) -> list[Message]:
        return [m for group in self.history for m in group]

    def task_index(self) -> int | None:
        """Index of the most recent user message group, or None."""
        for i in range(len(self.kinds) - 1, -1, -1):
            if self.kinds[i] == "user":
                return i
        return None

    def clear(self) -> None:
        self.history.clear()
        self.kinds.clear()
        self.steps.clear()
        self.summary = ""
        self.summarized_upto = 0
        self.baseline_snapshot = None
