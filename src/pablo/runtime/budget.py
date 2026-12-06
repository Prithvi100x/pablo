"""Step, token and time budgets for one run."""

from __future__ import annotations

import time
from dataclasses import dataclass

from pablo.models.base import Usage


@dataclass
class Budget:
    max_steps: int = 30
    max_tokens: int = 400_000
    max_seconds: float = 1800.0


class BudgetTracker:
    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.steps = 0
        self.tokens = 0
        self._start = time.monotonic()

    def add_usage(self, usage: Usage) -> None:
        self.tokens += usage.prompt_tokens + usage.completion_tokens

    def check(self) -> str | None:
        """Return the reason the budget is spent, or None while there is room."""
        if self.steps >= self.budget.max_steps:
            return f"step limit reached ({self.budget.max_steps})"
        if self.tokens >= self.budget.max_tokens:
            return f"token limit reached ({self.budget.max_tokens})"
        if time.monotonic() - self._start >= self.budget.max_seconds:
            return f"time limit reached ({int(self.budget.max_seconds)}s)"
        return None
