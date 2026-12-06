"""Scripted model for tests. No network, no real model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage

Step = ModelResponse | Callable[[list[Message]], ModelResponse]


def text_response(text: str) -> ModelResponse:
    return ModelResponse(text, [], Usage(10, max(1, len(text) // 4)), "stop")


def tool_response(name: str, args: dict[str, Any], call_id: str = "call_1") -> ModelResponse:
    return ModelResponse("", [ToolCall(call_id, name, args)], Usage(10, 10), "tool_calls")


class FakeModelClient:
    def __init__(self, script: list[Step], profile: ModelProfile | None = None) -> None:
        self.profile = profile or ModelProfile("fake", "http://fake/v1", "fake-model")
        self._script = list(script)
        self.calls: list[list[Message]] = []
        self.tools_seen: list[list[dict[str, Any]] | None] = []
        self.json_schemas: list[dict[str, Any] | None] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self.calls.append(list(messages))
        self.tools_seen.append(tools)
        self.json_schemas.append(json_schema)
        if not self._script:
            raise IndexError("FakeModelClient script exhausted")
        step = self._script.pop(0)
        return step(messages) if callable(step) else step

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
