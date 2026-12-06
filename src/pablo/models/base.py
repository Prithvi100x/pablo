"""Core model types. Names are fixed by AGENTS.md section 17.4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass
class ModelProfile:
    name: str
    endpoint: str
    model: str
    context_window: int = 8192
    working_context: int | None = None
    tool_protocol: str = "native"  # native | text
    constrained_decoding: bool = False
    temperature: float = 0.2
    max_parallel_tools: int = 1
    max_concurrent_agents: int = 1
    summarize_every_steps: int = 6
    api_key_env: str | None = None
    summarizer: str = "extractive"  # extractive | model
    max_output_tokens: int | None = 6144  # caps one reply (a runaway "thinking" stream)
    # requests the server answers at once (Ollama: OLLAMA_NUM_PARALLEL); parallel workers wait
    # their turn inside Pablo instead of timing out in the server's queue
    server_slots: int = 1

    @property
    def usable_context(self) -> int:
        return self.working_context or int(self.context_window * 0.75)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    finish_reason: str  # 'stop' | 'tool_calls' | 'length' | 'error'


class ModelClient(Protocol):
    profile: ModelProfile

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse: ...

    def count_tokens(self, text: str) -> int: ...
