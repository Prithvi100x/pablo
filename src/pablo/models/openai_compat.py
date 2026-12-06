"""Client for any OpenAI-compatible endpoint: Ollama, llama.cpp, vLLM, LM Studio, hosted."""

from __future__ import annotations

import asyncio
import json
import os
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from pablo.errors import ModelError
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage

Sleep = Callable[[float], Awaitable[None]]


def to_wire(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["content"] = message.content or None
        wire["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
            }
            for tc in message.tool_calls
        ]
    return wire


def _slot(acc: dict[int, dict[str, str]], tc: dict[str, Any]) -> dict[str, str]:
    """Find or create the accumulator for a streamed tool-call delta.

    Some servers (Ollama among them) omit 'index', or reuse index 0 for several calls,
    so the call id is used to tell calls apart.
    """
    call_id = tc.get("id") or ""
    idx = tc.get("index")
    if idx is None:
        match = next((k for k, e in acc.items() if call_id and e["id"] == call_id), None)
        if match is not None:
            idx = match
        elif call_id or not acc:
            idx = max(acc, default=-1) + 1
        else:
            idx = max(acc)
    elif call_id and idx in acc and acc[idx]["id"] and acc[idx]["id"] != call_id:
        idx = max(acc) + 1
    return acc.setdefault(idx, {"id": "", "name": "", "args": ""})


def _parse_args(raw: Any) -> dict[str, Any]:
    """Return the arguments dict. Invalid JSON is kept under '__raw__' for the repair step."""
    if isinstance(raw, dict):
        return raw
    text = raw or "{}"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"__raw__": text}
    return parsed if isinstance(parsed, dict) else {"__raw__": text}


_GATES: dict[tuple[str, int], asyncio.Semaphore] = {}


def _gate(endpoint: str, slots: int) -> asyncio.Semaphore:
    """One gate per server (and event loop) shared by every client, so parallel workers queue
    here, where waiting costs nothing, rather than in the server where a read timeout fires."""
    key = (endpoint.rstrip("/"), id(asyncio.get_running_loop()))
    gate = _GATES.get(key)
    if gate is None:
        gate = _GATES[key] = asyncio.Semaphore(max(1, slots))
    return gate


class OpenAICompatClient:
    def __init__(
        self,
        profile: ModelProfile,
        *,
        http: httpx.AsyncClient | None = None,
        max_retries: int = 4,
        base_delay: float = 0.5,
        sleep: Sleep = asyncio.sleep,
        timeout: float = 600.0,  # local servers may queue a request behind another client
    ) -> None:
        self.profile = profile
        # `timeout` is the longest silence allowed while a reply streams; connecting stays quick
        self._http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 15.0))
        )
        self._owns_http = http is None
        self.schema_supported = True
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text) / 3.2))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.profile.api_key_env and (key := os.environ.get(self.profile.api_key_env)):
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        json_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.profile.model,
            "messages": [to_wire(m) for m in messages],
            "temperature": self.profile.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.profile.max_output_tokens:
            body["max_tokens"] = self.profile.max_output_tokens
        if tools:
            body["tools"] = tools
        if json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": json_schema, "strict": True},
            }
        return body

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(30.0, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(30.0, self.base_delay * (2.0**attempt)) * (0.5 + random.random() / 2)

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        url = self.profile.endpoint.rstrip("/") + "/chat/completions"
        if json_schema is not None and not self.schema_supported:
            json_schema = None
        body = self._payload(messages, tools, json_schema)
        downgrade = False
        last_error = ModelError("request failed")
        for attempt in range(self.max_retries + 1):
            delay = self._delay(attempt, None)
            try:
                async with (
                    _gate(self.profile.endpoint, self.profile.server_slots),
                    self._http.stream("POST", url, json=body, headers=self._headers()) as resp,
                ):
                    if resp.status_code == 200:
                        return await self._consume(resp, messages)
                    text = (await resp.aread()).decode("utf-8", errors="replace")
                    if resp.status_code in (400, 422) and "response_format" in body:
                        downgrade = True  # server cannot do constrained output: retry without it
                    elif resp.status_code != 429 and resp.status_code < 500:
                        raise ModelError(f"HTTP {resp.status_code}: {text[:500]}")
                    last_error = ModelError(
                        f"HTTP {resp.status_code}: {text[:200]}", retryable=True
                    )
                    delay = self._delay(attempt, resp.headers.get("retry-after"))
            except httpx.TransportError as exc:
                last_error = ModelError(f"connection error: {exc}", retryable=True)
            if downgrade:
                self.schema_supported = False
                return await self.complete(messages, tools, None)
            if attempt < self.max_retries:
                await self._sleep(delay)
        raise last_error

    async def _consume(self, resp: httpx.Response, messages: list[Message]) -> ModelResponse:
        if resp.headers.get("content-type", "").startswith("application/json"):
            raw = (await resp.aread()).decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ModelError(f"server sent invalid JSON: {raw[:200]!r}") from exc
            if not isinstance(data, dict):
                raise ModelError(f"unexpected reply from server: {raw[:200]!r}")
            return self._from_full(data, messages)
        parts: list[str] = []
        acc: dict[int, dict[str, str]] = {}
        finish: str | None = None
        usage: dict[str, Any] | None = None
        chunks = 0
        async for line in resp.aiter_lines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    entry = _slot(acc, tc)
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not entry["name"]:
                        entry["name"] = fn["name"]
                    arguments = fn.get("arguments")
                    if isinstance(arguments, dict):
                        arguments = json.dumps(arguments)
                    entry["args"] += arguments or ""
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        if chunks == 0:
            raise ModelError(
                "the server sent no usable data; check that the endpoint is OpenAI-compatible "
                "(it should end with /v1 and support /chat/completions)"
            )
        calls = [
            ToolCall(e["id"] or f"call_{i}", e["name"], _parse_args(e["args"]))
            for i, e in sorted(acc.items())
            if e["name"]
        ]
        text = "".join(parts)
        return ModelResponse(
            text, calls, self._usage(usage, messages, text), self._finish(finish, bool(calls))
        )

    def _from_full(self, data: dict[str, Any], messages: list[Message]) -> ModelResponse:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = [
            ToolCall(
                tc.get("id") or f"call_{i}",
                (tc.get("function") or {}).get("name", ""),
                _parse_args((tc.get("function") or {}).get("arguments")),
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        text = msg.get("content") or ""
        return ModelResponse(
            text,
            calls,
            self._usage(data.get("usage"), messages, text),
            self._finish(choice.get("finish_reason"), bool(calls)),
        )

    def _usage(self, usage: dict[str, Any] | None, messages: list[Message], text: str) -> Usage:
        if usage:
            return Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        return Usage(sum(self.count_tokens(m.content) for m in messages), self.count_tokens(text))

    @staticmethod
    def _finish(reason: str | None, has_calls: bool) -> str:
        if has_calls and reason in (None, "stop"):
            return "tool_calls"
        return reason or "stop"
