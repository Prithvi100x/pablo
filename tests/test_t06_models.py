from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from pablo.errors import ModelError
from pablo.models.base import Message, ModelProfile, ToolCall
from pablo.models.fake import FakeModelClient, text_response, tool_response
from pablo.models.openai_compat import OpenAICompatClient, to_wire
from pablo.models.profiles import load_profile

PROFILE = ModelProfile("t", "http://localhost:11434/v1", "test-model")
MSGS = [Message("user", "hi")]


def sse(*chunks: dict[str, Any]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def ok(content: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def client_for(
    handler: Any, sleeps: list[float] | None = None, retries: int = 3
) -> OpenAICompatClient:
    async def fake_sleep(delay: float) -> None:
        if sleeps is not None:
            sleeps.append(delay)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatClient(PROFILE, http=http, max_retries=retries, sleep=fake_sleep)


async def test_fake_client_script() -> None:
    fake = FakeModelClient([tool_response("read_file", {"path": "a"}), text_response("done")])
    first = await fake.complete(MSGS)
    assert first.tool_calls[0].name == "read_file" and first.finish_reason == "tool_calls"
    assert (await fake.complete(MSGS)).text == "done"
    with pytest.raises(IndexError):
        await fake.complete(MSGS)


def test_to_wire_tool_roundtrip() -> None:
    assistant = Message("assistant", "", tool_calls=[ToolCall("c1", "read_file", {"path": "a"})])
    wire = to_wire(assistant)
    assert wire["content"] is None
    assert json.loads(wire["tool_calls"][0]["function"]["arguments"]) == {"path": "a"}
    assert to_wire(Message("tool", "out", tool_call_id="c1")) == {
        "role": "tool", "tool_call_id": "c1", "content": "out"
    }  # fmt: skip


async def test_streaming_text_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True and body["model"] == "test-model"
        return ok(
            sse(
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
            )
        )

    resp = await client_for(handler).complete(MSGS)
    assert resp.text == "Hello" and resp.finish_reason == "stop"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (7, 2)


async def test_streaming_tool_call_split_across_chunks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return ok(
            sse(
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c9", "function": {"name": "read_file", "arguments": '{"pa'}}
                ]}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": 'th": "a.py"}'}}
                ]}, "finish_reason": "stop"}]},
            )
        )  # fmt: skip

    resp = await client_for(handler).complete(MSGS, tools=[{"type": "function"}])
    assert resp.tool_calls == [ToolCall("c9", "read_file", {"path": "a.py"})]
    assert resp.finish_reason == "tool_calls"


async def test_invalid_tool_json_kept_for_repair() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return ok(
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c", "function": {"name": "x", "arguments": "{oops"}}
            ]}}]})
        )  # fmt: skip

    resp = await client_for(handler).complete(MSGS)
    assert resp.tool_calls[0].args == {"__raw__": "{oops"}


async def test_non_streaming_json_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        })  # fmt: skip

    resp = await client_for(handler).complete(MSGS)
    assert resp.text == "plain" and resp.usage.prompt_tokens == 3


async def test_retries_429_then_succeeds_honoring_retry_after() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "2"}, text="slow down")
        return ok(sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}))

    resp = await client_for(handler, sleeps).complete(MSGS)
    assert resp.text == "ok" and calls["n"] == 3 and sleeps == [2.0, 2.0]


async def test_retries_5xx_and_transport_errors() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused")
        if calls["n"] == 2:
            return httpx.Response(503, text="busy")
        return ok(sse({"choices": [{"delta": {"content": "up"}, "finish_reason": "stop"}]}))

    sleeps: list[float] = []
    resp = await client_for(handler, sleeps).complete(MSGS)
    assert resp.text == "up" and calls["n"] == 3 and len(sleeps) == 2 and all(s > 0 for s in sleeps)


async def test_client_error_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(ModelError, match="400"):
        await client_for(handler).complete(MSGS)
    assert calls["n"] == 1


async def test_gives_up_after_max_retries() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, text="boom")

    with pytest.raises(ModelError) as err:
        await client_for(handler, retries=2).complete(MSGS)
    assert calls["n"] == 3 and err.value.retryable


def test_profile_loader(tmp_path: Path) -> None:
    path = tmp_path / "p.toml"
    path.write_text(
        "[qwen]\nendpoint='http://localhost:11434/v1'\nmodel='m'\ncontext_window=32768\n"
        "working_context=16384\n"
    )
    profile = load_profile(path, "qwen")
    assert profile.usable_context == 16384 and profile.name == "qwen"
    path.write_text("[bad]\nendpoint='x'\nmodel='m'\nbogus=1\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_profile(path, "bad")
