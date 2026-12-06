from __future__ import annotations

import json
from pathlib import Path

import httpx

from pablo.harness import make_loop
from pablo.models.base import Message, ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response
from pablo.models.openai_compat import OpenAICompatClient
from pablo.runtime.prompts import build_system_prompt
from pablo.runtime.schema import build_action_schema, simplify_schema
from pablo.tools.base import ToolContext
from pablo.tools.defaults import build_default_registry

MSGS = [Message("user", "hi")]


def json_profile() -> ModelProfile:
    return ModelProfile("j", "http://x/v1", "m", tool_protocol="json", context_window=8192)


def test_action_schema_has_one_option_per_tool_and_is_simple() -> None:
    registry = build_default_registry()
    schema = build_action_schema(registry)
    options = schema["anyOf"]
    assert len(options) == len(registry.names())
    read = next(o for o in options if o["properties"]["tool"]["const"] == "read_file")
    assert read["required"] == ["tool", "args"] and read["additionalProperties"] is False
    flat = json.dumps(schema)
    for banned in ('"title"', '"minimum"', '"default"', '"$defs"'):
        assert banned not in flat
    assert simplify_schema({"title": "x", "type": "string", "items": [{"minimum": 1, "a": 2}]}) == {
        "type": "string",
        "items": [{"a": 2}],
    }


def test_json_protocol_prompt_lists_tools_and_format() -> None:
    prompt = build_system_prompt(Path("/w"), build_default_registry(), "json")
    assert '{"tool": "<tool_name>", "args": {...}}' in prompt and "read_file:" in prompt
    assert "ACTION:" not in prompt
    assert "ACTION:" in build_system_prompt(Path("/w"), build_default_registry(), "text")
    assert "TOOLS:" not in build_system_prompt(Path("/w"), build_default_registry(), "native")


async def test_json_protocol_runs_a_task_and_sends_the_schema(workspace: Path) -> None:
    (workspace / "a.txt").write_text("hello\n")
    script: list[Step] = [
        text_response('{"tool": "read_file", "args": {"path": "a.txt"}}'),
        text_response('{"tool": "finish", "args": {"summary": "read it"}}'),
    ]
    client = FakeModelClient(script, json_profile())
    loop = make_loop(client, ToolContext.create(workspace))
    result = await loop.run("read a.txt")
    assert result.status == "finished" and result.summary == "read it"
    assert all(schema is not None for schema in client.json_schemas)
    assert all(tools is None for tools in client.tools_seen)  # no native tools in json mode
    users = [m.content for m in client.calls[1] if m.role == "user"]
    assert any(c.startswith("Result of read_file") for c in users)


async def test_native_protocol_sends_tools_not_a_schema(workspace: Path) -> None:
    client = FakeModelClient([text_response("hi")], ModelProfile("n", "http://x/v1", "m"))
    await make_loop(client, ToolContext.create(workspace)).run("hello")
    assert client.json_schemas == [None] and client.tools_seen[0] is not None


def sse_ok() -> httpx.Response:
    chunk = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


async def test_client_sends_response_format() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return sse_ok()

    client = OpenAICompatClient(
        json_profile(), http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.complete(MSGS, json_schema={"type": "object"})
    fmt = seen[0]["response_format"]
    assert isinstance(fmt, dict) and fmt["type"] == "json_schema"
    assert fmt["json_schema"]["schema"] == {"type": "object"}  # type: ignore[index]


async def test_client_falls_back_when_the_server_rejects_response_format() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, text="response_format is not supported")
        return sse_ok()

    client = OpenAICompatClient(
        json_profile(),
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    first = await client.complete(MSGS, json_schema={"type": "object"})
    assert first.text == "ok" and client.schema_supported is False
    assert ["response_format" in b for b in bodies] == [True, False]
    await client.complete(MSGS, json_schema={"type": "object"})  # remembered: not sent again
    assert "response_format" not in bodies[-1] and len(bodies) == 3
