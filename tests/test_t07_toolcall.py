from __future__ import annotations

from pablo.models.base import ModelResponse, ToolCall, Usage
from pablo.runtime.toolcall import (
    ParsedAction,
    ParseFailure,
    PlainText,
    extract_json_object,
    parse_response,
    parse_text,
    repair_message,
    resolve_tool_name,
    tolerant_json_loads,
)

NAMES = ["read_file", "list_dir", "write_file", "edit_file", "run_command", "finish"]


def resp(
    text: str = "", calls: list[ToolCall] | None = None, finish: str = "stop"
) -> ModelResponse:
    return ModelResponse(text, calls or [], Usage(1, 1), finish)


def test_native_call_passes_through() -> None:
    out = parse_response(resp(calls=[ToolCall("c1", "read_file", {"path": "a"})]), NAMES)
    assert out == [ParsedAction("read_file", {"path": "a"}, "c1")]


def test_fuzzy_tool_names() -> None:
    for wrong in ("readfile", "Read-File", "READ_FILE", "read_file()", "read_fil"):
        assert resolve_tool_name(wrong, NAMES) == "read_file", wrong
    assert resolve_tool_name("delete_everything", NAMES) is None


def test_unknown_tool_lists_available() -> None:
    out = parse_response(resp(calls=[ToolCall("c", "launch_rocket", {})]), NAMES)
    assert isinstance(out, ParseFailure) and "read_file" in out.error


def test_invalid_native_args_are_repaired() -> None:
    raw = "{'path': 'a.py', 'start': 2,}"  # single quotes and a trailing comma
    out = parse_response(resp(calls=[ToolCall("c", "read_file", {"__raw__": raw})]), NAMES)
    assert out == [ParsedAction("read_file", {"path": "a.py", "start": 2}, "c")]


def test_truncated_native_args_report_cut_off() -> None:
    raw = '{"path": "a.py", "content": "line one\\nline tw'
    out = parse_response(
        resp(calls=[ToolCall("c", "write_file", {"__raw__": raw})], finish="length"), NAMES
    )
    assert isinstance(out, ParseFailure) and "cut off" in out.error


def test_tolerant_json_variants() -> None:
    assert tolerant_json_loads('```json\n{"a": 1}\n```') == {"a": 1}
    assert tolerant_json_loads('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert tolerant_json_loads('{"a": "line1\nline2"}') == {"a": "line1\nline2"}  # raw newline
    assert tolerant_json_loads("{'a': True, 'b': None}") == {"a": True, "b": None}
    assert tolerant_json_loads("not json at all") is None
    assert tolerant_json_loads("[1, 2]") is None


def test_extract_json_object_ignores_braces_in_strings() -> None:
    text = 'x {"code": "if (a) { b }", "n": 1} tail'
    assert extract_json_object(text) == '{"code": "if (a) { b }", "n": 1}'
    assert extract_json_object('{"open": "never closed') is None


def test_text_protocol() -> None:
    out = parse_text('Let me look.\nACTION: read_file\nARGS: {"path": "a.py"}', NAMES)
    assert out == [ParsedAction("read_file", {"path": "a.py"}, "call_text_0")]
    out = parse_text("action: `list_dir`", NAMES)
    assert out == [ParsedAction("list_dir", {}, "call_text_0")]
    out = parse_text(
        'ACTION: write_file\nARGS:\n```json\n{"path": "a", "content": "x\\ny"}\n```', NAMES
    )
    assert isinstance(out, list) and out[0].args["content"] == "x\ny"


def test_text_protocol_errors() -> None:
    assert isinstance(parse_text("ACTION: nothing_like_it\nARGS: {}", NAMES), ParseFailure)
    bad = parse_text("ACTION: read_file\nARGS: {path: a", NAMES)
    assert isinstance(bad, ParseFailure) and "not valid JSON" in bad.error
    cut = parse_text(
        'ACTION: write_file\nARGS: {"path": "a", "content": "xx', NAMES, truncated=True
    )
    assert isinstance(cut, ParseFailure) and "cut off" in cut.error


def test_json_in_text_fallbacks() -> None:
    a = parse_text('{"name": "read_file", "arguments": {"path": "a"}}', NAMES)
    assert a == [ParsedAction("read_file", {"path": "a"}, "call_text_0")]
    b = parse_text('{"function": {"name": "list_dir", "arguments": "{}"}}', NAMES)
    assert b == [ParsedAction("list_dir", {}, "call_text_0")]
    c = parse_text('I will call {"tool": "finish", "args": {"summary": "done"}} now', NAMES)
    assert isinstance(c, list) and c[0].name == "finish"


def test_plain_text_and_truncated_plain_text() -> None:
    assert parse_text("All finished, nothing else to do.", NAMES) == PlainText(
        "All finished, nothing else to do."
    )
    assert isinstance(parse_text("I was saying that the", NAMES, truncated=True), ParseFailure)


def test_repair_message_mentions_format() -> None:
    assert "ACTION:" in repair_message("bad", "text", NAMES)
    assert "tool call" in repair_message("bad", "native", NAMES)
    assert "read_file" in repair_message("bad", "native", NAMES)
