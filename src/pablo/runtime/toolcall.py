"""Turn a model reply into tool actions. Tolerant of the mistakes small models make."""

from __future__ import annotations

import ast
import difflib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pablo.models.base import ModelResponse


@dataclass
class ParsedAction:
    name: str
    args: dict[str, Any]
    call_id: str


@dataclass
class ParseFailure:
    error: str


@dataclass
class PlainText:
    text: str


ParseResult = list[ParsedAction] | ParseFailure | PlainText

_FENCE_OPEN = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n?")
_FENCE_CLOSE = re.compile(r"\n?```\s*$")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_ACTION_LINE = re.compile(r"(?im)^[ \t]*ACTION[ \t]*:[ \t]*`?([A-Za-z0-9_.\- ]+?)`?[ \t]*$")
_ARGS_MARK = re.compile(r"(?i)\bARGS?[ \t]*:")
_NAME_KEYS = ("name", "tool", "action", "function", "tool_name")
_ARG_KEYS = ("arguments", "args", "parameters", "input")


def extract_json_object(text: str) -> str | None:
    """First balanced {...} in text, ignoring braces inside strings. None if unbalanced."""
    start = text.find("{")
    if start == -1:
        return None
    depth, quote, escaped = 0, "", False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def tolerant_json_loads(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, forgiving fences, trailing commas, single quotes, raw newlines."""
    text = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", text.strip())).strip()
    candidates = [text]
    obj = extract_json_object(text)
    if obj and obj != text:
        candidates.append(obj)
    for cand in candidates:
        for variant in (cand, _TRAILING_COMMA.sub(r"\1", cand)):
            try:
                value = json.loads(variant, strict=False)
            except json.JSONDecodeError:
                try:
                    value = ast.literal_eval(variant)  # single quotes, True/None
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    continue
            if isinstance(value, dict):
                return value
    return None


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_tool_name(name: str, tool_names: Iterable[str]) -> str | None:
    """Map 'readfile', 'Read-File' or 'read_file()' to 'read_file'; None if no good match."""
    names = list(tool_names)
    if name in names:
        return name
    table = {_normalize(n): n for n in names}
    key = _normalize(name.split("(")[0])
    if key in table:
        return table[key]
    close = difflib.get_close_matches(key, list(table), n=1, cutoff=0.85)
    return table[close[0]] if close else None


def _unknown(name: str, tool_names: list[str]) -> ParseFailure:
    return ParseFailure(f"unknown tool '{name}'. Available tools: {', '.join(sorted(tool_names))}")


def _from_json_call(obj: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Recognise {'name':..., 'arguments':...} and {'function': {'name':..., ...}} shapes."""
    fn = obj.get("function")
    if isinstance(fn, dict):
        obj = fn
    name = next((obj[k] for k in _NAME_KEYS if isinstance(obj.get(k), str)), None)
    if name is None:
        return None
    raw: Any = next((obj[k] for k in _ARG_KEYS if k in obj), {})
    if isinstance(raw, str):
        raw = tolerant_json_loads(raw) or {}
    return (name, raw) if isinstance(raw, dict) else None


def parse_text(text: str, tool_names: list[str], truncated: bool = False) -> ParseResult:
    """Text protocol ('ACTION: name' + 'ARGS: {json}') and JSON-in-text fallback."""
    match = _ACTION_LINE.search(text)
    if match:
        raw_name = match.group(1).strip()
        name = resolve_tool_name(raw_name, tool_names)
        if name is None:
            return _unknown(raw_name, tool_names)
        rest = text[match.end() :]
        marker = _ARGS_MARK.search(rest)
        if marker is None:
            return [ParsedAction(name, {}, "call_text_0")]
        body = rest[marker.end() :]
        args = tolerant_json_loads(body)
        if args is None:
            why = (
                "reply was cut off before the JSON ended" if truncated else "ARGS is not valid JSON"
            )
            return ParseFailure(f"{why} for {name}")
        return [ParsedAction(name, args, "call_text_0")]
    obj = extract_json_object(text)
    if obj is not None:
        parsed = tolerant_json_loads(obj)
        call = _from_json_call(parsed) if parsed else None
        if call is not None:
            name = resolve_tool_name(call[0], tool_names)
            if name is None:
                return _unknown(call[0], tool_names)
            return [ParsedAction(name, call[1], "call_text_0")]
    if truncated:
        return ParseFailure("your reply was cut off before it finished")
    return PlainText(text.strip())


def parse_response(resp: ModelResponse, tool_names: list[str]) -> ParseResult:
    truncated = resp.finish_reason == "length"
    if not resp.tool_calls:
        return parse_text(resp.text, tool_names, truncated)
    actions: list[ParsedAction] = []
    for i, call in enumerate(resp.tool_calls):
        args = call.args
        if set(args) == {"__raw__"}:
            fixed = tolerant_json_loads(str(args["__raw__"]))
            if fixed is None:
                why = (
                    "your reply was cut off while writing"
                    if truncated
                    else "invalid JSON arguments for"
                )
                return ParseFailure(f"{why} {call.name}")
            args = fixed
        name = resolve_tool_name(call.name, tool_names)
        if name is None:
            return _unknown(call.name, tool_names)
        actions.append(ParsedAction(name, args, call.id or f"call_{i}"))
    return actions


def repair_message(error: str, protocol: str, tool_names: list[str]) -> str:
    """Short corrective message sent to the model after an unusable reply."""
    if protocol == "text":
        fmt = "ACTION: <tool_name>\nARGS: <one line of JSON>"
    else:
        fmt = "one tool call with valid JSON arguments"
    return (
        f"Your last reply could not be used: {error}.\n"
        f"Reply again with exactly {fmt}.\n"
        f"Available tools: {', '.join(sorted(tool_names))}."
    )
