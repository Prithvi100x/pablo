"""JSON schema for constrained decoding: the model can only emit a valid tool action."""

from __future__ import annotations

from typing import Any

from pablo.tools.base import ToolRegistry

_DROP = {
    "title", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "$defs", "examples",
}  # fmt: skip


def simplify_schema(schema: Any) -> Any:
    """Keep only what grammar-based servers (llama.cpp, Ollama) reliably understand."""
    if isinstance(schema, dict):
        return {k: simplify_schema(v) for k, v in schema.items() if k not in _DROP}
    if isinstance(schema, list):
        return [simplify_schema(v) for v in schema]
    return schema


def build_action_schema(registry: ToolRegistry) -> dict[str, Any]:
    """{'tool': <name>, 'args': {...}} for exactly one of the registered tools."""
    options = []
    for name in registry.names():
        tool = registry.get(name)
        if tool is None:
            continue
        options.append(
            {
                "type": "object",
                "properties": {
                    "tool": {"const": name},
                    "args": simplify_schema(tool.args_model.model_json_schema()),
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            }
        )
    return {"anyOf": options}
