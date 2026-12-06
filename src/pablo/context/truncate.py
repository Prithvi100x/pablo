"""Head-and-tail truncation with an explicit marker (T12 adds token-based budgets)."""

from __future__ import annotations

from collections.abc import Callable


def truncate_head_tail(text: str, max_chars: int, head_ratio: float = 0.6) -> tuple[str, bool, int]:
    """Return (text, was_truncated, omitted_line_count)."""
    if len(text) <= max_chars:
        return text, False, 0
    head = int(max_chars * head_ratio)
    tail = max_chars - head
    omitted = text[head : len(text) - tail].count("\n")
    marker = f"\n[... {omitted} lines omitted ...]\n"
    return text[:head] + marker + text[len(text) - tail :], True, omitted


def fit_tokens(text: str, max_tokens: int, count: Callable[[str], int], keep: str = "head") -> str:
    """Trim text to roughly max_tokens. keep='head' keeps the start, 'tail' keeps the end."""
    if max_tokens <= 0:
        return ""
    tokens = count(text)
    if tokens <= max_tokens:
        return text
    chars = max(1, int(max_tokens * (len(text) / max(tokens, 1)) * 0.9))
    if keep == "tail":
        return "[... earlier text trimmed ...]\n" + text[-chars:].lstrip()
    return text[:chars].rstrip() + "\n[... trimmed ...]"
