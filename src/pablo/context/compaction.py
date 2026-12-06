"""Rolling summaries: fold the oldest steps into a few lines when they no longer fit."""

from __future__ import annotations

from pablo.context.builder import ContextBuilder, is_observation
from pablo.errors import ModelError
from pablo.models.base import Message, ModelClient
from pablo.runtime.state import AgentState, Group

MAX_SUMMARY_LINES = 40
SUMMARY_SYSTEM = (
    "You compress an assistant's work log. Reply with at most 8 short bullet lines, "
    "each starting with '- ': what was tried, what was learned, what is still open. "
    "Keep file names, commands and exact values."
)


def _first_line(text: str, limit: int = 110) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _result_status(text: str) -> str:
    return (
        "ERROR " + _first_line(text.removeprefix("ERROR "), 70) if "ERROR " in text[:40] else "ok"
    )


def describe_group(kind: str, group: Group) -> list[str]:
    """One or two plain lines per step: what was asked, what was called, how it went."""
    lines: list[str] = []
    if kind == "user":
        return [f"- user asked: {_first_line(group[0].content, 160)}"]
    results = {m.tool_call_id: m for m in group if m.role == "tool"}
    for m in group:
        if m.role == "assistant":
            for call in m.tool_calls:
                key = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in list(call.args.items())[:2])
                result = results.get(call.id)
                status = _result_status(result.content) if result else "no result"
                lines.append(f"- {call.name}({key}) -> {status}")
            if not m.tool_calls and m.content:
                lines.append(f"- assistant: {_first_line(m.content)}")
        elif m.role == "user" and is_observation(m):
            head, _, body = m.content.partition("\n")
            lines.append(
                f"- {head.removeprefix('Result of ').rstrip(':')} -> {_result_status(body)}"
            )
    return lines


def extractive_summary(state: AgentState, start: int, stop: int, previous: str) -> str:
    lines = previous.splitlines() if previous else []
    for i in range(start, stop):
        lines.extend(describe_group(state.kinds[i], state.history[i]))
    if len(lines) > MAX_SUMMARY_LINES:
        lines = ["- (older steps omitted)", *lines[-(MAX_SUMMARY_LINES - 1) :]]
    return "\n".join(lines)


class Compactor:
    def __init__(self, builder: ContextBuilder, client: ModelClient | None = None) -> None:
        self.builder = builder
        self.client = client  # None means deterministic extractive summaries only

    async def maybe_compact(self, state: AgentState) -> bool:
        """Fold old groups into the summary until the prompt fits. True if anything changed."""
        changed = False
        for attempt in range(6):  # the summary itself takes room, so one fold can need another
            upto = self.builder.overflow_upto(state)
            if upto <= state.summarized_upto:
                break
            start = state.summarized_upto
            use_model = self.client is not None and attempt == 0  # one model call per step at most
            summary = await self._model_summary(state, start, upto) if use_model else None
            state.summary = summary or extractive_summary(state, start, upto, state.summary)
            state.summarized_upto = upto
            changed = True
        return changed

    async def _model_summary(self, state: AgentState, start: int, stop: int) -> str | None:
        assert self.client is not None
        log = "\n".join(
            line
            for i in range(start, stop)
            for line in describe_group(state.kinds[i], state.history[i])
        )
        prompt = f"Previous summary:\n{state.summary or '(none)'}\n\nNew steps:\n{log}"
        try:
            resp = await self.client.complete(
                [Message("system", SUMMARY_SYSTEM), Message("user", prompt)]
            )
        except ModelError:
            return None
        bullets = [ln.strip() for ln in resp.text.splitlines() if ln.strip().startswith("-")]
        if not bullets:
            return None
        return "\n".join(bullets[:MAX_SUMMARY_LINES])
