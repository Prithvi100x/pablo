"""Context Glass: exactly what the model was shown at one step, and how full each slot is."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from pablo.context.builder import ContextManifest
from pablo.ui.theme import glyphs_for
from pablo.ui.widgets import context_level

BAR_WIDTH = 24


def _bar(console: Console, used: int, cap: int | None) -> Text:
    g = glyphs_for(console)
    bar = Text()
    if not cap:
        bar.append(" " * BAR_WIDTH)
        return bar
    filled = min(BAR_WIDTH, round(BAR_WIDTH * used / cap))
    style = f"pablo.{context_level(100 * used / cap)}"
    bar.append(g.bar_full * filled, style=style)
    bar.append(g.bar_empty * (BAR_WIDTH - filled), style="pablo.faint")
    return bar


def render_manifest(console: Console, manifest: ContextManifest, *, numbered: bool = True) -> None:
    used = manifest.by_slot()
    pct = round(100 * manifest.total_tokens / max(manifest.usable, 1))
    head = Text(
        f"Step {manifest.step_id}: {manifest.total_tokens} of {manifest.usable} tokens ({pct}%)",
        style="bold",
    )
    if manifest.over_budget:
        head.append("  OVER BUDGET", style="pablo.err")
    console.print(head)
    for slot in ("system", "tools", "notes", "repo", "summary", "task", "recent"):
        if slot not in used:
            continue
        cap = manifest.budget.get(slot)
        line = Text(f"  {slot:8} ", style="pablo.tool")
        line.append_text(_bar(console, used[slot], cap))
        line.append(f" {used[slot]} {'/ ' + str(cap) if cap else ''}", style="pablo.tool")
        console.print(line)
    if manifest.dropped:
        shown = sum(d["tokens"] for d in manifest.dropped)
        console.print(
            Text(
                f"  {len(manifest.dropped)} older messages left out ({shown} tokens);"
                " see the summary",
                style="pablo.warn",
            )
        )
    if numbered:
        console.print(Text("Items (use /why <number> to read one):", style="pablo.muted"))
        for i, item in enumerate(manifest.items, 1):
            pin = " [pinned]" if item.pinned else ""
            console.print(
                Text(
                    f"  {i:2}. {item.slot:8} {item.tokens:5} tokens  {item.reason}{pin}",
                    style="pablo.muted",
                )
            )


def render_item(console: Console, manifest: ContextManifest, number: int) -> None:
    if not 1 <= number <= len(manifest.items):
        console.print(
            Text(f"there are {len(manifest.items)} items; pick 1 to {len(manifest.items)}")
        )
        return
    item = manifest.items[number - 1]
    g = glyphs_for(console)
    console.print(
        Text(f"{item.slot} {g.sep} {item.tokens} tokens {g.sep} why: {item.reason}", style="bold")
    )
    console.print(Panel(Text(item.text[:6000]), border_style="pablo.tool"))
