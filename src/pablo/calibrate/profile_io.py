"""Save a calibrated profile into profiles.toml and write a readable model card."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from pablo.calibrate.runner import Calibration
from pablo.memory.state import ensure_state_dir
from pablo.models.base import ModelProfile
from pablo.models.profiles import load_profiles


def _value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    return json.dumps(str(v))


def dump_profiles(profiles: dict[str, ModelProfile]) -> str:
    blocks = []
    for name, profile in profiles.items():
        header = name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name)
        lines = [f"[{header}]"]
        for key, val in asdict(profile).items():
            if key != "name" and val is not None:
                lines.append(f"{key} = {_value(val)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def write_profile(path: Path, profile: ModelProfile) -> None:
    """Add or replace one profile in a profiles.toml, keeping the others."""
    profiles = load_profiles(path) if path.is_file() else {}
    profiles[profile.name] = profile
    if path.parent.name == ".pablo":
        ensure_state_dir(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_profiles(profiles), encoding="utf-8")


def model_card(cal: Calibration, profile: ModelProfile) -> str:
    rows = (
        "\n".join(f"| {size} | {recall:.0%} |" for size, recall in sorted(cal.recall.items()))
        or "| (none) | |"
    )
    scores = "\n".join(f"| {p} | {s:.0%} |" for p, s in cal.protocol_scores.items())
    problems = (
        "\n".join(f"- {p}: {r}" for p, reasons in cal.failures.items() for r in reasons[:3])
        or "none"
    )
    warnings = "\n".join(f"- {w}" for w in cal.warnings) or "none"
    speed = f"{cal.tokens_per_second} tokens/s" if cal.tokens_per_second else "unknown"
    return (
        f"# Model card: {profile.model}\n\n"
        f"Endpoint: {profile.endpoint}\n\n"
        f"## Result\n- Tool-calling mode: **{cal.best_protocol}**\n"
        f"- Usable context: **{cal.usable_tokens or 'unknown'}** tokens "
        f"(working budget {cal.working_context or 'unchanged'})\n"
        f"- Exact path copying: {cal.fidelity:.0%}\n- Speed: {speed}\n\n"
        f"## Context recall\n| tokens | facts found |\n| --- | --- |\n{rows}\n\n"
        f"## Tool-calling success by mode\n| mode | success |\n| --- | --- |\n{scores}\n\n"
        f"## Failures seen\n{problems}\n\n## Warnings\n{warnings}\n"
    )
