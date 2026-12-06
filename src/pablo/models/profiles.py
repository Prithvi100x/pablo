"""Load model profiles from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path
from typing import Any

from pablo.models.base import ModelProfile


def load_profiles(path: Path) -> dict[str, ModelProfile]:
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    allowed = {f.name for f in fields(ModelProfile)}
    profiles: dict[str, ModelProfile] = {}
    for name, section in data.items():
        unknown = set(section) - allowed
        if unknown:
            raise ValueError(f"profile '{name}' has unknown keys: {sorted(unknown)}")
        profiles[name] = ModelProfile(name=name, **section)
    return profiles


def load_profile(path: Path, name: str) -> ModelProfile:
    profiles = load_profiles(path)
    if name not in profiles:
        raise KeyError(f"profile '{name}' not found in {path}. Available: {sorted(profiles)}")
    return profiles[name]
