"""Resolve which model to use: a named profile, or --model with sensible defaults."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import platformdirs

from pablo.models.base import ModelProfile
from pablo.models.profiles import load_profiles

DEFAULT_ENDPOINT = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
# Ollama starts with a 4096-token window on computers under 24 GB. Assuming more would make the
# server silently cut the prompt, so the default matches it. Raise both with --context.
DEFAULT_CONTEXT = 4096


class ConfigError(Exception):
    pass


def user_profiles_path() -> Path:
    return Path(platformdirs.user_config_dir("pablo")) / "profiles.toml"


def resolve_profile(
    *,
    workspace: Path,
    profile: str | None,
    profiles_file: Path | None,
    model: str | None,
    endpoint: str | None,
    context: int | None = None,
) -> ModelProfile:
    if profile:
        candidates = [profiles_file] if profiles_file else [
            workspace / ".pablo" / "profiles.toml",
            user_profiles_path(),
        ]  # fmt: skip
        for path in candidates:
            if path is not None and path.is_file():
                try:
                    profiles = load_profiles(path)
                except (ValueError, TypeError) as exc:
                    raise ConfigError(f"cannot read {path}: {exc}") from exc
                if profile in profiles:
                    found = profiles[profile]
                    if endpoint:
                        found = replace(found, endpoint=endpoint)
                    if model:
                        found = replace(found, model=model)
                    return found
        looked = ", ".join(str(p) for p in candidates if p is not None)
        raise ConfigError(f"profile '{profile}' not found. Looked in: {looked}")
    if model:
        return ModelProfile(
            name=model,
            endpoint=endpoint or DEFAULT_ENDPOINT,
            model=model,
            context_window=context or DEFAULT_CONTEXT,
        )
    raise ConfigError(
        "choose a model with --model <name> (run 'pablo doctor' to list installed models) "
        "or --profile <name>"
    )
