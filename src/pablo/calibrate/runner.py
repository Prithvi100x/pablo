"""Run the probes and turn the measurements into a profile."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from pablo.calibrate.probes import (
    DEPTHS,
    NEEDLE_SIZES,
    PROTOCOLS,
    TOOL_CASES,
    needle_probe,
    tool_probe,
)
from pablo.models.base import ModelClient, ModelProfile
from pablo.tools.defaults import build_default_registry

RECALL_TO_PASS = 0.9
WORKING_SHARE = 0.9  # leave margin below the largest size that worked


@dataclass
class Calibration:
    model: str
    endpoint: str
    recall: dict[int, float] = field(default_factory=dict)  # tested size -> fraction found
    usable_tokens: int = 0  # largest size with good recall (0 if even the smallest failed)
    protocol_scores: dict[str, float] = field(default_factory=dict)
    best_protocol: str = "native"
    fidelity: float = 0.0  # exact-path copying, averaged over protocols
    tokens_per_second: float | None = None
    failures: dict[str, list[str]] = field(default_factory=dict)  # protocol -> reasons
    warnings: list[str] = field(default_factory=list)

    @property
    def working_context(self) -> int | None:
        return int(self.usable_tokens * WORKING_SHARE) if self.usable_tokens else None

    def to_profile(self, base: ModelProfile, name: str | None = None) -> ModelProfile:
        window = max(base.context_window, self.usable_tokens)
        return replace(
            base,
            name=name or base.name,
            context_window=window,
            working_context=self.working_context or base.working_context,
            tool_protocol=self.best_protocol,
            constrained_decoding=self.best_protocol == "json",
        )


async def calibrate(
    client: ModelClient,
    *,
    max_context: int = 16384,
    quick: bool = False,
    seed: int = 7,
    progress: Callable[[str], None] | None = None,
) -> Calibration:
    say = progress or (lambda _msg: None)
    rng = random.Random(seed)
    result = Calibration(client.profile.model, client.profile.endpoint)
    limit = min(max_context, 4096) if quick else max_context

    # 1. how much context does the model really use?
    for size in [s for s in NEEDLE_SIZES if s <= limit]:
        say(f"context test at {size} tokens")
        hits = 0
        for depth in DEPTHS:
            hits += await needle_probe(client, size, depth, rng)
        result.recall[size] = hits / len(DEPTHS)
        if result.recall[size] >= RECALL_TO_PASS:
            result.usable_tokens = size
        else:
            break  # bigger sizes will not do better
    if result.usable_tokens == 0:
        smallest = min([s for s in NEEDLE_SIZES if s <= limit] or [NEEDLE_SIZES[0]])
        result.warnings.append(
            f"the model lost a fact at only {smallest} tokens. The server may be cutting the "
            "prompt short: raise its context length (Ollama: Settings > Context length, or "
            "OLLAMA_CONTEXT_LENGTH=16384 ollama serve)."
        )

    # 2. which way of calling tools works best?
    registry = build_default_registry()
    total_tokens, total_seconds = 0, 0.0
    fidelity_hits: list[bool] = []
    for protocol in PROTOCOLS:
        say(f"tool-calling test: {protocol}")
        passed = 0
        reasons: list[str] = []
        for case in TOOL_CASES:
            started = time.monotonic()
            ok, tokens, detail = await tool_probe(client, protocol, case, registry)
            total_seconds += time.monotonic() - started
            total_tokens += tokens
            passed += ok
            if case.fidelity:
                fidelity_hits.append(ok)
            if not ok:
                reasons.append(f"{case.tool}: {detail}")
        result.protocol_scores[protocol] = passed / len(TOOL_CASES)
        result.failures[protocol] = reasons
    best = max(PROTOCOLS, key=lambda p: (result.protocol_scores[p], -PROTOCOLS.index(p)))
    result.best_protocol = best
    result.fidelity = sum(fidelity_hits) / len(fidelity_hits) if fidelity_hits else 0.0
    if total_seconds > 0 and total_tokens > 0:
        result.tokens_per_second = round(total_tokens / total_seconds, 1)
    if result.protocol_scores[best] == 0:
        result.warnings.append("no tool-calling mode worked at all; try a different model")
    elif result.protocol_scores[best] < 0.75:
        result.warnings.append(
            f"even the best tool-calling mode ({best}) scored only "
            f"{result.protocol_scores[best]:.0%}; expect repairs and retries"
        )
    return result
