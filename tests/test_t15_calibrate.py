from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from pablo.calibrate.probes import TOOL_CASES, build_haystack, needle_probe, tool_probe
from pablo.calibrate.profile_io import dump_profiles, model_card, write_profile
from pablo.calibrate.runner import Calibration, calibrate
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage
from pablo.models.profiles import load_profiles


class SimulatedModel:
    """A model with a known context limit and known tool-calling skills."""

    def __init__(self, limit: int, native: bool = True, json_ok: bool = True, text_ok: bool = True):
        self.profile = ModelProfile("sim", "http://sim/v1", "sim-model")
        self.limit, self.skill = limit, {"native": native, "json": json_ok, "text": text_ok}
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text) / 3.2))

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self.calls += 1
        user = messages[-1].content
        if "secret code word" in user and "Question" in user:
            tokens = int(sum(len(m.content) for m in messages) / 3.2)
            found = re.search(r"secret code word is (\S+?)\.", user)
            text = found.group(1) if found and tokens <= self.limit else "I do not know"
            return ModelResponse(text, [], Usage(tokens, 5), "stop")
        case = next(c for c in TOOL_CASES if c.instruction == user)
        protocol = "native" if tools is not None else "json" if json_schema is not None else "text"
        if not self.skill[protocol]:
            return ModelResponse("Sure, I will do that.", [], Usage(10, 5), "stop")
        args = {k: v for k, (_, v) in case.expect.items()}
        if protocol == "native":
            return ModelResponse("", [ToolCall("c1", case.tool, args)], Usage(10, 10), "tool_calls")
        if protocol == "json":
            return ModelResponse(
                json.dumps({"tool": case.tool, "args": args}), [], Usage(10, 10), "stop"
            )
        return ModelResponse(
            f"ACTION: {case.tool}\nARGS: {json.dumps(args)}", [], Usage(10, 10), "stop"
        )


def test_haystack_size_depth_and_determinism() -> None:
    text, word = build_haystack(2000, 0.5, random.Random(1))
    assert 1500 < len(text) / 3.2 < 2600
    lines = text.splitlines()
    needle_at = next(i for i, ln in enumerate(lines) if word in ln)
    assert abs(needle_at / len(lines) - 0.5) < 0.05
    assert build_haystack(2000, 0.5, random.Random(1)) == (text, word)
    assert build_haystack(2000, 0.5, random.Random(2))[1] != word


async def test_needle_probe_depends_on_the_context_limit() -> None:
    assert await needle_probe(SimulatedModel(5000), 2048, 0.5, random.Random(1))
    assert not await needle_probe(SimulatedModel(1000), 2048, 0.5, random.Random(1))


async def test_tool_probe_checks_name_arguments_and_values() -> None:
    good = await tool_probe(SimulatedModel(9999), "native", TOOL_CASES[1])
    assert good[0] and good[2] == "ok"
    bad = await tool_probe(SimulatedModel(9999, native=False), "native", TOOL_CASES[1])
    assert not bad[0] and "no usable tool call" in bad[2]

    class WrongPath(SimulatedModel):
        async def complete(self, messages, tools=None, json_schema=None):  # type: ignore[no-untyped-def]
            return ModelResponse(
                "",
                [ToolCall("c", "read_file", {"path": "my_docs/Final_Report.txt"})],
                Usage(1, 1),
                "tool_calls",
            )

    fidelity_case = next(c for c in TOOL_CASES if c.fidelity)
    wrong = await tool_probe(WrongPath(9999), "native", fidelity_case)
    assert not wrong[0] and "wrong argument values" in wrong[2]


async def test_finds_the_real_usable_context_and_best_protocol() -> None:
    cal = await calibrate(SimulatedModel(limit=6000), max_context=16384)
    assert cal.recall == {2048: 1.0, 4096: 1.0, 8192: 0.0}  # stops at the first failure
    assert cal.usable_tokens == 4096 and cal.working_context == int(4096 * 0.9)
    assert cal.protocol_scores == {"native": 1.0, "json": 1.0, "text": 1.0}
    assert cal.best_protocol == "native"  # ties go to the preferred order
    assert cal.fidelity == 1.0 and cal.tokens_per_second is not None and not cal.warnings


async def test_picks_the_protocol_that_actually_works() -> None:
    cal = await calibrate(
        SimulatedModel(5000, native=False, json_ok=True, text_ok=False), quick=True
    )
    assert cal.protocol_scores == {"native": 0.0, "json": 1.0, "text": 0.0}
    assert cal.best_protocol == "json"
    profile = cal.to_profile(ModelProfile("base", "http://x/v1", "m"), name="tuned")
    assert (
        profile.tool_protocol == "json" and profile.constrained_decoding and profile.name == "tuned"
    )


async def test_quick_mode_limits_the_context_sizes() -> None:
    cal = await calibrate(SimulatedModel(99999), quick=True, max_context=32768)
    assert max(cal.recall) == 4096
    full = await calibrate(SimulatedModel(99999), max_context=16384)
    assert max(full.recall) == 16384 and full.usable_tokens == 16384


async def test_warns_when_the_server_cuts_the_prompt_short() -> None:
    cal = await calibrate(SimulatedModel(limit=500), quick=True)
    assert cal.usable_tokens == 0 and cal.working_context is None
    assert any("OLLAMA_CONTEXT_LENGTH" in w for w in cal.warnings)
    base = ModelProfile("b", "http://x/v1", "m", context_window=4096, working_context=3000)
    assert cal.to_profile(base).working_context == 3000  # unchanged when nothing was measured


async def test_warns_when_no_tool_mode_works() -> None:
    cal = await calibrate(SimulatedModel(5000, False, False, False), quick=True)
    assert cal.best_protocol == "native" and any("no tool-calling mode" in w for w in cal.warnings)
    assert cal.fidelity == 0.0


async def test_progress_messages_are_reported() -> None:
    seen: list[str] = []
    await calibrate(SimulatedModel(5000), quick=True, progress=seen.append)
    assert any("context test" in m for m in seen) and any("native" in m for m in seen)


def test_profiles_toml_round_trip_with_awkward_names(tmp_path: Path) -> None:
    path = tmp_path / ".pablo" / "profiles.toml"
    first = ModelProfile(
        "qwen3:4b",
        "http://localhost:11434/v1",
        "qwen3:4b",
        working_context=3686,
        tool_protocol="json",
    )
    other = ModelProfile(
        "simple_name", "http://h/v1", "m2", temperature=0.5, constrained_decoding=True
    )
    write_profile(path, first)
    write_profile(path, other)
    write_profile(
        path,
        ModelProfile("qwen3:4b", "http://localhost:11434/v1", "qwen3:4b", working_context=1234),
    )
    loaded = load_profiles(path)
    assert set(loaded) == {"qwen3:4b", "simple_name"}
    assert loaded["qwen3:4b"].working_context == 1234 and loaded["simple_name"].constrained_decoding
    assert loaded["simple_name"].temperature == 0.5
    assert '["qwen3:4b"]' in path.read_text() and "[simple_name]" in path.read_text()
    assert (tmp_path / ".pablo" / ".gitignore").exists()
    assert dump_profiles({}) == "\n"


async def test_model_card_has_the_key_numbers() -> None:
    cal = await calibrate(SimulatedModel(6000), max_context=16384)
    card = model_card(cal, cal.to_profile(ModelProfile("b", "http://x/v1", "sim-model")))
    assert "Usable context: **4096**" in card and "| 8192 | 0% |" in card
    assert "Tool-calling mode: **native**" in card and "# Model card: sim-model" in card
    assert isinstance(Calibration("m", "e").warnings, list)
