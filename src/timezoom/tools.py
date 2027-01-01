"""The tools a model can call: definitions for each provider, and execution."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .conditions import OPERATORS
from .errors import LensError

JsonObject = dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    """A provider-neutral tool. ``method`` names the ``Lens`` method that runs it."""

    name: str
    method: str
    description: str
    properties: JsonObject
    required: tuple[str, ...] = ()

    @property
    def schema(self) -> JsonObject:
        schema: JsonObject = {"type": "object", "properties": deepcopy(self.properties)}
        if self.required:
            schema["required"] = list(self.required)
        return schema


_SIGNALS: JsonObject = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Signal names. Omit for all signals; naming fewer gives more detail.",
}


def describe_tools(examples: str, duration_unit: str, period: str | None = None) -> tuple[ToolSpec, ...]:
    """The tools, in the words of one kind of axis.

    ``examples`` lists the time expressions that a model may write. ``period`` is what the data covers: a
    model that is asked about "14:30" and does not know the date makes one up.
    """
    covered = f" The data covers {period}." if period else ""

    def moment(meaning: str) -> JsonObject:
        return {"type": "string", "description": f"{meaning}. {examples[0].upper()}{examples[1:]}."}

    return (
        ToolSpec(
            name="ts_overview",
            method="overview",
            description=(
                "Exact statistics per signal, with the times of its minimum and maximum, its data gaps and "
                "missing values, and a timeline of the whole recording. Call this first."
            ),
            properties={"signals": _SIGNALS},
        ),
        ToolSpec(
            name="ts_zoom",
            method="zoom",
            description=(
                "Look closer at a window. Narrower windows and fewer signals reveal more detail; "
                f"small windows return every raw sample exactly.{covered}"
            ),
            properties={"start": moment("Window start"), "end": moment("Window end"), "signals": _SIGNALS},
            required=("start", "end"),
        ),
        ToolSpec(
            name="ts_find",
            method="find",
            description=(
                "List every interval where a signal meets a condition, checked against all raw samples. "
                "Use this for 'when', 'how often' and 'how long' questions instead of reading tables. "
                f"Missing data is not a value to search for: overviews and zooms list data gaps.{covered}"
            ),
            properties={
                "signal": {"type": "string", "description": "Signal name."},
                "op": {"type": "string", "enum": list(OPERATORS)},
                "value": {"type": "string", "description": "Number, or state name for state signals."},
                "min_duration": {
                    "type": "number",
                    "description": f"Ignore shorter intervals ({duration_unit}).",
                },
                "start": moment("Window start"),
                "end": moment("Window end"),
            },
            required=("signal", "op", "value"),
        ),
        ToolSpec(
            name="ts_at",
            method="at",
            description=(
                "The value of every signal at one moment. Use this for 'what was X when Y was highest?' "
                "questions: time 'max Y' finds that moment itself, so do not read it from a timeline."
                f"{covered}"
            ),
            properties={
                "time": {"type": "string", "description": f"'max <signal>', 'min <signal>', or: {examples}."},
                "signals": {**_SIGNALS, "description": "Signal names. Omit for all signals."},
            },
            required=("time",),
        ),
        ToolSpec(
            name="ts_compare",
            method="compare",
            description=(
                "Compare a window with a baseline window and rank signals by how much they shifted. "
                f"Use this for 'is this normal?' questions.{covered}"
            ),
            properties={
                "start": moment("Window start"),
                "end": moment("Window end"),
                "baseline_start": moment("Baseline start"),
                "baseline_end": moment("Baseline end"),
                "signals": _SIGNALS,
            },
            required=("start", "end", "baseline_start", "baseline_end"),
        ),
    )


def _anthropic(tool: ToolSpec) -> JsonObject:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.schema}


def _function(tool: ToolSpec) -> JsonObject:
    return {"name": tool.name, "description": tool.description, "parameters": tool.schema}


def _openai_chat(tool: ToolSpec) -> JsonObject:
    return {"type": "function", "function": _function(tool)}


def _openai_responses(tool: ToolSpec) -> JsonObject:
    return {"type": "function", **_function(tool), "strict": False}


# To support another provider, add its format here.
_PROVIDER_FORMATS: dict[str, Callable[[ToolSpec], JsonObject]] = {
    "anthropic": _anthropic,
    "openai": _openai_chat,
    "openai-responses": _openai_responses,
    "mistral": _openai_chat,
    "gemini": _function,
}


def definitions(tools: Sequence[ToolSpec], provider: str) -> list[JsonObject]:
    """Tools in the format that a provider's API expects."""
    if provider not in _PROVIDER_FORMATS:
        *others, last = _PROVIDER_FORMATS
        raise ValueError(f"unknown provider '{provider}'. Use {', '.join(others)} or {last}")
    return [_PROVIDER_FORMATS[provider](tool) for tool in tools]


class Toolbox(ABC):
    """Something whose methods a model can call as tools."""

    @property
    @abstractmethod
    def tool_specs(self) -> tuple[ToolSpec, ...]:
        """The tools, independent of any provider."""

    def tools(self, provider: str = "openai") -> list[JsonObject]:
        """Tool definitions for 'anthropic', 'openai', 'openai-responses', 'mistral' or 'gemini'."""
        return definitions(self.tool_specs, provider)

    def call(self, name: str, arguments: Mapping[str, Any] | str | None = None) -> str:
        """Run a tool call from a model. Bad arguments come back as text, not exceptions."""
        try:
            return self.run_tool(name, arguments)
        except LensError as error:
            return f"Error: {error}"

    def run_tool(self, name: str, arguments: Mapping[str, Any] | str | None) -> str:
        """Like ``call``, but raises ``LensError`` with an explanation the model can act on."""
        tool = next((tool for tool in self.tool_specs if tool.name == name), None)
        if tool is None:
            available = ", ".join(tool.name for tool in self.tool_specs)
            raise LensError(f"unknown tool '{name}'. Available: {available}")
        return getattr(self, tool.method)(**_validate(tool, _decode(arguments)))


def _decode(arguments: Mapping[str, Any] | str | None) -> JsonObject:
    """Some SDKs pass parsed arguments, others a JSON string. Null means "not given"."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError as error:
            raise LensError(f"arguments are not valid JSON ({error})") from None
    if arguments is None:
        return {}
    if not isinstance(arguments, Mapping):
        raise LensError("arguments must be a JSON object")
    return {name: value for name, value in arguments.items() if value is not None}


def _validate(tool: ToolSpec, arguments: JsonObject) -> JsonObject:
    if unknown := sorted(set(arguments) - set(tool.properties)):
        raise LensError(f"unknown argument(s) {', '.join(unknown)}. Allowed: {', '.join(tool.properties)}")
    if missing := [name for name in tool.required if name not in arguments]:
        raise LensError(f"missing argument(s) {', '.join(missing)}")
    return {name: _convert(name, value, tool.properties[name]["type"]) for name, value in arguments.items()}


def _convert(name: str, value: Any, expected: str) -> Any:
    """Check one argument. Scalars may stand in for text: models write 90 as well as "90"."""
    if expected == "array":
        items = value if isinstance(value, (list, tuple)) else [value]
        if not all(isinstance(item, str) for item in items):
            raise LensError(f"{name} must be a list of names")
        return list(items)
    if isinstance(value, (Mapping, list, tuple)):
        raise LensError(f"{name} must be a single value")
    if expected != "number":
        return value
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise LensError(f"{name} must be a number") from None
