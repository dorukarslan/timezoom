"""The tools a model can call: definitions for each provider, and execution."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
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


def _time(meaning: str) -> JsonObject:
    formats = "ISO-8601, 'start+30m', 'end-2h', or HH:MM if the data covers a single day"
    return {"type": "string", "description": f"{meaning}. {formats}."}


_SIGNALS: JsonObject = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Signal names. Omit for all signals; naming fewer gives more time detail.",
}

TOOLS = (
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
            "Look closer at a time window. Narrower windows and fewer signals reveal more detail; "
            "small windows return every raw sample exactly."
        ),
        properties={"start": _time("Window start"), "end": _time("Window end"), "signals": _SIGNALS},
        required=("start", "end"),
    ),
    ToolSpec(
        name="ts_find",
        method="find",
        description=(
            "List every interval where a signal meets a condition, checked against all raw samples. "
            "Use this for 'when', 'how often' and 'how long' questions instead of reading tables. "
            "Missing data is not a value to search for: data gaps are listed by ts_overview and ts_zoom."
        ),
        properties={
            "signal": {"type": "string", "description": "Signal name."},
            "op": {"type": "string", "enum": list(OPERATORS)},
            "value": {"type": "string", "description": "Number, or state name for state signals."},
            "min_duration": {"type": "number", "description": "Ignore shorter intervals (seconds)."},
            "start": _time("Optional window start"),
            "end": _time("Optional window end"),
        },
        required=("signal", "op", "value"),
    ),
    ToolSpec(
        name="ts_compare",
        method="compare",
        description=(
            "Compare a window with a baseline window and rank signals by how much they shifted. "
            "Use this for 'is this normal?' questions."
        ),
        properties={
            "start": _time("Window start"),
            "end": _time("Window end"),
            "baseline_start": _time("Baseline start"),
            "baseline_end": _time("Baseline end"),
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


def definitions(provider: str) -> list[JsonObject]:
    """All tools in the format that a provider's API expects."""
    if provider not in _PROVIDER_FORMATS:
        *others, last = _PROVIDER_FORMATS
        raise ValueError(f"unknown provider '{provider}'. Use {', '.join(others)} or {last}")
    return [_PROVIDER_FORMATS[provider](tool) for tool in TOOLS]


def run(target: object, name: str, arguments: Mapping[str, Any] | str | None) -> str:
    """Validate a model's tool call and run it on ``target``, usually a ``Lens``.

    Raises ``LensError`` with an explanation the model can act on.
    """
    tool = next((tool for tool in TOOLS if tool.name == name), None)
    if tool is None:
        raise LensError(f"unknown tool '{name}'. Available: {', '.join(tool.name for tool in TOOLS)}")
    return getattr(target, tool.method)(**_validate(tool, _decode(arguments)))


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
