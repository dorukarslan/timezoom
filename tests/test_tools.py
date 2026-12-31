"""Tool definitions, and calls with good and bad arguments."""

import itertools
import json

import pytest

from timezoom.tools import TOOLS


@pytest.mark.parametrize("provider", ["anthropic", "openai", "openai-responses", "mistral", "gemini"])
def test_tool_definitions(day, provider):
    names = [t.get("name") or t["function"]["name"] for t in day.tools(provider)]
    assert names == ["ts_overview", "ts_zoom", "ts_find", "ts_compare"]
    json.dumps(day.tools(provider))


def test_tool_calls(day):
    args = {"signal": "motor_temp", "op": ">", "value": "90"}
    assert day.call("ts_find", args) == day.call("ts_find", json.dumps(args))
    assert "1 interval(s)" in day.call("ts_find", args)
    assert day.call("ts_overview") == day.overview()


@pytest.mark.parametrize(
    "name, args, message",
    [
        ("nope", {}, "unknown tool"),
        ("ts_zoom", {"start": "10:00"}, "missing argument(s) end"),
        ("ts_zoom", {"start": "10:00", "end": "banana"}, "cannot parse time"),
        ("ts_zoom", {"start": "11:00", "end": "10:00"}, "end is before start"),
        ("ts_zoom", {"start": "25:00", "end": "26:00"}, "hour"),
        ("ts_overview", {"signals": ["rpm"]}, "Available: speed"),
        ("ts_overview", {"path": "/etc"}, "unknown argument"),
        ("ts_find", {"signal": "speed", "op": "~", "value": "1"}, "unknown operator"),
        ("ts_find", {"signal": "speed", "op": ">", "value": "fast"}, "numeric"),
        ("ts_find", {"signal": "ignition", "op": ">", "value": "on"}, "use == or !="),
        ("ts_overview", "{bad", "not valid JSON"),
        ("ts_overview", "[1]", "JSON object"),
        ("ts_overview", {"signals": 5}, "list of names"),
        ("ts_overview", {"signals": [{"name": "speed"}]}, "list of names"),
        ("ts_find", {"signal": ["speed"], "op": ">", "value": "1"}, "signal must be a single value"),
        ("ts_find", {"signal": "speed", "op": [">"], "value": "1"}, "op must be a single value"),
        ("ts_find", {"signal": "speed", "op": ">", "value": "nan"}, "finite"),
        ("ts_find", {"signal": "speed", "op": ">", "value": 10**400}, "finite"),
        ("ts_find", {"signal": "speed", "op": ">", "value": 1, "min_duration": "inf"}, "min_duration"),
        ("ts_find", {"signal": "speed", "op": ">", "value": 1, "min_duration": "nan"}, "min_duration"),
        ("ts_find", {"signal": "speed", "op": ">", "value": 1, "min_duration": -5}, "min_duration"),
        ("ts_find", {"signal": "speed", "op": ">", "value": 1, "min_duration": "long"}, "min_duration"),
    ],
)
def test_bad_tool_calls_return_readable_errors(day, name, args, message):
    text = day.call(name, args)
    assert text.startswith("Error:") and message in text


def test_unknown_provider_lists_the_known_ones(day):
    with pytest.raises(ValueError, match="anthropic, openai, openai-responses, mistral or gemini"):
        day.tools("nope")


def test_no_argument_can_crash_a_call(day):
    odd = [
        5,
        -1.5,
        True,
        "",
        "start",
        "25:00",
        "end+9999999999d",
        "start+" + "9" * 400 + "w",
        "nan",
        10**400,
        [],
        [None],
        {},
        {"a": 1},
    ]
    for tool in TOOLS:
        for first, second in itertools.product(odd, repeat=2):
            arguments = {name: first if i % 2 else second for i, name in enumerate(tool.properties)}
            assert isinstance(day.call(tool.name, arguments), str)
