"""Tool definitions, and calls with good and bad arguments."""

import json

import pytest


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
    ],
)
def test_bad_tool_calls_return_readable_errors(day, name, args, message):
    text = day.call(name, args)
    assert text.startswith("Error:") and message in text


def test_unknown_provider_lists_the_known_ones(day):
    with pytest.raises(ValueError, match="anthropic, openai, openai-responses, mistral or gemini"):
        day.tools("nope")
