"""Tool definitions, and calls with good and bad arguments."""

import itertools
import json

import pytest

from timezoom import Lens


@pytest.mark.parametrize("provider", ["anthropic", "openai", "openai-responses", "mistral", "gemini"])
def test_tool_definitions(day, provider):
    names = [t.get("name") or t["function"]["name"] for t in day.tools(provider)]
    assert names == ["ts_overview", "ts_zoom", "ts_find", "ts_at", "ts_compare"]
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
        ("ts_at", {"time": "2026-03-02"}, "add a time"),
        ("ts_at", {"time": "20:00"}, "outside the data"),
        ("ts_at", {"time": "max ignition"}, "state signal"),
        ("ts_at", {"time": "max rpm"}, "Available: speed"),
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
        "max speed",
        "2026-02-30",
        "9999-12-31",
        "nan",
        10**400,
        [],
        [None],
        {},
        {"a": 1},
    ]
    for tool in day.tool_specs:
        for first, second in itertools.product(odd, repeat=2):
            arguments = {name: first if i % 2 else second for i, name in enumerate(tool.properties)}
            assert isinstance(day.call(tool.name, arguments), str)


def test_common_variations_are_understood(day):
    exact = day.call("ts_find", {"signal": "ignition", "op": "==", "value": "off"})
    varied = day.call("ts_find", {"signal": "Ignition", "op": "=", "value": "off"})
    assert varied == exact
    assert day.call("ts_overview", {"signals": ["SPEED", "speed"]}) == day.overview(["speed"])


def test_names_that_differ_only_in_case_are_not_mixed_up():
    lens = Lens({"T": (range(3), [1, 1, 1]), "t": (range(3), [2, 2, 2]), "gear": (range(3), ["P", "p", "D"])})
    assert "constant 1" in lens.overview(["T"]) and "constant 2" in lens.overview(["t"])
    assert "1 interval(s)" in lens.find("gear", "==", "p") and "1 interval(s)" in lens.find("gear", "==", "d")


def test_tools_say_which_period_the_data_covers(day):
    period = "The data covers 2026-03-02 08:00:00 to 2026-03-02 15:59:59 (UTC, 7h59m)."
    for tool in day.tool_specs:
        assert (period in tool.description) == (tool.name != "ts_overview")


@pytest.mark.parametrize(
    "name, arguments",
    [("ts_at", {"time": "2023-10-05T10:31"}), ("ts_zoom", {"start": "2023-10-05", "end": "2023-10-05"})],
)
def test_made_up_date_is_answered_with_the_real_one(day, name, arguments):
    text = day.call(name, arguments)
    assert text.startswith("Error") and "The data covers 2026-03-02 08:00:00" in text
    assert "Call the tool again with a time in this period" in text
