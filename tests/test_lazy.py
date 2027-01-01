"""Data that is loaded when the model asks."""

from datetime import datetime, timezone

import numpy as np
import pytest
import vehicle_day

from timezoom import LazyLens, LensError
from timezoom.langchain import langchain_tools

FRAME = vehicle_day.make().tz_localize("UTC")
DAY = {"start": "2026-03-02", "end": "2026-03-02"}


class Database:
    def __init__(self):
        self.queries = []

    def load(self, signals, start, end, vehicle_id):
        self.queries.append((signals, start, end))
        if vehicle_id == "broken":
            raise RuntimeError("password=secret")
        if vehicle_id != "bus7":
            raise LensError(f"unknown vehicle '{vehicle_id}'")
        return FRAME.loc[start:end, signals]


@pytest.fixture
def database():
    return Database()


@pytest.fixture
def lazy(database):
    return LazyLens(
        database.load,
        params={"vehicle_id": "Vehicle id"},
        signals=list(FRAME.columns),
        units=vehicle_day.UNITS,
        now=lambda: datetime(2026, 3, 2, 16, tzinfo=timezone.utc),
    )


def test_answers_equal_those_of_a_lens(lazy, day):
    window = "2026-03-02T10:30", "2026-03-02T10:37"
    baseline = "2026-03-02T09:00", "2026-03-02T09:20"
    assert lazy.zoom(*window, vehicle_id="bus7") == day.zoom(*window)
    assert lazy.compare(*window, *baseline, vehicle_id="bus7") == day.compare(*window, *baseline)
    found = lazy.find("motor_temp", ">", 90, *window, vehicle_id="bus7")
    assert found == day.find("motor_temp", ">", 90, start=window[0], end=window[1])
    at = lazy.at("max motor_temp", *window, ["speed"], vehicle_id="bus7")
    assert at == day.at("max motor_temp", ["speed"])


def test_only_what_is_needed_is_loaded(lazy, database):
    lazy.compare(
        "2026-03-02T15:00", "now", "2026-03-02T09:00", "2026-03-02T09:20", ["Speed"], vehicle_id="bus7"
    )
    (names, start, end), (_, usual_start, usual_end) = database.queries
    assert names == ["speed"] and (end - start).seconds == 3600 and (usual_end - usual_start).seconds == 1200


def test_overlapping_windows_are_loaded_once(lazy, database, day):
    windows = "2026-03-02T10:30", "2026-03-02T10:37", "2026-03-02T10:00", "2026-03-02T10:35"
    assert lazy.compare(*windows, vehicle_id="bus7") == day.compare(*windows)
    assert len(database.queries) == 1


def test_silence_is_measured_against_the_request(lazy):
    text = lazy.zoom("2026-03-02T06:00", "now", vehicle_id="bus7")
    assert "no data before 08:00:00 (2h)" in text


def test_tools_ask_for_params_and_a_period(lazy):
    specs = {tool.name: tool for tool in lazy.tool_specs}
    assert list(specs) == ["ts_zoom", "ts_find", "ts_at", "ts_compare"]
    assert all({"vehicle_id", "start", "end"} <= set(tool.required) for tool in specs.values())
    assert "motor_temp" in specs["ts_find"].properties["signal"]["description"]
    tool = next(tool for tool in langchain_tools(lazy) if tool.name == "ts_zoom")
    assert tool.invoke({"vehicle_id": "bus7", **DAY}) == lazy.zoom(**DAY, vehicle_id="bus7")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"vehicle_id": "x"}, "Error: unknown vehicle 'x'"),
        ({"vehicle_id": None}, "Error: missing argument(s) vehicle_id"),
        ({"signals": ["rpm"]}, "Available: speed"),
        ({"start": "14:00"}, "'14:00' needs a date"),
        ({"start": "start"}, "cannot use 'start' here"),
        ({"start": "now-9999999w"}, "too far away"),
        ({"start": "now+1h", "end": "now+2h"}, "in the future"),
        ({"start": "now", "end": "now-1h"}, "end is before start"),
        ({"start": "2026-03-01", "end": "2026-03-01"}, "No data was recorded: 2026-03-01"),
    ],
)
def test_requests_that_cannot_be_answered(lazy, changes, message):
    assert message in lazy.call("ts_zoom", {"vehicle_id": "bus7", **DAY, **changes})


def test_internal_errors_are_logged_and_not_shown(lazy, caplog):
    text = lazy.call("ts_zoom", {"vehicle_id": "broken", **DAY})
    assert text.startswith("Error: the data could not be loaded") and "secret" not in text
    assert "loading time series failed" in caplog.text


def test_too_many_samples_are_refused(database):
    lazy = LazyLens(database.load, params={"vehicle_id": ""}, signals=["speed"], max_samples=1000)
    assert "more than 1,000 samples" in lazy.call("ts_zoom", {"vehicle_id": "bus7", **DAY})


def test_signal_without_data_is_mentioned():
    lazy = LazyLens(lambda signals, start, end: {"a": ([start], [1])}, signals=["a", "b"])
    assert "b: no samples" in lazy.zoom("now-1h", "now")
    assert "No samples" in lazy.find("b", ">", 0, "now-1h", "now")


def test_states_of_separate_windows_are_compared_by_name():
    def load(signals, start, end):
        times = [start.timestamp() + i for i in range(10)]
        return {"gear": (times, ["P"] * 10 if start.hour == 8 else ["D"] * 9 + ["P"])}

    lazy = LazyLens(load)
    text = lazy.compare("2026-03-02T10:00", "2026-03-02T10:01", "2026-03-02T08:00", "2026-03-02T08:01")
    assert "gear|share of 'D': 0%" in text and "-> 90%" in text


def test_params_must_not_replace_arguments():
    with pytest.raises(ValueError, match="already arguments"):
        LazyLens(lambda **_: {}, params={"start": "x"})


def test_held_signal_starts_with_the_sample_before_the_period():
    lazy = LazyLens(
        lambda signals, start, end: {"door": ([start.timestamp() - 500], ["open"])}, hold=["door"]
    )
    assert "door|open" in lazy.at("now-5m", "now-10m", "now") and "no data" not in lazy.zoom("now-1h", "now")


def test_empty_answer_of_the_database():
    lazy = LazyLens(lambda signals, start, end: {"a": (np.array([]), np.array([]))})
    assert lazy.zoom("now-1h", "now").startswith("No data was recorded")


@pytest.mark.parametrize("option", [{"hold": ["Gear"]}, {"units": {"Gear": "x"}}, {"precision": {"Gear": 1}}])
def test_misspelled_options_are_rejected(option):
    with pytest.raises(ValueError, match="unknown signals"):
        LazyLens(lambda signals, start, end: {}, signals=["gear"], **option)


def test_options_follow_names_when_the_signals_are_not_listed():
    def load(signals, start, end):
        return {"gear": ([start.timestamp()], ["D"])}

    lazy = LazyLens(load, hold=["Gear", "other"], units={"GEAR": "pos"})
    assert "total 1h" in lazy.find("gear", "==", "D", "now-1h", "now")
    assert "gear [pos]" in lazy.zoom("now-1h", "now", ["gear"]) or "gear[pos]" in lazy.zoom("now-1h", "now")


@pytest.mark.parametrize("name", [5, True, {"a": 1}, [None]])
def test_odd_signal_names_return_an_error_text(lazy, name):
    arguments = {"vehicle_id": "bus7", **DAY, "signal": name, "op": ">", "value": 1}
    assert lazy.call("ts_find", arguments).startswith("Error")


def test_empty_signal_name_does_not_crash():
    lazy = LazyLens(lambda signals, start, end: {"gear": ([start.timestamp()], ["D"])})
    arguments = {"signal": "", "op": ">", "value": 1, "start": "now-1h", "end": "now"}
    assert "No samples" in lazy.call("ts_find", arguments)


@pytest.mark.parametrize(
    "units", [{"temp": "C", "Temp": "F"}, {"Temp": "F", "temp": "C"}, {"Temp": "F"}, {"temp": "C"}]
)
def test_options_are_not_mixed_up_when_names_differ_only_in_case(units):
    def load(signals, start, end):
        return {name: ([start.timestamp()], [1.26]) for name in signals}

    lazy = LazyLens(load, signals=["temp", "Temp"], units=units, precision=dict.fromkeys(units, 1))
    for name in ("temp", "Temp"):
        unit, value = (f"[{units[name]}]", "1.3") if name in units else ("", "1.26")
        text = lazy.zoom("now-1h", "now", [name])
        assert f"|{name}{unit}\n" in text and text.endswith(f"|{value}")


def test_signal_without_data_is_not_replaced_by_a_similar_name():
    def load(signals, start, end):
        return {"temp": ([start.timestamp()], [1])}

    lazy = LazyLens(load, signals=["temp", "Temp"])
    assert "Temp: no samples" in lazy.zoom("now-1h", "now", ["temp", "Temp"])
    assert "No samples" in lazy.find("Temp", ">", 0, "now-1h", "now")


def test_database_may_return_names_in_another_case():
    def load(signals, start, end):
        return {name.lower(): ([start.timestamp()], ["D"]) for name in signals}

    lazy = LazyLens(load, signals=["Gear"], hold=["Gear"], units={"Gear": "pos"})
    assert "total 1h" in lazy.find("gear", "==", "D", "now-1h", "now")
    assert "|Gear[pos]\n" in lazy.zoom("now-1h", "now")


@pytest.mark.parametrize(
    "columns, answer",
    [
        ({"temp": 1, "TEMP": 99}, "temp|1"),
        ({"TEMP": 99, "temp": 1}, "temp|1"),
        ({"TEMP": 1}, "temp|1"),
        ({"TEMP": 99, "Temp": 98}, "temp|no data"),
    ],
)
def test_extra_columns_never_stand_in_for_a_signal(columns, answer):
    def load(signals, start, end):
        return {name: ([start.timestamp()], [value]) for name, value in columns.items()}

    lazy = LazyLens(load, signals=["temp"], hold=["temp"])
    assert lazy.at("now", "now-1h", "now", ["temp"]).splitlines()[-1].split(" @")[0] == answer


@pytest.mark.parametrize("stopped", ["a", "b"])
def test_sensor_that_stopped_before_the_period(stopped):
    def load(signals, start, end):  # returns more than it was asked for
        minutes = np.arange(2 * 24 * 60) * 60 + 1772323200  # 1 and 2 March 2026
        return {name: (minutes[:600] if name == stopped else minutes,) * 2 for name in ("a", "b")}

    lazy = LazyLens(load, now=lambda: datetime(2026, 3, 3, tzinfo=timezone.utc))
    assert f"{stopped}: no samples" in lazy.zoom("now-6h", "now")
    assert "No samples" in lazy.find(stopped, ">", 0, "now-6h", "now")
