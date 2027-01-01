"""Numbered steps instead of times."""

import numpy as np
import pandas as pd
import pytest

from timezoom import Lens


@pytest.fixture
def run():
    loss = np.linspace(1, 0, 5001)
    loss[3000:3010] = 9
    return Lens(pd.DataFrame({"loss": loss}), precision=3)


def test_answers_speak_of_steps(run):
    overview = run.overview()
    assert overview.startswith("step 0 to 5000 (5000 steps)") and "max 9 @3000" in overview
    assert "3000|3009|9 steps|9" in run.find("loss", ">", 2)
    assert "At step 3000, max of loss: 9" in run.at("max loss")
    assert "1970" not in overview + run.zoom(10, 20) + run.compare(0, 100, 200, 300)


@pytest.mark.parametrize("start, end", [(4990, 5000), ("4990", "end"), ("end-10", "start + 5000")])
def test_positions(run, start, end):
    assert run.zoom(start, end) == run.zoom("end-10", "end")


def test_tools_describe_steps(run):
    find = next(tool for tool in run.tool_specs if tool.name == "ts_find")
    assert "step number" in find.properties["start"]["description"]
    assert "steps" in find.properties["min_duration"]["description"]
    assert run.call("ts_zoom", {"start": "10:00", "end": "end"}).startswith("Error: cannot read step")


def test_logged_steps_need_the_axis():
    logged = pd.DataFrame({"loss": [3, 2, 1]}, index=[100, 200, 300])
    with pytest.raises(TypeError, match="axis='step'"):
        Lens(logged)
    assert "every ~100 steps" in Lens(logged, axis="step").overview()
    with pytest.raises(TypeError, match="whole numbers"):
        Lens({"x": ([0.5], [1])}, axis="step")


def test_steps_with_held_values():
    lens = Lens({"lr": ([0, 100], [0.1, 0.01])}, axis="step", hold=True, period=(0, 200))
    assert "mean 0.055" in lens.overview() and "0|100|100 steps|0.1" in lens.find("lr", ">", 0.05)


@pytest.mark.parametrize(
    "times",
    [
        ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"],
        ["2026-01-01 00:00", None],
        pd.to_datetime(["2026-01-01", "2026-01-02"]),
        pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
    ],
)
def test_forgotten_time_index_is_an_error(times):
    with pytest.raises(TypeError, match="DatetimeIndex, but column 'when'"):
        Lens(pd.DataFrame({"x": [1, 2], "when": times}))


def test_epoch_column_is_recognised_by_its_name():
    data = pd.DataFrame({"Timestamp": [1767225600, 1767225601], "x": [1, 2]})
    with pytest.raises(TypeError, match="unit='s'"):
        Lens(data)
    assert "step 0 to 1" in Lens(data, axis="step").overview()
