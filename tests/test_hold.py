"""Signals that are recorded only when they change."""

import numpy as np
import pytest

from timezoom import Lens

HOUR = ("1970-01-01T00:00", "1970-01-01T01:00")


@pytest.fixture
def home():
    return Lens(
        {"door": ([0, 100, 160], ["closed", "open", "closed"]), "temp": ([0, 900, 2700], [10, 20, 10])},
        hold=True,
        period=HOUR,
    )


def test_statistics_are_weighted_by_time(home):
    door, temp = home.overview().splitlines()[1:3]
    assert "n=3, each value lasts until the next; states closed 98%, open 2%; 2 changes" in door
    assert "mean 15;" in temp and "no data" not in temp + door


def test_intervals_end_at_the_next_change(home):
    assert "00:01:40|00:02:40|1m" in home.find("door", "==", "open")
    assert "00:15|00:45|30m|20" in home.find("temp", ">", 15)


def test_window_begins_with_the_value_in_effect(home):
    text = home.zoom("start+20m", "start+21m", ["temp"])
    assert "0 samples" in text and "from before this window" in text and text.endswith("+0|20")
    assert "temp|20 @00:15" in home.at("start+40m")


def test_missing_value_ends_the_last_one():
    lens = Lens({"x": ([0, 600, 1200], [1, None, 2])}, hold=["x"], period=HOUR)
    assert "1 data gap(s): 00:10-00:20 (10m)" in lens.overview()
    assert "x|no data" in lens.at("start+15m") and "x|1 @" in lens.at("start+5m")
    assert "00:00|00:10|10m" in lens.find("x", "==", 1)


def test_change_at_the_very_end_does_not_distort_a_comparison():
    lens = Lens({"x": ([0, 600, 1200], [5, 7, 9])}, hold=True, period=HOUR)
    assert "baseline constant" in lens.compare("start+10m", "end", "start", "start+10m")


@pytest.mark.parametrize("seed", range(20))
def test_same_as_writing_out_every_second(seed):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.choice(3600, 20, replace=False))
    times[0] = 0
    values = rng.normal(size=20).round(2)
    dense = np.repeat(values, np.diff(times, append=3600))
    held = Lens({"x": (times, values)}, hold=True, period=HOUR, budget=3000)
    written_out = Lens({"x": (range(3600), dense)}, budget=3000)
    mean = f"mean {dense.mean():.2f}".rstrip("0")
    assert mean in held.overview() and mean in written_out.overview()
    assert held.find("x", ">", 0).count("\n") == written_out.find("x", ">", 0).count("\n")


def test_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="hold given for unknown signals"):
        Lens({"x": ([0], [1])}, hold=["y"])
