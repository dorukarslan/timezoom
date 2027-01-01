"""The values of all signals at one moment."""

import numpy as np
import pytest
import vehicle_day

from timezoom import Lens, LensError


@pytest.fixture
def mixed():
    return Lens(
        {
            "fast": (range(300), range(300)),
            "slow": ([0, 60, 120], [1.5, 2.5, 3.5]),
            "boot": ([10], ["ready"]),
        }
    )


def test_values_match_the_raw_samples(day):
    frame = vehicle_day.make()
    lowest = frame["pack_voltage"].idxmin()
    text = day.at("min pack_voltage")
    assert f"At {lowest:%Y-%m-%d %H:%M:%S} (UTC), min of pack_voltage: 303.7V" in text
    assert f"speed [km/h]|{frame['speed'][lowest]:g}\n" in text
    assert text == day.call("ts_at", {"time": "MIN Pack_Voltage"})


def test_last_sample_is_used_and_its_time_is_given(mixed):
    rows = mixed.at("start+70s").splitlines()
    assert "fast|70" in rows and "slow|2.5 @00:01:00" in rows


def test_no_value_is_carried_across_silence(mixed):
    assert "boot|no data (next ready @00:00:10)" in mixed.at("start")
    assert "boot|no data (last ready @00:00:10)" in mixed.at("end")
    gap = Lens({"x": ([*range(100), *range(1000, 1100)], range(200))})
    assert "x|no data (last 99 @00:01:39, next 100 @00:16:40)" in gap.at("start+5m")


def test_repeated_extreme_says_so():
    lens = Lens({"x": (range(4), [1, 9, 9, 1])})
    assert "At 1970-01-01 00:00:01 (UTC), max of x: 9 (first of 2 samples)" in lens.at("max x")


def test_extreme_of_a_signal_without_samples_is_an_error():
    lens = Lens({"x": (range(3), range(3)), "empty": (range(3), [np.nan] * 3)})
    with pytest.raises(LensError, match="has no samples"):
        lens.at("max empty")
    assert "empty|no data" in lens.at("start")
    assert lens.at("max x", ["empty"]).endswith("empty|no data")


def test_many_signals_stay_within_the_budget():
    lens = Lens({f"sensor{i}": (range(3), range(3)) for i in range(200)}, budget=300)
    assert "signals not shown; name them" in lens.at("end")


@pytest.mark.parametrize("time", ["maximum speed", "max of speed", "Maximum of Speed"])
def test_extremes_can_be_spelled_in_many_ways(day, time):
    assert day.at(time) == day.at("max speed")
