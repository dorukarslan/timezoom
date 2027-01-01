"""Time expressions a model may write."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from helpers import frame

from timezoom import Lens, LensError
from timezoom.time_parsing import parse_time
from timezoom.timestamps import Window, from_ns


def test_time_parsing():
    lens = Lens(frame(range(3 * 24 * 60), freq="min", start="2026-01-01"))
    assert "2026-01-03 22:59:00 to 2026-01-03 23:59:00" in lens.zoom("end-1h", "end")
    with pytest.raises(LensError, match="needs a date"):
        lens.zoom("08:00", "09:00")
    with pytest.raises(LensError, match="outside the data"):
        lens.zoom("2027-01-01", "2027-01-02")
    assert "2026-01-03 23:59:00" in lens.zoom("start", "start+99999999w")


def test_clock_time_on_two_days_must_be_unique():
    lens = Lens(frame(range(26 * 60), freq="min", start="2026-01-01 08:00"))
    assert "2026-01-01 12:00:00" in lens.zoom("12:00", "13:00")
    with pytest.raises(LensError, match="ambiguous"):
        lens.zoom("09:00", "12:00")


@pytest.fixture
def autumn():
    """Four hours in which clocks in Berlin show 02:00 to 03:00 twice."""
    return Lens(frame(range(240), freq="min", start="2026-10-24 23:00", tz="UTC"), tz="Europe/Berlin")


@pytest.mark.parametrize("time", ["02:30", "2026-10-25T02:30", datetime(2026, 10, 25, 2, 30)])
def test_time_that_happens_twice_is_an_error_with_both_options(autumn, time):
    with pytest.raises(LensError, match=r"02:30:00\+02:00 or 2026-10-25T02:30:00\+01:00"):
        autumn.zoom(time, "end")


def test_time_that_is_skipped_is_an_error():
    spring = Lens(frame(range(240), freq="min", start="2026-03-28 23:00", tz="UTC"), tz="Europe/Berlin")
    with pytest.raises(LensError, match="does not exist"):
        spring.zoom("2026-03-29T02:30", "end")


def test_answers_tell_the_repeated_hour_apart(autumn):
    summer = autumn.zoom("2026-10-25T02:30+02:00", "2026-10-25T02:31+02:00")
    winter = autumn.zoom("2026-10-25T02:30+01:00", "2026-10-25T02:31+01:00")
    assert "02:30:00+02:00 to 2026-10-25 02:31:00+02:00" in summer and "@2026-10-25 02:30+02:00\n90" in summer
    assert (
        "02:30:00+01:00 to 2026-10-25 02:31:00+01:00" in winter and "@2026-10-25 02:30+01:00\n150" in winter
    )
    assert "01:30:00 to 2026-10-25 01:31:00 (" in autumn.zoom("01:30", "01:31")


@pytest.mark.parametrize(
    "time", ["end-90m", "end - 1.5 hours", "end-1h30m", "now-1h 30 min", "END-1hr30mins"]
)
def test_offsets_can_be_spelled_in_many_ways(day, time):
    assert day.zoom(time, "end") == day.zoom("end-90m", "now")


def test_unknown_unit_is_an_error(day):
    with pytest.raises(LensError, match="unknown time unit 'fortnights'"):
        day.zoom("end-2fortnights", "end")


def test_date_covers_the_whole_day():
    lens = Lens(frame(range(3 * 24 * 60), freq="min", start="2026-01-01"))
    assert lens.zoom("2026-01-02", "2026-01-02").startswith("2026-01-02 00:00:00 to 2026-01-02 23:59:59")
    assert "1440 samples checked" in lens.find("x", "<", 0, start="2026-01-02", end="2026-01-02")


@pytest.mark.parametrize(
    "tz, day, start, end",
    [
        ("America/Santiago", "2024-09-08", "01:00:00-03:00", "23:59:59.999999-03:00"),  # no midnight
        ("America/Havana", "2024-11-03", "00:00:00-04:00", "23:59:59.999999-05:00"),  # two midnights
    ],
)
def test_date_when_clocks_change_at_midnight(tz, day, start, end):
    zone, data = ZoneInfo(tz), Window(0, 0)
    edges = [from_ns(parse_time(day, data, zone, edge), zone).isoformat() for edge in ("start", "end")]
    assert edges == [f"{day}T{start}", f"{day}T{end}"]


@pytest.mark.parametrize("freq, periods", [("min", 1440), ("s", 86400), ("h", 24)])
@pytest.mark.parametrize("end", ["2026-01-01", "2026-01-01T23:59:59"])
def test_complete_day_has_no_missing_data(freq, periods, end):
    lens = Lens(frame(range(periods), freq=freq, start="2026-01-01"))
    answers = lens.zoom("2026-01-01", end), lens.find("x", "<", 0, start="2026-01-01", end=end)
    assert not any("no data before" in answer or "no data after" in answer for answer in answers)
    shifted = Lens(frame(range(periods), freq=freq, start="2026-01-01 00:00:00.4"))
    assert "no data before" not in shifted.zoom("2026-01-01", end)


def test_incomplete_day_is_still_reported():
    hourly = Lens(frame(range(8), freq="h", start="2026-01-01 08:00"))
    label = hourly.zoom("2026-01-01", "2026-01-01")
    assert "no data before the start" in label and "no data after the end" in label
    slow, fast = frame(range(15), freq="h", start="2026-01-01"), frame(range(841), "min", "2026-01-01")
    both = Lens({"slow": slow["x"], "fast": fast["x"]})
    assert "no data after the end" in both.zoom("2026-01-01", "2026-01-01")


@pytest.mark.parametrize("last", ["23:59:00", "23:59:30"])
@pytest.mark.parametrize("hold, other", [(["other"], ["P", "D"]), (None, [None, 1])])
def test_signals_without_a_usual_spacing_do_not_make_a_day_incomplete(last, hold, other):
    day = frame(range(1440), freq="min", start="2026-01-01")["x"]
    times = pd.to_datetime(["2026-01-01 00:00:00", f"2026-01-01 {last}"])
    label = Lens({"x": day, "other": (times, other)}, hold=hold).zoom("2026-01-01", "2026-01-01")
    assert "no data after the end" not in label
    short = Lens({"x": day[:600], "other": (times[:1], other[:1])}, hold=hold)
    assert "no data after the end" in short.zoom("2026-01-01", "2026-01-01")
