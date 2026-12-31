"""Time expressions a model may write."""

from datetime import datetime

import pytest
from helpers import frame

from timezoom import Lens, LensError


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
