"""Time expressions a model may write."""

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
