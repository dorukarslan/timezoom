"""The public API as a whole: budgets, windows and errors."""

import numpy as np
import pandas as pd
import pytest
from helpers import frame

from timezoom import Lens, LensError, estimate_tokens


@pytest.mark.parametrize("budget", [200, 350, 600, 1500, 5000])
def test_every_answer_respects_the_budget(day, budget):
    answers = [
        day.overview(budget=budget),
        day.zoom("10:20", "10:50", budget=budget),
        day.zoom("12:43", "12:44", budget=budget),
        day.find("speed", ">", 60, budget=budget),
        day.compare("10:30", "10:37", "09:00", "09:20", budget=budget),
    ]
    assert max(map(estimate_tokens, answers)) <= budget


def test_many_signals_fit_and_omissions_are_stated():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.normal(size=(5000, 80)).cumsum(axis=0),
        columns=[f"sig{i}" for i in range(80)],
        index=pd.date_range("2026-01-01", periods=5000, freq="s"),
    )
    text = Lens(df).overview(budget=1000)
    assert estimate_tokens(text) <= 1000
    assert "more signals" in text and "varying signal(s) not shown" in text


def test_overview_exposes_planted_events(day):
    text = day.overview()
    assert "min 303.7 @12:43:21" in text
    assert "max 109.4 @10:33:33" in text
    assert "All signals: 1 data gap(s): 14:06:39-14:21:40" in text


def test_time_zones_agree():
    aware = frame(range(100), freq="min", start="2026-07-01 08:00", tz="Europe/Berlin")
    naive = frame(range(100), freq="min", start="2026-07-01 08:00")
    a, b = (Lens(d, tz="Europe/Berlin") for d in (aware, naive))
    assert a.zoom("08:10", "08:20") == b.zoom("08:10", "08:20")
    assert "@2026-07-01 08:10\n10\n11" in a.zoom("08:10", "08:20")
    assert "2026-07-01 06:00:00 to 2026-07-01 07:39:00 (UTC" in Lens(aware).overview()


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="epoch seconds"):
        Lens({"x": ([1767225600000, 1767225601000], [1, 2])})
    with pytest.raises(TypeError, match="DatetimeIndex"):
        Lens(pd.DataFrame({"x": [1, 2]}, index=["a", "b"]))
    with pytest.raises(ValueError, match="no data"):
        Lens({"x": ([], [])})
    with pytest.raises(ValueError, match="equally long"):
        Lens({"x": ([1, 2], [1])})
    with pytest.raises(LensError, match="budget"):
        Lens({"x": ([1, 2], [1, 2])}, budget=10)


def test_constant_single_point_and_long_span():
    assert "constant 5" in Lens(frame([5.0] * 50)).overview()
    assert "n=1" in Lens({"x": ([1767225600], [1])}).overview()
    long = Lens(frame(np.arange(4000.0), freq="D", start="2010-01-01"))
    assert estimate_tokens(long.overview()) <= 1500


def test_custom_token_counter_is_used():
    lens = Lens(frame(range(500)), budget=300, count_tokens=len)
    assert len(lens.overview(["x"], budget=600)) <= 600


@pytest.mark.parametrize(
    "alive, message",
    [(slice(0, 3600), "no data after 08:59:59 (1h)"), (slice(3600, 7200), "no data before 09:00:00 (1h)")],
)
def test_signal_that_dies_or_starts_late_is_reported(alive, message):
    seconds = frame(range(7200)).index
    lens = Lens({"steady": (seconds, np.arange(7200)), "x": (seconds[alive], np.arange(3600))})
    steady, x = lens.overview().splitlines()[1:3]
    assert message in x and "no data" not in steady


def test_every_answer_says_that_a_signal_stopped():
    lens = Lens({"steady": (range(7200), range(7200)), "x": (range(4500), range(4500))})
    stopped = "no data after 01:14:59"
    assert f"Not recorded, so not checked: {stopped} (45m)" in lens.find("x", ">", 9000)
    assert "coverage 24%" in lens.compare("start+1h", "end", "start", "start+1h", ["x"])
    assert "coverage" not in lens.compare("start+1h", "end", "start", "start+1h", ["steady"])
    assert f"all shown exactly\nx: {stopped} (31s)\n" in lens.zoom("start+4490s", "start+4530s", ["x"])
    both = lens.zoom("start+4490s", "start+4530s")
    assert f"\nx: {stopped} (31s)\n" in both and "steady: no data" not in both


def test_find_lists_when_data_is_missing():
    values = [1.0] * 100 + [np.nan] * 5 + [1.0] * 100
    lens = Lens({"x": ([*range(100), *range(1000, 1105)], values)})
    silence = "Not recorded, so not checked: 1 data gap(s): 00:01:39-00:16:45 (15m6s), 5 missing values"
    assert lens.find("x", ">", 5).endswith(silence)
    assert lens.find("x", "<", 5).endswith(silence)


def test_find_says_plainly_that_nothing_was_found():
    lens = Lens({"x": (range(100), [1, 9] * 50), "door": (range(100), ["open", "shut"] * 50)})
    nothing = "0 interval(s): no recorded sample meets this condition"
    assert f"{nothing} (recorded values: 1 to 9). 100 samples checked." in lens.find("x", ">", 9)
    assert nothing in lens.find("x", ">", 9, min_duration=60)
    assert "never held that long (recorded values: 1 to 9)" in lens.find("x", ">", 8, min_duration=60)
    assert f"{nothing}. 1 samples checked." in lens.find("door", "==", "shut", end="start")


def test_signal_with_a_single_sample_reports_the_silence():
    lens = Lens({"x": (range(600), range(600)), "boot": ([0], [1])})
    assert "boot: n=1; constant 1; no data after 00:00 (9m59s)" in lens.overview()


def test_window_that_starts_inside_a_gap_reports_it():
    lens = Lens({"x": ([*range(100), *range(1000, 4000)], np.arange(3100))})
    assert "no data before 00:16:40 (8m20s)" in lens.zoom("start+500s", "end", budget=300)


def test_clipped_window_is_reported():
    lens = Lens(frame(range(600)))
    assert "no data after the end | 300 samples" in lens.zoom("start+5m", "12:00")
    assert "no data before the start" in lens.find("x", ">", 5, start="07:00", end="08:05")
    assert "no data" not in lens.zoom("start", "end").splitlines()[0]
