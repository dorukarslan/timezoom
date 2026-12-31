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
        Lens(pd.DataFrame({"x": [1, 2]}))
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
