"""find() and compare()."""

import numpy as np
from helpers import frame

from timezoom import Lens


def test_find_matches_brute_force():
    v = np.random.default_rng(1).normal(size=3000).cumsum()
    text = Lens(frame(v), budget=100_000).find("x", ">", 5)
    runs = np.diff(np.concatenate(([0], (v > 5).astype(int), [0])))
    assert f"{(runs == 1).sum()} interval(s)" in text


def test_find_does_not_bridge_gaps(day):
    text = day.find("ignition", "==", "on", start="14:00", end="14:30")
    assert "2 interval(s)" in text
    assert "14:06:39" in text and "14:21:40" in text


def test_find_edge_cases():
    lens = Lens(frame([1.0, 1.0, 9.0]))
    assert "0 interval(s)" in lens.find("x", ">", 100)
    assert "1 interval(s)" in lens.find("x", ">", 0)
    assert "0 interval(s)" in lens.find("x", ">", 5, min_duration=1)
    assert "peak\n2026-01-01 08:00:02" in lens.find("x", ">", 5)


def test_compare_ranks_the_abnormal_signal_first(day):
    rows = day.compare("10:30", "10:37", "09:00", "09:20").splitlines()
    assert rows[4].startswith("motor_temp")


def test_compare_with_constant_baseline_and_empty_window():
    lens = Lens({"x": ([0, 1, 2, 100, 101], [5, 5, 5, 9, 9]), "y": ([100, 101], [1, 2])})
    text = lens.compare("start+100s", "end", "start", "start+2s")
    assert "x|5 [5..5]|9 [9..9]|baseline constant" in text
    assert "y|no data in baseline" in text
