"""Where the timeline is cut, and what its cells say."""

import re
from datetime import timezone

import numpy as np
import pandas as pd
import pytest
import vehicle_day
from helpers import frame

from timezoom import Lens, estimate_tokens
from timezoom.axis import TimeAxis
from timezoom.loading import load_signals
from timezoom.segmentation import build_grid, rank_cuts
from timezoom.timestamps import Window


def test_timeline_values_match_raw_data(day):
    df = vehicle_day.make()
    text = day.overview(["speed"], budget=1500)
    rows = [r.split("|") for r in text.split("start|speed\n")[1].splitlines()]
    starts = [pd.Timestamp(rows[0][0])]
    starts += [pd.Timestamp(f"2026-03-02 {r[0][-8:]}") for r in rows[1:]]
    ends = starts[1:] + [df.index[-1] + pd.Timedelta("1s")]
    assert len(rows) > 10
    for a, b, (_, cell) in zip(starts, ends, rows):
        part = df["speed"][(df.index >= a) & (df.index < b)]
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cell)]
        assert nums[0] == pytest.approx(part.mean(), abs=0.06)
        if len(nums) == 3:
            assert nums[1:] == pytest.approx([part.min(), part.max()], abs=0.06)


def test_step_is_cut_at_the_right_place():
    text = Lens(frame([0.0] * 700 + [10.0] * 300)).overview()
    assert "08:11:40|10" in text


def test_short_burst_is_isolated():
    v = np.zeros(2000)
    v[1000:1003] = 50
    text = Lens(frame(v)).overview()
    assert "08:16:40|50" in text and "08:16:43|0" in text


def test_more_cuts_never_describe_the_signal_worse():
    values = np.random.default_rng(5).normal(size=1000).cumsum()
    (signal,) = load_signals(frame(values), {}, TimeAxis(timezone.utc)).values()
    grid = build_grid([signal], Window(int(signal.times[0]), int(signal.times[-1])))
    cuts = rank_cuts(grid, max_segments=40)

    errors = []
    for count in range(len(cuts) + 1):
        bounds = grid.boundaries(cuts[:count])
        segment = np.searchsorted(grid.edges[bounds], signal.times, "right") - 1
        errors.append(((signal.values - grid.aggregate(bounds).means[0][segment]) ** 2).sum())
    assert (np.diff(errors) <= 1e-6).all()
    assert errors[-1] < errors[0] / 10


def test_timeline_starts_with_the_window():
    lens = Lens(frame(np.random.default_rng(0).normal(size=20_000), start="2026-01-01 08:00:07"))
    assert "start|x\n2026-01-01 08:00:07|" in lens.overview()


def test_rows_that_explain_little_can_be_left_out():
    values = np.random.default_rng(0).normal(20, 1, 20_000)
    values[5000:5400] += 50
    full, short = Lens(frame(values)).overview(), Lens(frame(values), min_row_gain=0.001).overview()
    assert estimate_tokens(short) < estimate_tokens(full) / 2
    assert "|70" in short and short.split("Timeline")[0] == full.split("Timeline")[0]


def test_unusual_signal_among_many_is_named():
    rng = np.random.default_rng(0)
    usual = {f"host{i:03d}": (range(600), rng.normal(30, 2, 600)) for i in range(200)}
    assert "Unlike similar" not in Lens(usual).overview()
    lens = Lens({**usual, "host173": (range(600), rng.normal(95, 2, 600))})
    lines = lens.overview().splitlines()
    assert lines[1].startswith("Unlike similar signals: host173 mean 9") and "typical 30)" in lines[1]
    assert lines[2].startswith("- host173") and "start|host173" in lens.overview()
