"""Which data is accepted, and how it is interpreted."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from timezoom import Lens
from timezoom.loading import load_signal, load_signals
from timezoom.timestamps import times_to_ns


def test_mixed_sampling_rates_and_states():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fast = [t0 + timedelta(milliseconds=100 * i) for i in range(1000)]
    slow = [t0 + timedelta(seconds=10 * i) for i in range(10)]
    lens = Lens({"fast": (fast, np.arange(1000.0)), "gear": (slow, list("PPPDDDDRRP"))})
    text = lens.overview()
    assert "states D 40%, P 40%, R 20%; 3 changes" in text
    assert "1 interval(s), total 10s" in lens.find("gear", "==", "R")
    raw = lens.zoom("00:00:10", "00:00:10.2").splitlines()
    assert raw[-4:] == ["@2026-01-01 00:00:10.000", "100|P", "101|", "102|"]


def test_missing_unsorted_and_nullable_values():
    idx = pd.to_datetime(["2026-01-01 00:02", "2026-01-01 00:00", "2026-01-01 00:01"])
    df = pd.DataFrame({"a": pd.array([3, 1, None], dtype="Int64"), "b": [3.0, 1.0, np.inf]}, index=idx)
    signals = load_signals(df, {}, timezone.utc)
    assert signals["a"].values.tolist() == signals["b"].values.tolist() == [1, 3]
    assert signals["a"].missing == signals["b"].missing == 1
    assert "1 missing values ignored" in Lens(df).overview()


@pytest.mark.parametrize(
    "times",
    [
        [1767225600, 1767225601],
        [1767225600.0, 1767225601.0],
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:01+01:00"],
        [datetime(2026, 1, 1), datetime(2026, 1, 1, 0, 0, 1)],
        np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01"], dtype="datetime64[s]"),
        pd.date_range("2026-01-01 01:00", periods=2, freq="s", tz="Europe/Berlin"),
    ],
)
def test_all_time_formats_agree(times):
    assert times_to_ns(times).tolist() == [1767225600 * 10**9, 1767225601 * 10**9]


def test_booleans_with_missing_values_become_a_switch():
    signal = load_signal("s", [0, 1, 2], [True, None, False], "", timezone.utc)
    assert signal.labels == ("off", "on")
    assert signal.values.tolist() == [1, 0]
    assert signal.missing == 1
