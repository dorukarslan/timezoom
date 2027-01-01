"""Which data is accepted, and how it is interpreted."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from helpers import frame

from timezoom import Lens
from timezoom.axis import TimeAxis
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
    signals = load_signals(df, {}, TimeAxis(timezone.utc))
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
    signal = load_signal("s", [0, 1, 2], [True, None, False], "", TimeAxis(timezone.utc))
    assert signal.labels == ("off", "on")
    assert signal.values.tolist() == [1, 0]
    assert signal.missing == 1


def test_naive_times_in_a_repeated_hour_are_rejected():
    with pytest.raises(ValueError, match="happens twice in Europe/Berlin"):
        Lens({"x": (["2026-10-25T02:30"], [1])}, tz="Europe/Berlin")


def test_missing_values_are_counted_per_window():
    values = [1.0, np.nan, 3.0, np.nan, np.nan, 6.0]
    lens = Lens({"x": (range(6), values)})
    assert "2 samples and 1 missing values, all shown exactly" in lens.zoom("start", "start+2s")
    assert "1 samples and 2 missing values, all shown exactly" in lens.zoom("start+3s", "end")
    assert "3 missing values ignored" in lens.overview()


def test_many_numbers_stored_as_text_are_rejected_but_codes_are_states():
    with pytest.raises(ValueError, match="numbers stored as text"):
        Lens({"x": (range(300), [f"{i / 7:.3f}" for i in range(300)])})
    assert "states 1 50%, 2 50%" in Lens({"gear": (range(4), ["1", "1", "2", "2"])}).overview()


def test_names_and_labels_cannot_break_the_layout():
    lens = Lens({"a|b\nc": ([0, 1], ["x|y", "z\n- fake: n=1"])})
    assert lens.overview().count("\n") == lens.overview(["a|b\nc"]).count("\n") == 5
    assert "a¦b c" in lens.overview()
    assert "1 interval(s)" in lens.find("a|b\nc", "==", "x|y")
    with pytest.raises(ValueError, match="must differ"):
        Lens({"a|b": ([0], [1]), "a¦b": ([0], [1])})


@pytest.mark.parametrize("placeholder", ["", " ", "nan", "NaN", "null"])
def test_placeholder_texts_are_missing_values(placeholder):
    text = Lens({"x": (range(4), ["on", placeholder, "off", placeholder])}).overview()
    assert "states off 50%, on 50%" in text and "2 missing values ignored" in text


def test_pandas_series_are_accepted():
    speed = frame(range(5))["x"]
    expected = Lens({"x": (speed.index, speed.to_numpy())}).overview()
    assert Lens(speed).overview() == expected == Lens({"x": speed}).overview()
    assert "- value: n=5" in Lens(speed.rename(None)).overview()
    with pytest.raises(TypeError, match="DatetimeIndex"):
        Lens(speed.set_axis([10, 20, 30, 40, 50]))


def test_precision_rounds_values_everywhere():
    noisy = np.array([0.1, 0.2, 0.3], dtype="float32")
    lens = Lens({"x": (range(3), noisy), "y": (range(3), noisy)}, precision={"x": 1})
    x, y = lens.overview().splitlines()[1:3]
    assert "min 0.1 @" in x and "0.10000000149" in y
    assert "1 interval(s)" in lens.find("x", "==", 0.3) and "0 interval(s)" in lens.find("y", "==", 0.3)


def test_period_reports_silence_at_its_edges():
    lens = Lens({"x": (range(600, 1200), range(600))}, period=(datetime(1970, 1, 1), "1970-01-01T01:00"))
    assert "no data before 00:10:00 (10m); no data after 00:19:59 (40m1s)" in lens.overview()
    with pytest.raises(ValueError, match="no data points"):
        Lens({"x": ([5000], [1])}, period=("1970-01-01T00:00", "1970-01-01T01:00"))
