"""Raw samples must survive the compact notation unchanged."""

import re

import numpy as np
import pandas as pd
import pytest
import vehicle_day

from timezoom import Lens


def decode(text):
    """Read a raw view back the way its own legend describes it."""
    _, note, _, *lines = text.splitlines()
    step = re.search(r"are (\S+) apart", note)
    out, day, now, k = [], None, None, 0
    for line in lines:
        if line.startswith("@"):
            stamp = line[1:] if " " in line else f"{day} {line[1:]}"
            day, now, k = stamp[:10], pd.Timestamp(stamp), 0
        elif step:
            out.append((now + k * pd.Timedelta(step[1]), line))
            k += 1
        else:
            offset, cells = line.split("|", 1)
            out.append((now + pd.Timedelta(f"{offset}s"), cells))
    return out


@pytest.mark.parametrize("kind", ["even", "gap", "midnight", "jitter", "duplicates", "odd step", "long step"])
def test_raw_view_is_lossless(kind):
    offsets = np.arange(60) * 1000
    if kind == "odd step":
        offsets = np.arange(60) * 1234
    if kind == "long step":
        offsets = np.arange(60) * 93_784_000
    if kind == "gap":
        offsets[25:] += 7000
    if kind == "jitter":
        offsets = offsets + np.random.default_rng(0).integers(0, 400, 60)
    if kind == "duplicates":
        offsets[31] = offsets[30]
    start = "2026-01-01 23:59:45" if kind == "midnight" else "2026-01-01 08:00"
    idx = pd.Timestamp(start) + pd.to_timedelta(offsets, unit="ms")
    text = Lens(pd.DataFrame({"x": np.arange(60)}, index=idx)).zoom("start", "end")
    assert "all shown exactly" in text
    assert decode(text) == [(t, str(i)) for i, t in enumerate(idx)]


def test_small_window_is_exact(day):
    raw = vehicle_day.make()["pack_voltage"].between_time("12:43:00", "12:43:30")
    text = day.zoom("12:43:00", "12:43:30", ["pack_voltage"])
    assert "all shown exactly" in text
    assert decode(text) == [(t, str(v).removesuffix(".0")) for t, v in raw.items()]
