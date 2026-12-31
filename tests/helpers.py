"""Builders for small recordings."""

import pandas as pd


def frame(values, freq="s", start="2026-01-01 08:00", **date_range_options):
    """One evenly spaced signal named x."""
    index = pd.date_range(start, periods=len(values), freq=freq, **date_range_options)
    return pd.DataFrame({"x": values}, index=index)
