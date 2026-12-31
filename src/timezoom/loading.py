"""Turning user data into ``Series``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import tzinfo
from typing import Any

import numpy as np

from .series import SWITCH_LABELS, Series
from .timestamps import times_to_ns


def load_signals(data: Any, units: Mapping[str, str], tz: tzinfo) -> dict[str, Series]:
    """Accept a DataFrame with a DatetimeIndex, or ``{name: (times, values)}``."""
    columns = _columns(data)
    if unknown := set(units) - set(columns):
        raise ValueError(f"units given for unknown signals: {sorted(unknown)}")
    return {
        name: load_signal(name, times, values, units.get(name, ""), tz)
        for name, (times, values) in columns.items()
    }


def load_signal(name: str, times: Any, values: Any, unit: str, tz: tzinfo) -> Series:
    ns = times_to_ns(times, tz)
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != len(ns):
        raise ValueError(f"signal '{name}': times and values must be 1-D and equally long")
    numbers, labels = _encode(raw)
    return Series.from_samples(name, ns, numbers, unit, labels)


def _columns(data: Any) -> dict[str, tuple[Any, Any]]:
    # Duck-typed, so that pandas stays an optional dependency.
    if hasattr(data, "columns") and hasattr(data, "index"):
        if not hasattr(data.index, "tz"):
            raise TypeError("DataFrame needs a DatetimeIndex")
        return {str(name): (data.index, data[name].to_numpy()) for name in data.columns}
    if isinstance(data, Mapping):
        return {str(name): samples for name, samples in data.items()}
    raise TypeError("data must be a DataFrame or {name: (times, values)}")


def _encode(raw: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return values as floats (missing ones as NaN) and the labels of a state signal."""
    if raw.dtype.kind == "b":
        return raw.astype(float), SWITCH_LABELS
    if raw.dtype.kind in "iuf":
        return raw.astype(float), ()

    items = [None if _is_missing(item) else item for item in raw.tolist()]
    present = [item for item in items if item is not None]
    if present and all(isinstance(item, bool) for item in present):
        return _to_floats(items), SWITCH_LABELS
    if any(isinstance(item, str) for item in present):
        labels = tuple(sorted({str(item) for item in present}))
        codes = {label: code for code, label in enumerate(labels)}
        return _to_floats([None if item is None else codes[str(item)] for item in items]), labels
    return _to_floats(items), ()


def _is_missing(item: Any) -> bool:
    # pandas.NA refuses comparison, so it is recognised by name; NaN is not equal to itself.
    return item is None or type(item).__name__ == "NAType" or item != item


def _to_floats(items: list[Any]) -> np.ndarray:
    return np.array([np.nan if item is None else float(item) for item in items], dtype=float)
