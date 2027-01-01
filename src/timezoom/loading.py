"""Turning user data into ``Series``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

import numpy as np

from .axis import Axis, StepAxis
from .formatting import clean_text
from .series import SWITCH_LABELS, Series
from .timestamps import parse_iso

_TIME_COLUMNS = {"time", "timestamp", "datetime", "date"}
_UNNAMED = "value"  # for a pandas Series without a name
_MISSING_TEXTS = {"", "nan", "null"}  # how CSV and JSON exports write a missing value
_MAX_NUMERIC_STATES = 20  # "1", "2", "3" may name gears; more distinct numbers are measurements


def load_signals(
    data: Any, units: Mapping[str, str], axis: Axis, precision: Mapping[str, int] | int | None = None
) -> dict[str, Series]:
    """Accept a DataFrame or Series with a DatetimeIndex, or ``{name: (times, values)}``."""
    columns = split_columns(data, any_index=isinstance(axis, StepAxis))
    reject_unknown("units", units, columns)
    if isinstance(precision, Mapping):
        reject_unknown("precision", precision, columns)
    signals = []
    for name, (times, values) in columns.items():
        decimals = precision.get(name) if isinstance(precision, Mapping) else precision
        signals.append(load_signal(name, times, values, units.get(name, ""), axis, decimals))
    by_name = {signal.name: signal for signal in signals}
    if len(by_name) < len(signals):
        raise ValueError("signal names must differ in more than '|' and control characters")
    return by_name


def reject_unknown(option: str, names: Iterable[str], known: Iterable[str]) -> None:
    if unknown := set(names) - set(known):
        raise ValueError(f"{option} given for unknown signals: {sorted(unknown)}")


def load_signal(
    name: str, times: Any, values: Any, unit: str, axis: Axis, decimals: int | None = None
) -> Series:
    ns = axis.convert(times)
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != len(ns):
        raise ValueError(f"signal '{name}': times and values must be 1-D and equally long")
    numbers, labels = _encode(raw)
    if len(labels) > _MAX_NUMERIC_STATES and all(_is_number(label) for label in labels):
        raise ValueError(f"signal '{name}': the values are numbers stored as text; convert them to numbers")
    if decimals is not None and not labels:
        numbers = np.round(numbers, decimals)
    return Series.from_samples(clean_text(name), ns, numbers, clean_text(unit), labels)


def counts_steps(data: Any) -> bool:
    """Whether the data is numbered 0, 1, 2, ... by pandas, and so has no times at all."""
    samples = list(data.values()) if isinstance(data, Mapping) else [data]
    if not any(type(getattr(item, "index", None)).__name__ == "RangeIndex" for item in samples):
        return False
    for name in getattr(data, "columns", ()):
        if str(name).lower() in _TIME_COLUMNS or _holds_times(data[name].to_numpy()):
            raise TypeError(
                f"DataFrame needs a DatetimeIndex, but column '{name}' seems to hold the times. Use "
                f"df.index = pd.to_datetime(df.pop('{name}')), with unit='s' for epoch seconds, "
                "or axis='step' to count rows"
            )
    return True


def _holds_times(values: np.ndarray) -> bool:
    if values.dtype.kind != "O" and values.dtype.kind not in "MUT":
        return False
    if values.dtype.kind == "M":
        return True
    first = next((item for item in values.tolist() if not _is_missing(item)), None)
    if not isinstance(first, str):
        return isinstance(first, date)  # includes datetime
    try:
        return len(first) >= len("2026-01-01") and bool(parse_iso(first))
    except ValueError:
        return False


def split_columns(data: Any, any_index: bool = False) -> dict[str, tuple[Any, Any]]:
    # Duck-typed, so that pandas stays an optional dependency.
    if hasattr(data, "columns") and hasattr(data, "index"):
        return {str(name): _split(data[name], any_index) for name in data.columns}
    if _is_pandas_series(data):
        return {_UNNAMED if data.name is None else str(data.name): _split(data, any_index)}
    if isinstance(data, Mapping):
        return {
            str(name): _split(samples, any_index) if _is_pandas_series(samples) else samples
            for name, samples in data.items()
        }
    raise TypeError("data must be a DataFrame, a Series or {name: (times, values)}")


def _is_pandas_series(data: Any) -> bool:
    return hasattr(data, "index") and hasattr(data, "to_numpy")


def _split(series: Any, any_index: bool) -> tuple[Any, Any]:
    if not any_index and not hasattr(series.index, "tz"):
        raise TypeError("pandas data needs a DatetimeIndex, or axis='step' if it is numbered")
    return series.index, series.to_numpy()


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
        texts = [None if item is None else clean_text(str(item)) for item in items]
        labels = tuple(sorted({text for text in texts if text is not None}))
        codes = {label: code for code, label in enumerate(labels)}
        return _to_floats([None if text is None else codes[text] for text in texts]), labels
    return _to_floats(items), ()


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _is_missing(item: Any) -> bool:
    if isinstance(item, str):
        return item.strip().lower() in _MISSING_TEXTS
    # pandas.NA refuses comparison, so it is recognised by name; NaN is not equal to itself.
    return item is None or type(item).__name__ == "NAType" or item != item


def _to_floats(items: list[Any]) -> np.ndarray:
    return np.array([np.nan if item is None else float(item) for item in items], dtype=float)
