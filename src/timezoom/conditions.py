"""Finding the intervals in which a signal meets a condition."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import LensError
from .formatting import clean_text
from .names import match_name
from .series import SWITCH_LABELS, Series

OPERATORS: dict[str, Callable[[Any, Any], Any]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}
_OPERATOR_SYNONYMS = {"=": "=="}
_STATE_OPERATORS = ("==", "!=")
_SWITCH_SYNONYMS = {"true": "on", "1": "on", "false": "off", "0": "off"}


@dataclass(frozen=True)
class Condition:
    """A comparison such as ``> 90``, validated against the signal it applies to."""

    operator: str
    threshold: float

    @classmethod
    def parse(cls, signal: Series, symbol: str, value: Any) -> Condition:
        symbol = _OPERATOR_SYNONYMS.get(symbol, symbol)
        if symbol not in OPERATORS:
            raise LensError(f"unknown operator '{symbol}'. Use one of: {', '.join(OPERATORS)}")
        threshold = _state_code(signal, symbol, value) if signal.is_state else _number(signal, value)
        return cls(symbol, threshold)

    @property
    def is_lower_bound(self) -> bool:
        return self.operator in (">", ">=")

    def holds(self, values: np.ndarray) -> np.ndarray:
        return OPERATORS[self.operator](values, self.threshold)


@dataclass(frozen=True)
class Intervals:
    """Runs of consecutive samples, as positions of their first and last sample."""

    signal: Series
    first: np.ndarray
    last: np.ndarray

    def __len__(self) -> int:
        return len(self.first)

    @property
    def durations(self) -> np.ndarray:
        return self.end_times - self.signal.times[self.first]

    @property
    def end_times(self) -> np.ndarray:
        return self.signal.ends[self.last]

    def select(self, chosen: np.ndarray) -> Intervals:
        """Keep some intervals, given as a mask or as positions."""
        return Intervals(self.signal, self.first[chosen], self.last[chosen])

    def longest(self, count: int) -> Intervals:
        """The longest intervals, in order of time."""
        ranked = np.argsort(-self.durations, kind="stable")
        return self.select(np.sort(ranked[:count]))


def find_intervals(signal: Series, condition: Condition, min_duration: float = 0) -> Intervals:
    """All intervals of at least ``min_duration`` nanoseconds in which the condition holds.

    An interval also ends where the data goes silent: nobody knows what happened there.
    """
    holds = condition.holds(signal.values)
    continues = holds[:-1] & holds[1:] & ~signal.silences
    begins, ends = holds.copy(), holds.copy()
    begins[1:] &= ~continues
    ends[:-1] &= ~continues
    intervals = Intervals(signal, np.flatnonzero(begins), np.flatnonzero(ends))
    return intervals.select(intervals.durations >= min_duration)


def _number(signal: Series, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise LensError(f"'{signal.name}' is numeric; '{value}' is not a finite number")
    return number


def _state_code(signal: Series, symbol: str, value: Any) -> float:
    if symbol not in _STATE_OPERATORS:
        raise LensError(f"'{signal.name}' is a state signal; use == or !=")
    text = clean_text(str(value))
    if signal.labels == SWITCH_LABELS:
        text = _SWITCH_SYNONYMS.get(text.lower(), text)
    label = match_name(text, signal.labels)
    if label is None:
        raise LensError(f"'{signal.name}' has no state '{text}'. States: {', '.join(signal.labels[:30])}")
    return float(signal.labels.index(label))
