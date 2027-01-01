"""What the horizontal axis means: points in time, or numbered steps.

Everything else in the package works on integers in nanoseconds. An axis converts
user input to them and writes them as text. A step is stored as one second.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Any

import numpy as np

from .errors import LensError
from .formatting import (
    RunningClock,
    TimeFormatter,
    clock_resolution,
    format_duration,
    format_moment,
    format_number,
    format_window,
    standalone_clock,
)
from .series import Series
from .time_parsing import Edge, parse_time
from .timestamps import SECOND, Window, times_to_ns

Position = str | datetime | int
"""A moment as a user or a model writes it."""


class Axis(ABC):
    unit: str  # of offsets in raw rows, and of durations
    short_unit: str
    word: str  # for one position
    examples: str  # of expressions a model may write
    smallest_cell: int = 0  # timeline rows must not start in between

    @abstractmethod
    def convert(self, positions: Any) -> np.ndarray: ...

    @abstractmethod
    def parse(self, value: Position, data: Window, edge: Edge | None = None) -> int: ...

    @abstractmethod
    def format_duration(self, ns: float) -> str: ...

    @abstractmethod
    def format_moment(self, ns: int) -> str: ...

    @abstractmethod
    def format_window(self, window: Window) -> str: ...

    @abstractmethod
    def running_clock(self, resolution: int) -> TimeFormatter:
        """Formats consecutive positions; may leave out what did not change."""

    @abstractmethod
    def standalone_clock(self, signals: Sequence[Series]) -> TimeFormatter:
        """Formats isolated positions within these signals."""

    def clock_for(self, signals: Sequence[Series]) -> TimeFormatter:
        return self.running_clock(clock_resolution(signals))


class TimeAxis(Axis):
    unit = "seconds"
    short_unit = "s"
    word = "time"
    examples = "ISO-8601, a date, 'start+30m', 'end-2h', or HH:MM[:SS] if the data covers a single day"

    def __init__(self, tz: tzinfo):
        self.tz = tz

    def convert(self, positions: Any) -> np.ndarray:
        return times_to_ns(positions, self.tz)

    def parse(self, value: Position, data: Window, edge: Edge | None = None) -> int:
        return parse_time(value, data, self.tz, edge)

    def format_duration(self, ns: float) -> str:
        return format_duration(ns)

    def format_moment(self, ns: int) -> str:
        return f"{format_moment(ns, self.tz)} ({self.tz})"

    def format_window(self, window: Window) -> str:
        return format_window(window, self.tz)

    def running_clock(self, resolution: int) -> TimeFormatter:
        return RunningClock(self.tz, resolution)

    def standalone_clock(self, signals: Sequence[Series]) -> TimeFormatter:
        return standalone_clock(signals, self.tz)


class StepAxis(Axis):
    unit = "steps"
    short_unit = ""
    word = "step"
    examples = "a step number, 'start', 'end', 'start+500' or 'end-1000'"
    smallest_cell = SECOND

    _EXPRESSION = re.compile(r"^(?:(?P<step>-?\d{1,9})|(?P<anchor>start|end)\s*(?P<offset>[+-]\s*\d{1,9})?)$")

    def convert(self, positions: Any) -> np.ndarray:
        steps = np.asarray(positions)
        if steps.dtype.kind not in "iuf" or not (steps == np.round(steps)).all():
            raise TypeError("steps must be whole numbers")
        if len(steps) and np.abs(steps).max() >= 1e9:
            raise ValueError("step numbers must be below one billion")
        return steps.astype("int64") * SECOND

    def parse(self, value: Position, data: Window, edge: Edge | None = None) -> int:
        match = self._EXPRESSION.match(str(value).strip().lower())
        if not match:
            raise LensError(f"cannot read step '{value}'. Use {self.examples}")
        if match["step"]:
            return int(match["step"]) * SECOND
        anchor = data.start if match["anchor"] == "start" else data.end
        return anchor + int("".join((match["offset"] or "0").split())) * SECOND

    def format_duration(self, ns: float) -> str:
        steps = format_number(ns / SECOND, 1)
        return f"{steps} step" if steps == "1" else f"{steps} steps"

    def format_moment(self, ns: int) -> str:
        return f"step {self._format(ns)}"

    def format_window(self, window: Window) -> str:
        start, end = (self._format(ns) for ns in window)
        return f"step {start} to {end} ({self.format_duration(window.duration)})"

    def running_clock(self, resolution: int) -> TimeFormatter:
        return self._format

    def standalone_clock(self, signals: Sequence[Series]) -> TimeFormatter:
        return self._format

    @staticmethod
    def _format(ns: int) -> str:
        return str(int(ns) // SECOND)
