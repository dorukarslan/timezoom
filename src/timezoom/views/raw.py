"""Exact samples, without repeating the clock on every row.

Evenly spaced rows state their step once; others carry an offset. Either way the
time is restated often, so the model never has to count far.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import tzinfo
from typing import NamedTuple

import numpy as np

from ..formatting import (
    RunningClock,
    clock_resolution,
    format_exact,
    format_holes,
    format_number,
    join_row,
    standalone_clock,
)
from ..series import Holes, Series, shared_holes
from ..timestamps import SECOND, Window

_ROWS_PER_ANCHOR = 10
_MAX_IRREGULAR_SHARE = 0.2


class _Row(NamedTuple):
    time: int
    cells: str


def render_raw(heading: str, signals: Sequence[Series], window: Window, tz: tzinfo) -> str:
    rows = _collect_rows(signals)
    clock = RunningClock(tz, clock_resolution(signals))
    names = join_row(f"{signal.name}[{signal.unit}]" if signal.unit else signal.name for signal in signals)
    step = _regular_step(rows)
    if step:
        note = f"@ = time of the next row; rows after it are {format_number(step / SECOND, 9)}s apart"
        body = _evenly_spaced(rows, step, clock)
    else:
        note = "+ = seconds after the last @ time"
        names = join_row(["+s", names])
        body = _with_offsets(rows, clock)
    if missing := sum(signal.missing for signal in signals):
        heading += f" and {missing} missing values"
    silences = _describe_silences(signals, window, tz)
    return "\n".join([f"{heading}, all shown exactly", *silences, note, names, *body])


def _describe_silences(signals: Sequence[Series], window: Window, tz: tzinfo) -> list[str]:
    """Say which signals do not cover the whole window. Gaps in between show in the rows."""

    def describe(name: str, holes: Holes, sources: Sequence[Series]) -> list[str]:
        facts = format_holes(holes._replace(gaps=[]), standalone_clock(sources, tz))
        return [f"{name}: {'; '.join(facts)}"] if facts else []

    if shared := shared_holes(signals, window):
        return describe("All signals", shared, signals)
    lines = []
    for signal in signals:
        if len(signal):
            lines += describe(signal.name, signal.holes(window), [signal])
        else:
            lines.append(f"{signal.name}: no samples")
    return lines


def _collect_rows(signals: Sequence[Series]) -> list[_Row]:
    """Merge the signals by timestamp; duplicate timestamps keep their own row."""
    cells: dict[tuple[int, int], list[str]] = {}
    for column, signal in enumerate(signals):
        occurrences: Counter[int] = Counter()
        for time, value in zip(signal.times.tolist(), signal.values.tolist()):
            row = cells.setdefault((time, occurrences[time]), [""] * len(signals))
            row[column] = signal.labels[int(value)] if signal.is_state else format_exact(value)
            occurrences[time] += 1
    return [_Row(time, join_row(cells[time, occurrence])) for time, occurrence in sorted(cells)]


def _regular_step(rows: Sequence[_Row]) -> int:
    """The usual distance between rows, or 0 if they are too irregular to rely on it."""
    if len(rows) < 2:
        return 0
    steps = np.diff([row.time for row in rows])
    typical = int(np.median(steps))
    return typical if np.mean(steps != typical) <= _MAX_IRREGULAR_SHARE else 0


def _evenly_spaced(rows: Sequence[_Row], step: int, clock: RunningClock) -> list[str]:
    lines: list[str] = []
    expected, since_anchor = None, 0
    for row in rows:
        if row.time != expected or since_anchor == _ROWS_PER_ANCHOR:
            lines.append(f"@{clock(row.time)}")
            since_anchor = 0
        lines.append(row.cells)
        expected = row.time + step
        since_anchor += 1
    return lines


def _with_offsets(rows: Sequence[_Row], clock: RunningClock) -> list[str]:
    lines: list[str] = []
    for first in range(0, len(rows), _ROWS_PER_ANCHOR):
        group = rows[first : first + _ROWS_PER_ANCHOR]
        anchor = group[0].time
        lines.append(f"@{clock(anchor)}")
        lines += [f"+{format_number((row.time - anchor) / SECOND, 6)}|{row.cells}" for row in group]
    return lines
