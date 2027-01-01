"""Exact samples, without repeating the clock on every row.

Evenly spaced rows state their step once; others carry an offset. Either way the
time is restated often, so the model never has to count far.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from ..axis import Axis
from ..formatting import TimeFormatter, format_exact, format_number, join_row
from ..series import Holes, Series, shared_holes
from ..timestamps import SECOND, Window
from .silence import describe_holes

_ROWS_PER_ANCHOR = 10
_MAX_IRREGULAR_SHARE = 0.2


class _Row(NamedTuple):
    time: int
    cells: str


def render_raw(heading: str, signals: Sequence[Series], window: Window, axis: Axis) -> str:
    rows = _collect_rows(signals)
    clock = axis.clock_for(signals)
    names = join_row(f"{signal.name}[{signal.unit}]" if signal.unit else signal.name for signal in signals)
    step = _regular_step(rows)
    if step:
        distance = f"{format_number(step / SECOND, 9)}{axis.short_unit}"
        note = f"@ = {axis.word} of the next row; rows after it are {distance} apart"
        body = _evenly_spaced(rows, step, clock)
    else:
        note = f"+ = {axis.unit} after the last @ {axis.word}"
        names = join_row([f"+{axis.short_unit}", names])
        body = _with_offsets(rows, clock)
    if missing := sum(signal.missing for signal in signals):
        heading += f" and {missing} missing values"
    silences = _describe_silences(signals, window, axis)
    if held := [signal for signal in signals if signal.held_until is not None]:
        note += (
            f"\nOnly changes are recorded for {', '.join(signal.name for signal in held)}: empty = unchanged"
        )
        if carried := [signal.name for signal in held if signal.is_carried]:
            note += f". The first value of {', '.join(carried)} is from before this window"
    return "\n".join([f"{heading}, all shown exactly", *silences, note, names, *body])


def _describe_silences(signals: Sequence[Series], window: Window, axis: Axis) -> list[str]:
    """Say which signals do not cover the whole window. Gaps in between show in the rows."""

    def describe(name: str, holes: Holes, sources: Sequence[Series]) -> list[str]:
        facts = describe_holes(holes._replace(gaps=[]), sources, axis)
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


def _evenly_spaced(rows: Sequence[_Row], step: int, clock: TimeFormatter) -> list[str]:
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


def _with_offsets(rows: Sequence[_Row], clock: TimeFormatter) -> list[str]:
    lines: list[str] = []
    for first in range(0, len(rows), _ROWS_PER_ANCHOR):
        group = rows[first : first + _ROWS_PER_ANCHOR]
        anchor = group[0].time
        lines.append(f"@{clock(anchor)}")
        lines += [f"+{format_number((row.time - anchor) / SECOND, 6)}|{row.cells}" for row in group]
    return lines
