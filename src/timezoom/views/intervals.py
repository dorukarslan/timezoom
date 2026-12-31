"""The answer to "when, how often and for how long?"."""

from __future__ import annotations

from datetime import tzinfo

from ..budget import TokenBudget
from ..conditions import Condition, Intervals
from ..formatting import (
    RunningClock,
    clock_resolution,
    format_duration,
    format_exact,
    format_holes,
    join_row,
    standalone_clock,
)
from ..timestamps import Window


def render_intervals(
    heading: str,
    intervals: Intervals,
    condition: Condition,
    window: Window,
    tz: tzinfo,
    budget: TokenBudget,
) -> str:
    signal = intervals.signal
    if not len(signal):
        return f"{heading}\nNo samples in this window."
    summary = (
        f"{heading}\n{len(intervals)} interval(s), total {format_duration(intervals.durations.sum())}, "
        f"{len(signal)} samples checked"
    )
    unknown = format_holes(signal.holes(window), standalone_clock([signal], tz), list_gaps=False)
    if signal.missing:
        unknown.append(f"{signal.missing} missing values")
    if unknown:
        summary += f"; condition unknown: {', '.join(unknown)}"
    if not len(intervals):
        return summary

    columns = ["start", "end", "duration"]
    if not signal.is_state:
        columns.append("peak" if condition.is_lower_bound else "low")

    def render(count: int) -> str:
        qualifier = f"; showing the {count} longest" if count < len(intervals) else ""
        rows = _rows(intervals.longest(count), condition, tz)
        return "\n".join([summary + qualifier, join_row(columns), *rows])

    return budget.require_fit(render, len(intervals))


def _rows(intervals: Intervals, condition: Condition, tz: tzinfo) -> list[str]:
    signal = intervals.signal
    clock = RunningClock(tz, clock_resolution([signal]))
    rows = []
    for first, last, duration in zip(intervals.first, intervals.last, intervals.durations):
        cells = [clock(signal.times[first]), clock(signal.times[last]), format_duration(duration)]
        if not signal.is_state:
            values = signal.values[first : last + 1]
            cells.append(format_exact(values.max() if condition.is_lower_bound else values.min()))
        rows.append(join_row(cells))
    return rows
