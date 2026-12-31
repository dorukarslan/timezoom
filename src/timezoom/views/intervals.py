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
from ..series import Series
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
    silences = _describe_silences(signal, window, tz)
    if not len(intervals):
        return "\n".join([heading, _describe_absence(signal, condition), *silences])

    summary = (
        f"{len(intervals)} interval(s), total {format_duration(intervals.durations.sum())}, "
        f"{len(signal)} samples checked"
    )
    columns = ["start", "end", "duration"]
    if not signal.is_state:
        columns.append("peak" if condition.is_lower_bound else "low")

    def render(count: int) -> str:
        qualifier = f"; showing the {count} longest" if count < len(intervals) else ""
        rows = _rows(intervals.longest(count), condition, tz)
        return "\n".join([heading, summary + qualifier, join_row(columns), *rows, *silences])

    return budget.require_fit(render, len(intervals))


def _describe_absence(signal: Series, condition: Condition) -> str:
    """Say plainly that nothing was found. Models read hedged wording as "yes"."""
    if condition.holds(signal.values).any():
        finding = "the condition never held that long"
    else:
        finding = "no recorded sample meets this condition"
    if not signal.is_state:
        low, high = format_exact(signal.values.min()), format_exact(signal.values.max())
        finding += f" (recorded values: {low} to {high})"
    return f"0 interval(s): {finding}. {len(signal)} samples checked."


def _describe_silences(signal: Series, window: Window, tz: tzinfo) -> list[str]:
    """When data is missing, apart from the result so that it does not cast doubt on it."""
    facts = format_holes(signal.holes(window), standalone_clock([signal], tz))
    if signal.missing:
        facts.append(f"{signal.missing} missing values")
    return [f"Not recorded, so not checked: {', '.join(facts)}"] if facts else []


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
