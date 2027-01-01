"""The answer to "what were all the values at that moment?"."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..axis import Axis
from ..budget import TokenBudget
from ..formatting import TimeFormatter, format_exact, join_row
from ..series import Series

_NOTE = "Each value is the last sample at or before this moment; @ gives its time if it is earlier"


def render_moment(
    heading: str, signals: Sequence[Series], moment: int, axis: Axis, budget: TokenBudget
) -> str:
    """One row per signal. Values are never interpolated or carried across a data gap."""
    format_time = axis.standalone_clock(signals)
    rows = [join_row([signal.title, _describe(signal, moment, format_time)]) for signal in signals]

    def render(count: int) -> str:
        lines = [heading, _NOTE, "signal|value", *rows[:count]]
        if count < len(rows):
            lines.append(f"({len(rows) - count} signals not shown; name them to see them)")
        return "\n".join(lines)

    return budget.require_fit(render, len(rows))


def _describe(signal: Series, moment: int, format_time: TimeFormatter) -> str:
    following = int(np.searchsorted(signal.times, moment, "right"))
    latest = following - 1

    def sample(position: int) -> str:
        return f"{_value(signal, position)} @{format_time(int(signal.times[position]))}"

    if latest >= 0 and signal.times[latest] == moment:
        return _value(signal, latest)
    if latest >= 0 and not signal.is_silent_at(moment, latest):
        return sample(latest)
    neighbours = []
    if latest >= 0:
        neighbours.append(f"last {sample(latest)}")
    if following < len(signal):
        neighbours.append(f"next {sample(following)}")
    return f"no data ({', '.join(neighbours)})" if neighbours else "no data"


def _value(signal: Series, position: int) -> str:
    value = signal.values[position]
    return signal.labels[int(value)] if signal.is_state else format_exact(value)
