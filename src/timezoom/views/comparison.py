"""The answer to "is this normal?": signals ranked by their shift from a baseline."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np

from ..budget import TokenBudget
from ..formatting import decimals_for, format_number, join_row
from ..series import Series

_LEGEND = "cells: mean [p5..p95]; shift in baseline standard deviations"
_HEADER = "signal|baseline|window|shift"
# Ranks a full change of state like a shift of three standard deviations.
_STATE_SHIFT_WEIGHT = 3


class _RankedRow(NamedTuple):
    score: float
    text: str


def render_comparison(heading: str, pairs: Iterable[tuple[Series, Series]], budget: TokenBudget) -> str:
    """Compare (window, baseline) pairs of the same signal."""
    rows = sorted((_compare(window, baseline) for window, baseline in pairs), key=lambda row: -row.score)

    def render(count: int) -> str:
        lines = [heading, _LEGEND, _HEADER, *(row.text for row in rows[:count])]
        if count < len(rows):
            lines.append(f"({len(rows) - count} smaller shifts omitted)")
        return "\n".join(lines)

    return budget.require_fit(render, len(rows))


def _compare(window: Series, baseline: Series) -> _RankedRow:
    if not len(window) or not len(baseline):
        empty_side = "baseline" if len(window) else "window"
        return _RankedRow(math.inf, join_row([window.name, f"no data in {empty_side}"]))
    if window.is_state:
        return _compare_states(window, baseline)
    return _compare_numbers(window, baseline)


def _compare_states(window: Series, baseline: Series) -> _RankedRow:
    """Report the state whose share of time changed the most."""
    before, after = baseline.state_shares(), window.state_shares()
    changes = np.abs(after - before)
    state = int(changes.argmax())
    change = f"share of '{window.labels[state]}': {before[state]:.0%} -> {after[state]:.0%}"
    return _RankedRow(changes[state] * _STATE_SHIFT_WEIGHT, join_row([window.name, change]))


def _compare_numbers(window: Series, baseline: Series) -> _RankedRow:
    decimals = decimals_for(max(window.spread, baseline.spread))
    difference = float(window.values.mean() - baseline.values.mean())
    deviation = float(baseline.values.std())
    if deviation > 0:
        score = abs(difference) / deviation
        shift = f"{difference / deviation:+.1f} sd"
    else:
        score = math.inf if difference else 0.0
        shift = "baseline constant"
    cells = [window.title, _distribution(baseline, decimals), _distribution(window, decimals), shift]
    return _RankedRow(score, join_row(cells))


def _distribution(signal: Series, decimals: int) -> str:
    mean = signal.values.mean()
    low, high = np.percentile(signal.values, [5, 95]).tolist()
    return (
        f"{format_number(mean, decimals)} [{format_number(low, decimals)}..{format_number(high, decimals)}]"
    )
