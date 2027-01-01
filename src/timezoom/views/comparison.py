"""The answer to "is this normal?": signals ranked by their shift from a baseline."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np

from ..budget import TokenBudget
from ..formatting import decimals_for, format_number, join_row
from ..series import Series, align_states
from ..timestamps import Window

_LEGEND = "cells: mean [p5..p95]; shift in baseline standard deviations"
_COVERAGE_LEGEND = "; coverage = share of the window that has data"
_HEADER = "signal|baseline|window|shift"
# Ranks a full change of state like a shift of three standard deviations.
_STATE_SHIFT_WEIGHT = 3


class _Sample(NamedTuple):
    """One signal in one window, and how much of that window has data."""

    signal: Series
    coverage: str  # empty when complete

    @classmethod
    def take(cls, signal: Series, window: Window) -> _Sample:
        part = signal.window(window)
        silent = part.holes(window).duration if len(part) else 0
        # Rounded down, so that an incomplete window never claims 100%.
        coverage = f"coverage {math.floor(100 * (1 - silent / window.duration))}%" if silent else ""
        return cls(part, coverage)


class _RankedRow(NamedTuple):
    score: float
    text: str


def render_comparison(
    heading: str,
    pairs: Iterable[tuple[Series, Series]],
    window: Window,
    baseline: Window,
    budget: TokenBudget,
) -> str:
    """Compare signals in a window with a baseline. Each pair holds one signal as recorded for both."""
    samples = [
        (_Sample.take(current, window), _Sample.take(usual, baseline))
        for current, usual in itertools.starmap(align_states, pairs)
    ]
    rows = sorted((_compare(*pair) for pair in samples), key=lambda row: -row.score)

    is_incomplete = any(sample.coverage for pair in samples for sample in pair)
    legend = _LEGEND + (_COVERAGE_LEGEND if is_incomplete else "")

    def render(count: int) -> str:
        lines = [heading, legend, _HEADER, *(row.text for row in rows[:count])]
        if count < len(rows):
            lines.append(f"({len(rows) - count} smaller shifts omitted)")
        return "\n".join(lines)

    return budget.require_fit(render, len(rows))


def _compare(window: _Sample, baseline: _Sample) -> _RankedRow:
    signal = window.signal
    if not len(signal) or not len(baseline.signal):
        empty_side = "baseline" if len(signal) else "window"
        return _RankedRow(math.inf, join_row([signal.name, f"no data in {empty_side}"]))
    if signal.is_state != baseline.signal.is_state:
        return _RankedRow(math.inf, join_row([signal.name, "numbers in one window, states in the other"]))
    if signal.is_state:
        return _compare_states(window, baseline)
    return _compare_numbers(window, baseline)


def _compare_states(window: _Sample, baseline: _Sample) -> _RankedRow:
    """Report the state whose share of time changed the most."""
    before, after = baseline.signal.state_shares(), window.signal.state_shares()
    changes = np.abs(after - before)
    state = int(changes.argmax())
    old = _with_coverage(f"{before[state]:.0%}", baseline)
    new = _with_coverage(f"{after[state]:.0%}", window)
    change = f"share of '{window.signal.labels[state]}': {old} -> {new}"
    return _RankedRow(changes[state] * _STATE_SHIFT_WEIGHT, join_row([window.signal.name, change]))


def _compare_numbers(window: _Sample, baseline: _Sample) -> _RankedRow:
    decimals = decimals_for(max(window.signal.spread, baseline.signal.spread))
    difference = window.signal.mean() - baseline.signal.mean()
    deviation = baseline.signal.deviation()
    if deviation > 0:
        score = abs(difference) / deviation
        shift = f"{difference / deviation:+.1f} sd"
    else:
        score = math.inf if difference else 0.0
        shift = "baseline constant"
    cells = [window.signal.title, _distribution(baseline, decimals), _distribution(window, decimals), shift]
    return _RankedRow(score, join_row(cells))


def _distribution(sample: _Sample, decimals: int) -> str:
    mean = format_number(sample.signal.mean(), decimals)
    low, high = (format_number(value, decimals) for value in sample.signal.percentiles(5, 95))
    return _with_coverage(f"{mean} [{low}..{high}]", sample)


def _with_coverage(text: str, sample: _Sample) -> str:
    return f"{text}, {sample.coverage}" if sample.coverage else text
