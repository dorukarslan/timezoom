"""The main view of a time window: raw samples if they fit, otherwise a summary."""

from __future__ import annotations

from collections.abc import Sequence

from ..axis import Axis
from ..budget import TokenBudget
from ..peers import describe_outliers, find_outliers
from ..series import Series
from ..timestamps import Window
from .raw import render_raw
from .statistics import StatisticsView
from .timeline import Timeline

_MAX_ROWS = 400
_MIN_TOKENS_PER_ROW = 4
_USEFUL_CUTS = 8  # drop columns rather than show a timeline with fewer cuts


def render_window(
    label: str,
    signals: Sequence[Series],
    window: Window,
    axis: Axis,
    budget: TokenBudget,
    *,
    allow_raw: bool,
    min_row_gain: float = 0,
) -> str:
    samples = sum(signal.recorded for signal in signals)
    heading = f"{label} | {samples} samples"
    if not any(len(signal) for signal in signals):
        return f"{heading}\nNo samples in this window."
    if allow_raw and samples <= budget.limit:  # each sample costs at least one token
        text = render_raw(heading, signals, window, axis)
        if budget.fits(text):
            return text
    return _render_summary(heading, signals, window, axis, budget, min_row_gain)


def _render_summary(
    heading: str,
    signals: Sequence[Series],
    window: Window,
    axis: Axis,
    budget: TokenBudget,
    min_row_gain: float,
) -> str:
    """Statistics in up to half of the budget, and a timeline in the rest."""
    if outliers := find_outliers(signals):
        heading += f"\n{describe_outliers(outliers)}"
        unusual = {outlier.signal.name: outlier.signal for outlier in outliers}
        signals = [*unusual.values(), *(signal for signal in signals if signal.name not in unusual)]
    statistics = StatisticsView.create(heading, signals, window, axis, budget)
    top = budget.half().largest_fit(statistics.render, len(signals)) or statistics.heading

    max_rows = min(_MAX_ROWS, budget.limit // _MIN_TOKENS_PER_ROW)

    def plan(columns: Sequence[Series]) -> Timeline:
        return Timeline.plan(columns, window, max_rows, axis.smallest_cell, min_row_gain)

    timeline = plan(signals)
    varying = timeline.varying_signals
    if not varying:
        return f"{top}\nAll signals are constant in this window."

    useful_cuts = min(_USEFUL_CUTS, len(timeline.cuts))
    shown = varying
    if len(shown) < len(signals):
        timeline = plan(shown)

    def render(cut_count: int) -> str:
        return f"{top}\n{timeline.render(cut_count, axis, hidden_signals=len(varying) - len(shown))}"

    while len(shown) > 1 and not budget.fits(render(useful_cuts)):
        shown = shown[: max(1, len(shown) * 2 // 3)]
        timeline = plan(shown)

    text = budget.largest_fit(render, len(timeline.cuts))
    return text or budget.require_fit(statistics.render, len(signals))
