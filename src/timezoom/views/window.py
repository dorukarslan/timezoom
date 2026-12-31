"""The main view of a time window: raw samples if they fit, otherwise a summary."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import tzinfo

from ..budget import TokenBudget
from ..formatting import format_window
from ..series import Series
from ..timestamps import Window
from .raw import render_raw
from .statistics import StatisticsView
from .timeline import Timeline

_MAX_ROWS = 400
_MIN_TOKENS_PER_ROW = 4
_USEFUL_CUTS = 8  # drop columns rather than show a timeline with fewer cuts


def render_window(
    signals: Sequence[Series], window: Window, tz: tzinfo, budget: TokenBudget, *, allow_raw: bool
) -> str:
    samples = sum(len(signal) for signal in signals)
    heading = f"{format_window(window, tz)} | {samples} samples"
    if not samples:
        return f"{heading}\nNo samples in this window."
    if allow_raw and samples <= budget.limit:  # each sample costs at least one token
        text = render_raw(heading, signals, tz)
        if budget.fits(text):
            return text
    return _render_summary(heading, signals, window, tz, budget)


def _render_summary(
    heading: str, signals: Sequence[Series], window: Window, tz: tzinfo, budget: TokenBudget
) -> str:
    """Statistics in up to half of the budget, and a timeline in the rest."""
    statistics = StatisticsView.create(heading, signals, tz, budget)
    top = budget.half().largest_fit(statistics.render, len(signals)) or statistics.heading

    max_rows = min(_MAX_ROWS, budget.limit // _MIN_TOKENS_PER_ROW)
    timeline = Timeline.plan(signals, window, max_rows)
    varying = timeline.varying_signals
    if not varying:
        return f"{top}\nAll signals are constant in this window."

    useful_cuts = min(_USEFUL_CUTS, len(timeline.cuts))
    shown = varying
    if len(shown) < len(signals):
        timeline = Timeline.plan(shown, window, max_rows)

    def render(cut_count: int) -> str:
        return f"{top}\n{timeline.render(cut_count, tz, hidden_signals=len(varying) - len(shown))}"

    while len(shown) > 1 and not budget.fits(render(useful_cuts)):
        shown = shown[: max(1, len(shown) * 2 // 3)]
        timeline = Timeline.plan(shown, window, max_rows)

    text = budget.largest_fit(render, len(timeline.cuts))
    return text or budget.require_fit(statistics.render, len(signals))
