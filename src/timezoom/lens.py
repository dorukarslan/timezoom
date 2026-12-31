"""The public entry point: load signals once, let a model look at them."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

from . import tools
from .budget import TokenBudget, TokenCounter, estimate_tokens
from .conditions import Condition, find_intervals
from .errors import LensError
from .formatting import clean_text, format_duration, format_window
from .loading import load_signals
from .series import Series
from .time_parsing import parse_time
from .timestamps import SECOND, Window
from .views.comparison import render_comparison
from .views.intervals import render_intervals
from .views.window import render_window

DEFAULT_BUDGET = 1500

_NAMES_IN_ERROR = 40

TimeLike = str | datetime


class Lens:
    """A token-budgeted, zoomable view over many time series.

    ``data`` is a pandas DataFrame with a DatetimeIndex, or a mapping of
    ``name -> (times, values)`` when signals have different sampling rates.
    ``count_tokens`` measures the budget; pass a real tokenizer to make it exact.
    """

    def __init__(
        self,
        data: Any,
        *,
        units: Mapping[str, str] | None = None,
        tz: str | tzinfo = "UTC",
        budget: int = DEFAULT_BUDGET,
        count_tokens: TokenCounter = estimate_tokens,
    ):
        self._tz = _resolve_time_zone(tz)
        self._budget = TokenBudget(budget, count_tokens)
        self._signals = load_signals(data, units or {}, self._tz)
        self._extent = _extent(self._signals.values())

    def overview(self, signals: Iterable[str] | None = None, *, budget: int | None = None) -> str:
        """Exact statistics per signal plus a timeline of the full range."""
        label = format_window(self._extent, self._tz)
        return render_window(
            label, self._select(signals), self._extent, self._tz, self._budget_for(budget), allow_raw=False
        )

    def zoom(
        self,
        start: TimeLike,
        end: TimeLike,
        signals: Iterable[str] | None = None,
        *,
        budget: int | None = None,
    ) -> str:
        """The same view on a smaller window; raw samples once they fit the budget."""
        window, label = self._window(start, end)
        selected = [signal.window(window) for signal in self._select(signals)]
        return render_window(label, selected, window, self._tz, self._budget_for(budget), allow_raw=True)

    def find(
        self,
        signal: str,
        op: str,
        value: float | str | bool,
        *,
        min_duration: float = 0,
        start: TimeLike | None = None,
        end: TimeLike | None = None,
        budget: int | None = None,
    ) -> str:
        """Every interval where a condition holds, evaluated on all raw samples.

        ``min_duration`` is in seconds.
        """
        (selected,) = self._select([signal])
        window, label = self._window(start, end)
        condition = Condition.parse(selected, op, value)
        shortest = min_duration * SECOND
        if not 0 <= shortest < math.inf:
            raise LensError("min_duration must be a number of seconds, 0 or more")
        intervals = find_intervals(selected.window(window), condition, shortest)

        heading = f"{selected.name} {op} {value}{selected.unit}"
        if min_duration:
            heading += f" for at least {format_duration(shortest)}"
        heading += f" | {label}"
        return render_intervals(heading, intervals, condition, self._tz, self._budget_for(budget))

    def compare(
        self,
        start: TimeLike,
        end: TimeLike,
        baseline_start: TimeLike,
        baseline_end: TimeLike,
        signals: Iterable[str] | None = None,
        *,
        budget: int | None = None,
    ) -> str:
        """Per-signal change between a window and a baseline, largest shift first."""
        window, label = self._window(start, end)
        baseline, baseline_label = self._window(baseline_start, baseline_end)
        heading = f"window: {label}\nbaseline: {baseline_label}"
        pairs = [(signal.window(window), signal.window(baseline)) for signal in self._select(signals)]
        return render_comparison(heading, pairs, self._budget_for(budget))

    def tools(self, provider: str = "openai") -> list[dict[str, Any]]:
        """Tool definitions for 'anthropic', 'openai', 'openai-responses', 'mistral' or 'gemini'."""
        return tools.definitions(provider)

    def call(self, name: str, arguments: Mapping[str, Any] | str | None = None) -> str:
        """Run a tool call from a model. Bad arguments come back as text, not exceptions."""
        try:
            return tools.run(self, name, arguments)
        except LensError as error:
            return f"Error: {error}"

    def _budget_for(self, limit: int | None) -> TokenBudget:
        return self._budget if limit is None else self._budget.with_limit(limit)

    def _select(self, names: Iterable[str] | None) -> list[Series]:
        """Look up signals by name; no names means all of them."""
        requested = [names] if isinstance(names, str) else names or ()
        requested = list(dict.fromkeys(clean_text(str(name)) for name in requested))
        if not requested:
            return list(self._signals.values())
        if unknown := [name for name in requested if name not in self._signals]:
            raise LensError(f"unknown signal(s) {', '.join(unknown)}. Available: {self._available_names()}")
        return [self._signals[name] for name in requested]

    def _available_names(self) -> str:
        names = list(self._signals)
        listed = ", ".join(names[:_NAMES_IN_ERROR])
        return listed if len(names) <= _NAMES_IN_ERROR else f"{listed}, ... ({len(names)} total)"

    def _window(self, start: TimeLike | None, end: TimeLike | None) -> tuple[Window, str]:
        """Resolve time expressions and clip them to the data. Also return a label that says so."""
        extent = self._extent
        requested = Window(
            extent.start if start is None else parse_time(start, extent, self._tz),
            extent.end if end is None else parse_time(end, extent, self._tz),
        )
        if requested.end < requested.start:
            raise LensError("end is before start")
        if requested.end < extent.start or requested.start > extent.end:
            raise LensError(f"window is outside the data ({format_window(extent, self._tz)})")
        window = Window(max(requested.start, extent.start), min(requested.end, extent.end))
        label = format_window(window, self._tz)
        if requested.start < extent.start:
            label += ", no data before the start"
        if requested.end > extent.end:
            label += ", no data after the end"
        return window, label


def _resolve_time_zone(tz: str | tzinfo) -> tzinfo:
    if not isinstance(tz, str):
        return tz
    return timezone.utc if tz.upper() == "UTC" else ZoneInfo(tz)


def _extent(signals: Iterable[Series]) -> Window:
    filled = [signal for signal in signals if len(signal)]
    if not filled:
        raise ValueError("no data points")
    return Window(
        min(int(signal.times[0]) for signal in filled), max(int(signal.times[-1]) for signal in filled)
    )
