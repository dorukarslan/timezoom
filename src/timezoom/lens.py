"""The public entry point: load signals once, let a model look at them."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import timezone, tzinfo
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np

from .axis import Axis, Position, StepAxis, TimeAxis
from .budget import TokenBudget, TokenCounter, estimate_tokens
from .conditions import Condition, find_intervals
from .errors import LensError, NoDataError
from .formatting import clean_text, format_exact
from .loading import counts_steps, load_signals, reject_unknown
from .names import match_name
from .series import Series
from .timestamps import SECOND, Window
from .tools import Toolbox, ToolSpec, describe_tools
from .views.comparison import render_comparison
from .views.intervals import render_intervals
from .views.moment import render_moment
from .views.window import render_window

DEFAULT_BUDGET = 1500

_NAMES_IN_ERROR = 40
EXTREME = re.compile(r"^\s*(?P<kind>min|max)(?:imum)?\s+(?:of\s+)?(?P<signal>.*\S)\s*$", re.IGNORECASE)
_TOLERATED_SPACINGS = 2  # a complete day ends with a sample shortly before midnight


class Lens(Toolbox):
    """A token-budgeted, zoomable view over many time series.

    ``data`` is a pandas DataFrame or Series with a DatetimeIndex, or a mapping of
    ``name -> (times, values)`` when signals have different sampling rates.

    ``count_tokens`` measures the budget; pass a real tokenizer to make it exact.
    ``precision`` rounds values to that many decimals, for all signals or by name.
    ``hold`` names the signals that are recorded only when they change, or is True for all.
    ``axis="step"`` reads positions as numbered steps, such as those of a training run.
    ``period`` is the time the data was queried for, if silence at its edges matters.
    ``min_row_gain`` leaves out timeline rows that explain less than this share of the variation.
    """

    def __init__(
        self,
        data: Any,
        *,
        units: Mapping[str, str] | None = None,
        tz: str | tzinfo = "UTC",
        budget: int = DEFAULT_BUDGET,
        count_tokens: TokenCounter = estimate_tokens,
        precision: int | Mapping[str, int] | None = None,
        hold: bool | Iterable[str] = False,
        axis: Literal["time", "step"] | None = None,
        period: tuple[Position, Position] | None = None,
        min_row_gain: float = 0,
    ):
        self._axis = _resolve_axis(axis, data, tz)
        self._budget = TokenBudget(budget, count_tokens)
        if not 0 <= min_row_gain < 1:
            raise ValueError("min_row_gain must be at least 0 and below 1")
        self._min_row_gain = min_row_gain
        signals = load_signals(data, units or {}, self._axis, precision)
        self._extent = _extent(signals.values()) if period is None else self._parse_period(period)
        self._signals = self._prepare(signals, hold, clip=period is not None)

    @property
    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return describe_tools(self._axis.examples, self._axis.unit, self._axis.format_window(self._extent))

    def overview(self, signals: Iterable[str] | None = None, *, budget: int | None = None) -> str:
        """Exact statistics per signal plus a timeline of the full range."""
        label = self._axis.format_window(self._extent)
        return self._render_window(label, self._select(signals), self._extent, budget, allow_raw=False)

    def zoom(
        self,
        start: Position,
        end: Position,
        signals: Iterable[str] | None = None,
        *,
        budget: int | None = None,
    ) -> str:
        """The same view on a smaller window; raw samples once they fit the budget."""
        window, label = self._window(start, end)
        selected = [signal.window(window) for signal in self._select(signals)]
        return self._render_window(label, selected, window, budget, allow_raw=True)

    def find(
        self,
        signal: str,
        op: str,
        value: float | str | bool,
        *,
        min_duration: float = 0,
        start: Position | None = None,
        end: Position | None = None,
        budget: int | None = None,
    ) -> str:
        """Every interval where a condition holds, evaluated on all raw samples.

        ``min_duration`` is in seconds, or in steps.
        """
        (selected,) = self._select([signal])
        window, label = self._window(start, end)
        condition = Condition.parse(selected, op, value)
        shortest = min_duration * SECOND
        if not 0 <= shortest < math.inf:
            raise LensError(f"min_duration must be a number of {self._axis.unit}, 0 or more")
        intervals = find_intervals(selected.window(window), condition, shortest)

        heading = f"{selected.name} {condition.operator} {value}{selected.unit}"
        if min_duration:
            heading += f" for at least {self._axis.format_duration(shortest)}"
        heading += f" | {label}"
        return render_intervals(heading, intervals, condition, window, self._axis, self._budget_for(budget))

    def compare(
        self,
        start: Position,
        end: Position,
        baseline_start: Position,
        baseline_end: Position,
        signals: Iterable[str] | None = None,
        *,
        budget: int | None = None,
    ) -> str:
        """Per-signal change between a window and a baseline, largest shift first."""
        window, label = self._window(start, end)
        baseline, baseline_label = self._window(baseline_start, baseline_end)
        heading = f"window: {label}\nbaseline: {baseline_label}"
        pairs = [(signal, signal) for signal in self._select(signals)]
        return render_comparison(heading, pairs, window, baseline, self._budget_for(budget))

    def compare_with(self, baseline: Lens) -> str:
        """Like ``compare``, for two recordings that were loaded separately."""
        heading = "\n".join(
            f"{role}: {lens._axis.format_window(lens._extent)}"
            for role, lens in (("window", self), ("baseline", baseline))
        )
        names = dict.fromkeys([*self._signals, *baseline._signals])
        pairs = [(self._signal_or_empty(name), baseline._signal_or_empty(name)) for name in names]
        return render_comparison(heading, pairs, self._extent, baseline._extent, self._budget)

    def _signal_or_empty(self, name: str) -> Series:
        return self._signals.get(name) or Series(name, np.zeros(0, "int64"), np.zeros(0))

    def at(self, time: Position, signals: Iterable[str] | None = None, *, budget: int | None = None) -> str:
        """Every signal's value at one moment.

        ``time`` may also be ``"max speed"`` or ``"min speed"``: the moment at which
        that signal reached its highest or lowest value.
        """
        moment, reason = self._moment(time)
        heading = f"At {self._axis.format_moment(moment)}{reason}"
        return render_moment(heading, self._select(signals), moment, self._axis, self._budget_for(budget))

    def _parse_period(self, period: tuple[Position, Position]) -> Window:
        start, end = period
        nowhere = Window(0, 0)
        if any(str(edge).strip().lower().startswith(("start", "end", "now")) for edge in period):
            raise ValueError("period needs absolute times")
        window = Window(
            self._axis.parse(start, nowhere, "start"),
            self._axis.parse(end, nowhere, "end"),
        )
        if window.end < window.start:
            raise ValueError("the period ends before it starts")
        return window

    def _prepare(
        self, signals: dict[str, Series], hold: bool | Iterable[str], *, clip: bool
    ) -> dict[str, Series]:
        """Mark held signals, and cut everything to the period that was asked for."""
        names = {hold} if isinstance(hold, str) else set(signals if hold is True else hold or ())
        reject_unknown("hold", names, signals)
        for name in names:
            signals[name] = signals[name].hold(self._extent.end)
        if clip:
            signals = {name: signal.window(self._extent) for name, signal in signals.items()}
        if not any(len(signal) for signal in signals.values()):
            raise NoDataError("no data points")
        return signals

    def _render_window(
        self, label: str, signals: list[Series], window: Window, budget: int | None, *, allow_raw: bool
    ) -> str:
        return render_window(
            label,
            signals,
            window,
            self._axis,
            self._budget_for(budget),
            allow_raw=allow_raw,
            min_row_gain=self._min_row_gain,
        )

    def _budget_for(self, limit: int | None) -> TokenBudget:
        return self._budget if limit is None else self._budget.with_limit(limit)

    def _select(self, names: Iterable[str] | None) -> list[Series]:
        """Look up signals by name; no names means all of them."""
        requested = [names] if isinstance(names, str) else names or ()
        requested = list(dict.fromkeys(clean_text(str(name)) for name in requested))
        if not requested:
            return list(self._signals.values())
        matches = {name: match_name(name, self._signals) for name in requested}
        if unknown := [name for name, match in matches.items() if match is None]:
            raise LensError(f"unknown signal(s) {', '.join(unknown)}. Available: {self._available_names()}")
        return [self._signals[name] for name in dict.fromkeys(matches.values()) if name is not None]

    def _available_names(self) -> str:
        names = list(self._signals)
        listed = ", ".join(names[:_NAMES_IN_ERROR])
        return listed if len(names) <= _NAMES_IN_ERROR else f"{listed}, ... ({len(names)} total)"

    def _moment(self, time: Position) -> tuple[int, str]:
        """Resolve a moment, and say why it was chosen if it is the extreme of a signal."""
        if isinstance(time, str) and (match := EXTREME.match(time)):
            (signal,) = self._select([match["signal"]])
            return _find_extreme(signal, match["kind"].lower())
        moment = self._axis.parse(time, self._extent)
        if not self._extent.start <= moment <= self._extent.end:
            raise LensError(f"this moment is outside the data. {self._advice()}")
        return moment, ""

    def _advice(self) -> str:
        period = self._axis.format_window(self._extent)
        return f"The data covers {period}. Call the tool again with a {self._axis.word} in this period"

    def _window(self, start: Position | None, end: Position | None) -> tuple[Window, str]:
        """Resolve time expressions and clip them to the data. Also return a label that says so."""
        extent = self._extent
        requested = Window(
            extent.start if start is None else self._axis.parse(start, extent, "start"),
            extent.end if end is None else self._axis.parse(end, extent, "end"),
        )
        if requested.end < requested.start:
            raise LensError("end is before start")
        if requested.end < extent.start or requested.start > extent.end:
            raise LensError(f"this window is outside the data. {self._advice()}")
        window = Window(max(requested.start, extent.start), min(requested.end, extent.end))
        label = self._axis.format_window(window)
        if extent.start - requested.start > self._tolerance_at(extent.start):
            label += ", no data before the start"
        if requested.end - extent.end > self._tolerance_at(extent.end):
            label += ", no data after the end"
        return window, label

    def _tolerance_at(self, edge: int) -> float:
        """How long a silence beyond this edge of the data is normal, judged by the fastest signal there.

        Signals without a usual spacing, such as held ones, say nothing about it.
        """
        tolerances = [
            (signal.usual_spacing * _TOLERATED_SPACINGS, signal)
            for signal in self._signals.values()
            if len(signal) and signal.usual_spacing
        ]
        return min(
            (
                tolerance
                for tolerance, signal in tolerances
                if min(abs(edge - int(signal.times[0])), abs(edge - int(signal.times[-1]))) <= tolerance
            ),
            default=0,
        )


def _resolve_axis(kind: str | None, data: Any, tz: str | tzinfo) -> Axis:
    if kind not in (None, "time", "step"):
        raise ValueError("axis must be 'time' or 'step'")
    if kind == "step" or (kind is None and counts_steps(data)):
        return StepAxis()
    return TimeAxis(resolve_time_zone(tz))


def resolve_time_zone(tz: str | tzinfo) -> tzinfo:
    if not isinstance(tz, str):
        return tz
    return timezone.utc if tz.upper() == "UTC" else ZoneInfo(tz)


def _find_extreme(signal: Series, kind: str) -> tuple[int, str]:
    if signal.is_state:
        raise LensError(f"'{signal.name}' is a state signal and has no {kind}")
    if not len(signal):
        raise LensError(f"'{signal.name}' has no samples")
    extreme = signal.values.max() if kind == "max" else signal.values.min()
    positions = np.flatnonzero(signal.values == extreme)
    reason = f", {kind} of {signal.name}: {format_exact(extreme)}{signal.unit}"
    if len(positions) > 1:
        reason += f" (first of {len(positions)} samples)"
    return int(signal.times[positions[0]]), reason


def _extent(signals: Iterable[Series]) -> Window:
    filled = [signal for signal in signals if len(signal)]
    if not filled:
        raise NoDataError("no data points")
    return Window(
        min(int(signal.times[0]) for signal in filled), max(int(signal.times[-1]) for signal in filled)
    )
