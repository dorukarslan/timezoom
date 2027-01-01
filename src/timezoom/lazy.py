"""A lens that loads its data when a model asks, because only the conversation tells which data."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime, timezone, tzinfo
from typing import Any

from .axis import Position
from .budget import TokenBudget, TokenCounter, estimate_tokens
from .errors import LensError, NoDataError
from .formatting import clean_text, format_window
from .lens import DEFAULT_BUDGET, EXTREME, Lens, resolve_time_zone
from .loading import reject_unknown, split_columns
from .names import match_name
from .time_parsing import Edge, parse_calendar_time
from .timestamps import Window, from_ns, to_ns
from .tools import Toolbox, ToolSpec, describe_tools

Loader = Callable[..., Any]

DEFAULT_MAX_SAMPLES = 1_000_000

_EXAMPLES = "ISO-8601, a date for that whole day, 'now', or relative to it such as 'now-6h'"
_ZOOM = (
    "Look at a period: exact statistics per signal and a timeline. Narrower periods and fewer signals "
    "reveal more detail; small periods return every raw sample exactly."
)
_RESERVED = {"signals", "signal", "start", "end", "time", "op", "value", "min_duration"}

_FARTHEST = 2**63 - 1  # nanoseconds; about the years 1677 to 2262

_logger = logging.getLogger("timezoom")


class LazyLens(Toolbox):
    """The tools of a ``Lens`` for data that is queried on demand.

    ``load(signals, start, end, **params)`` returns anything that ``Lens`` accepts.
    ``signals`` is a list of names, or None for all; ``start`` and ``end`` are aware
    datetimes and both included. It should check permissions, and may raise
    ``LensError`` with a message for the model. Other errors are logged, and the
    model only learns that loading failed.

    ``params`` maps names of further arguments that the model must fill in, such as a
    vehicle id, to their descriptions. Whatever the model must not choose belongs into
    ``load`` itself. ``signals`` lists the available names, if they are known.
    The other options are those of ``Lens``.
    """

    def __init__(
        self,
        load: Loader,
        *,
        params: Mapping[str, str] | None = None,
        signals: Iterable[str] | None = None,
        units: Mapping[str, str] | None = None,
        tz: str | tzinfo = "UTC",
        budget: int = DEFAULT_BUDGET,
        count_tokens: TokenCounter = estimate_tokens,
        precision: int | Mapping[str, int] | None = None,
        hold: bool | Iterable[str] = False,
        min_row_gain: float = 0,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self._params = dict(params or {})
        if clash := _RESERVED & {name.removeprefix("baseline_") for name in self._params}:
            raise ValueError(f"these params are already arguments of the tools: {sorted(clash)}")
        TokenBudget(budget, count_tokens)  # a wrong budget should fail now, not in a conversation
        self._load = load
        self._known = None if signals is None else list(signals)
        self._units = dict(units or {})
        self._tz = resolve_time_zone(tz)
        self._budget = budget
        self._count_tokens = count_tokens
        self._precision = precision
        self._hold = hold if isinstance(hold, bool) else {hold} if isinstance(hold, str) else set(hold)
        self._min_row_gain = min_row_gain
        if self._known is not None:
            for option, names in (("units", self._units), ("precision", precision), ("hold", self._hold)):
                if isinstance(names, (Mapping, set)):
                    reject_unknown(option, names, self._known)
        self._max_samples = max_samples
        self._now = now

    # ------------------------------------------------------------- answers

    def zoom(
        self, start: Position, end: Position, signals: Iterable[str] | None = None, **params: Any
    ) -> str:
        """Statistics and a timeline of a period, or its raw samples if they fit the budget."""
        names = self._resolve_names(signals)
        return self._ask(
            names, self._window(start, end), params, lambda lens: lens.zoom("start", "end", names)
        )

    def find(
        self,
        signal: str,
        op: str,
        value: float | str | bool,
        start: Position,
        end: Position,
        *,
        min_duration: float = 0,
        **params: Any,
    ) -> str:
        """Every interval of a period where a condition holds. ``min_duration`` is in seconds."""
        names = self._resolve_names([signal])
        return self._ask(
            names,
            self._window(start, end),
            params,
            lambda lens: lens.find(names[0], op, value, min_duration=min_duration),
        )

    def at(
        self,
        time: Position,
        start: Position,
        end: Position,
        signals: Iterable[str] | None = None,
        **params: Any,
    ) -> str:
        """Every signal's value at one moment of a period, which may be ``"max speed"``."""
        names = self._resolve_names(signals)
        needed = names
        if extreme := EXTREME.match(str(time)):
            needed = names and list(dict.fromkeys([*names, *self._resolve_names([extreme["signal"]])]))
        elif str(time).strip().lower().startswith("now"):
            time = from_ns(self._parse(time), self._tz)
        return self._ask(needed, self._window(start, end), params, lambda lens: lens.at(time, names))

    def compare(
        self,
        start: Position,
        end: Position,
        baseline_start: Position,
        baseline_end: Position,
        signals: Iterable[str] | None = None,
        **params: Any,
    ) -> str:
        """How far each signal moved from a baseline period. What lies between is not loaded."""
        names = self._resolve_names(signals)
        window, baseline = self._window(start, end), self._window(baseline_start, baseline_end)
        if window.start <= baseline.end and baseline.start <= window.end:
            both = Window(min(window.start, baseline.start), max(window.end, baseline.end))
            first, last, usual_first, usual_last = (from_ns(ns, self._tz) for ns in (*window, *baseline))
            return self._ask(
                names,
                both,
                params,
                lambda lens: lens.compare(first, last, usual_first, usual_last, names),
            )
        return self._ask(
            names,
            window,
            params,
            lambda lens: lens.compare_with(self._open(names, baseline, params)),
        )

    # --------------------------------------------------------------- tools

    @property
    def tool_specs(self) -> tuple[ToolSpec, ...]:
        described = describe_tools(_EXAMPLES, "seconds")
        period = next(tool for tool in described if tool.name == "ts_zoom").properties
        return tuple(
            self._adapt(tool, {edge: period[edge] for edge in ("start", "end")})
            for tool in described
            if tool.name != "ts_overview"
        )

    def _adapt(self, tool: ToolSpec, period: dict[str, Any]) -> ToolSpec:
        """Add the params, and make the period required: without it nothing can be loaded."""
        params = {name: {"type": "string", "description": text} for name, text in self._params.items()}
        properties = {**params, **period, **tool.properties}
        if self._known is not None:
            available = f"Available: {', '.join(self._known)}."
            for name in {"signal", "signals"} & properties.keys():
                text = f"{properties[name]['description']} {available}"
                properties[name] = {**properties[name], "description": text}
        required = tuple(dict.fromkeys([*params, *tool.required, *period]))
        description = _ZOOM if tool.name == "ts_zoom" else tool.description
        return replace(tool, description=description, properties=properties, required=required)

    # ------------------------------------------------------------- loading

    def _ask(
        self, names: list[str] | None, window: Window, params: dict[str, Any], question: Callable[[Lens], str]
    ) -> str:
        try:
            return question(self._open(names, window, params))
        except NoDataError as error:  # an answer, not a mistake of the model
            return str(error)

    def _open(self, names: list[str] | None, window: Window, params: dict[str, Any]) -> Lens:
        params = self._check_params(params)
        try:
            data = self._load(names, *(from_ns(ns, self._tz) for ns in window), **params)
            return self._build(data, names, window)
        except (LensError, NoDataError):
            raise
        except Exception as error:
            _logger.exception("loading time series failed")
            raise LensError("the data could not be loaded because of an internal error") from error

    def _build(self, data: Any, names: list[str] | None, window: Window) -> Lens:
        columns = self._with_known_names(split_columns(data))
        samples = sum(len(values) for _, values in columns.values())
        if samples > self._max_samples:
            raise LensError(
                f"this period has more than {self._max_samples:,} samples. Use a shorter one or fewer signals"
            )
        for name in names or ():  # so that the answer mentions signals without data
            if name not in columns and (self._known is not None or match_name(name, columns) is None):
                columns[name] = ([], [])
        try:
            return Lens(
                columns,
                units=self._options_for(columns, self._units),
                tz=self._tz,
                budget=self._budget,
                count_tokens=self._count_tokens,
                precision=self._options_for(columns, self._precision)
                if isinstance(self._precision, Mapping)
                else self._precision,
                hold=self._hold
                if isinstance(self._hold, bool)
                else self._options_for(columns, dict.fromkeys(self._hold)),
                period=(from_ns(window.start, self._tz), from_ns(window.end, self._tz)),
                min_row_gain=self._min_row_gain,
            )
        except NoDataError:
            label = format_window(window, self._tz)
            raise NoDataError(
                f"No data was recorded: {label}, {', '.join(names or ['all signals'])}"
            ) from None

    def _with_known_names(self, columns: dict[str, Any]) -> dict[str, Any]:
        """Databases may return names in another case than the one they were asked for.

        A column is renamed only if no other one could be meant, so that no signal gets the values of another.
        """
        if self._known is None:
            return columns
        meant = {name: match_name(name, self._known) for name in columns}
        candidates = Counter(meant.values())
        return {
            known if known and known not in columns and candidates[known] == 1 else name: columns[name]
            for name, known in meant.items()
        }

    def _options_for(self, columns: Iterable[str], options: Mapping[str, Any]) -> dict[str, Any]:
        """The options of the loaded signals. The case may differ only if the names are not known for sure."""
        if self._known is not None:
            return {name: options[name] for name in columns if name in options}
        matches = {name: match_name(name, options) for name in columns}
        return {name: options[option] for name, option in matches.items() if option is not None}

    def _check_params(self, params: dict[str, Any]) -> dict[str, str]:
        if unknown := params.keys() - self._params.keys():
            raise TypeError(f"unknown params: {sorted(unknown)}")
        if missing := [name for name in self._params if name not in params]:
            raise LensError(f"missing argument(s) {', '.join(missing)}")
        return {name: str(value) for name, value in params.items()}

    def _resolve_names(self, signals: Iterable[str] | None) -> Any:
        """The names to load, or None for all. Unknown names are rejected if the names are known."""
        requested = [signals] if isinstance(signals, str) else [str(name) for name in signals or ()]
        if self._known is None or not requested:
            return list(dict.fromkeys(requested)) or self._known
        matches = {name: match_name(name, self._known) for name in requested}
        if unknown := [clean_text(name) for name, match in matches.items() if match is None]:
            raise LensError(
                f"unknown signal(s) {', '.join(unknown)}. Available: {', '.join(self._known[:40])}"
            )
        return list(dict.fromkeys(matches.values()))

    # --------------------------------------------------------------- times

    def _parse(self, value: Position, edge: Edge | None = None) -> int:
        ns = parse_calendar_time(value, to_ns(self._now(), self._tz), self._tz, edge)
        if abs(ns) > _FARTHEST:
            raise LensError(f"the time '{str(value)[:30]}' is too far away")
        return ns

    def _window(self, start: Position, end: Position) -> Window:
        """The requested period, without the future: nothing can be recorded there yet."""
        now = self._parse("now")
        window = Window(self._parse(start, "start"), min(self._parse(end, "end"), now))
        if window.start > now:
            raise LensError("this period is in the future")
        if window.end < window.start:
            raise LensError("end is before start")
        return window
