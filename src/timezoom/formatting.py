"""Small text building blocks shared by all views."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime, tzinfo

import numpy as np

from .series import Holes, Series
from .timestamps import MICROSECOND, MILLISECOND, MINUTE, SECOND, Window, from_ns

TimeFormatter = Callable[[int], str]

_SIGNIFICANT_DIGITS = 3
_LARGEST_EXACT_INTEGER = 1e15
_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_GAPS_LISTED = 3


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def clean_text(text: str) -> str:
    """Make a name or label safe to print: it cannot start a new line or a new cell."""
    return _CONTROL_CHARACTERS.sub(" ", text).replace("|", "¦")


def join_row(cells: Iterable[str]) -> str:
    return "|".join(cells)


def decimals_for(spread: float) -> int:
    """Decimals that resolve a signal's spread to three significant digits."""
    if spread <= 0:
        return _SIGNIFICANT_DIGITS
    return int(np.clip(_SIGNIFICANT_DIGITS - 1 - np.floor(np.log10(spread)), 0, 9))


def format_number(value: float, decimals: int) -> str:
    """Round, then drop trailing zeros and a negative zero."""
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def format_exact(value: float) -> str:
    """Shortest text that reads back as the same number."""
    value = float(value)
    if value.is_integer() and abs(value) < _LARGEST_EXACT_INTEGER:
        return str(int(value))
    return repr(value)


def format_duration(ns: float) -> str:
    """The two largest units: ``4m38s``, ``7h59m``, ``2.5s``."""
    seconds = ns / SECOND
    if seconds < 1:
        return f"{seconds * 1000:g}ms"
    if seconds < 60:
        return f"{seconds:.3g}s"
    remaining = round(seconds)
    parts = []
    for unit, size in _DURATION_UNITS:
        amount, remaining = divmod(remaining, size)
        if amount:
            parts.append(f"{amount}{unit}")
    return "".join(parts[:2])


def format_window(window: Window, tz: tzinfo) -> str:
    moments = [from_ns(ns, tz) for ns in window]
    start, end = (f"{moment:%Y-%m-%d} {format_clock(moment, SECOND)}" for moment in moments)
    return f"{start} to {end} ({tz}, {format_duration(window.duration)})"


def format_holes(holes: Holes, format_time: TimeFormatter, *, list_gaps: bool = True) -> list[str]:
    facts = []
    if holes.before:
        facts.append(
            f"no data before {format_time(holes.before.end)} ({format_duration(holes.before.duration)})"
        )
    if holes.gaps:
        if list_gaps:
            facts.append(_format_gaps(holes.gaps, format_time))
        else:
            total = sum(gap.duration for gap in holes.gaps)
            facts.append(f"{len(holes.gaps)} data gap(s), total {format_duration(total)}")
    if holes.after:
        facts.append(
            f"no data after {format_time(holes.after.start)} ({format_duration(holes.after.duration)})"
        )
    return facts


def _format_gaps(gaps: Sequence[Window], format_time: TimeFormatter) -> str:
    longest = sorted(gaps, key=lambda gap: -gap.duration)[:_GAPS_LISTED]
    listed = [
        f"{format_time(gap.start)}-{format_time(gap.end)} ({format_duration(gap.duration)})"
        for gap in sorted(longest)
    ]
    qualifier = ", longest" if len(gaps) > _GAPS_LISTED else ""
    return f"{len(gaps)} data gap(s){qualifier}: {', '.join(listed)}"


def clock_resolution(signals: Iterable[Series]) -> int:
    """The coarsest clock unit that still shows every timestamp exactly."""
    signals = list(signals)
    for unit in (MINUTE, SECOND, MILLISECOND):
        if all((signal.times % unit == 0).all() for signal in signals):
            return unit
    return MICROSECOND


def format_clock(moment: datetime, resolution: int) -> str:
    """Clock time, with the UTC offset if this time happens twice that day."""
    if resolution % MINUTE == 0:
        timespec = "minutes"
    elif resolution % SECOND == 0:
        timespec = "seconds"
    else:
        timespec = "milliseconds" if resolution % MILLISECOND == 0 else "microseconds"
    happens_twice = moment.utcoffset() != moment.replace(fold=1 - moment.fold).utcoffset()
    if not happens_twice:
        moment = moment.replace(tzinfo=None)
    return moment.isoformat(timespec=timespec).partition("T")[2]


class RunningClock:
    """Formats consecutive times, writing the date only when it changes.

    A time that ``resolution`` cannot show is written more precisely, never rounded.
    """

    def __init__(self, tz: tzinfo, resolution: int):
        self._tz = tz
        self._resolution = resolution
        self._last_date: date | None = None

    def __call__(self, ns: int) -> str:
        moment = from_ns(ns, self._tz)
        text = format_clock(moment, math.gcd(self._resolution, int(ns)))
        if moment.date() == self._last_date:
            return text
        self._last_date = moment.date()
        return f"{moment:%Y-%m-%d} {text}"


def standalone_clock(signals: Sequence[Series], tz: tzinfo) -> TimeFormatter:
    """Formats isolated times, with the date only if the samples span several days."""
    resolution = clock_resolution(signals)
    filled = [signal for signal in signals if len(signal)]
    first_day = from_ns(min(signal.times[0] for signal in filled), tz).date()
    last_day = from_ns(max(signal.times[-1] for signal in filled), tz).date()

    def format_time(ns: int) -> str:
        moment = from_ns(ns, tz)
        text = format_clock(moment, resolution)
        return text if first_day == last_day else f"{moment:%Y-%m-%d} {text}"

    return format_time
