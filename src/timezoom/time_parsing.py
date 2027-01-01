"""Parsing of the time expressions a model is likely to write."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Literal

from .errors import LensError
from .timestamps import (
    DAY,
    HOUR,
    MINUTE,
    SECOND,
    WEEK,
    Window,
    from_ns,
    parse_iso,
    to_ns,
    wall_clock_to_ns,
)

_UNITS = {
    spelling: size
    for size, spellings in {
        SECOND: "s sec secs second seconds",
        MINUTE: "m min mins minute minutes",
        HOUR: "h hr hrs hour hours",
        DAY: "d day days",
        WEEK: "w week weeks",
    }.items()
    for spelling in spellings.split()
}
_AMOUNT = r"(\d+(?:\.\d+)?)\s*([a-z]+)"
_RELATIVE = re.compile(
    rf"^(?P<anchor>start|end|now)\s*(?:(?P<sign>[+-])\s*(?P<offset>{_AMOUNT}(?:\s*{_AMOUNT})*))?$"
)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLOCK = re.compile(
    r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.(?P<fraction>\d{1,9}))?)?$"
)


Edge = Literal["start", "end"]


def parse_time(value: str | datetime | int, data: Window, tz: tzinfo, edge: Edge | None = None) -> int:
    """Resolve ISO-8601, ``start+30m``, ``end-1h30m`` or ``HH:MM`` against the data.

    ``now`` is the end of the data. A date alone means the start or the end of that
    day, depending on which ``edge`` of a window it is for.

    Anything ambiguous raises: silently guessing a window would make the model
    reason about the wrong data.
    """
    if isinstance(value, datetime):
        return _to_instant(value, tz)
    text = str(value).strip()
    if match := _RELATIVE.match(text.lower()):
        return _resolve_relative(match, data)
    if match := _CLOCK.match(text):
        return _resolve_clock(match, data, tz)
    if _DATE.match(text):
        return _resolve_date(text, edge, tz)
    try:
        moment = parse_iso(text)
    except ValueError:
        raise LensError(f"cannot parse time '{text}'. Use ISO-8601, 'start+30m' or 'end-2h'") from None
    return _to_instant(moment, tz)


def parse_calendar_time(value: str | datetime | int, now: int, tz: tzinfo, edge: Edge | None = None) -> int:
    """Like ``parse_time`` when no data is known yet, so only ``now`` can be an anchor."""
    text = str(value).strip().lower()
    if _CLOCK.match(text):
        raise LensError(f"'{text}' needs a date")
    if text.startswith(("start", "end")):
        raise LensError(f"cannot use '{text}' here. Use ISO-8601, a date, 'now' or 'now-6h'")
    return parse_time(value, Window(now, now), tz, edge)


def _to_instant(moment: datetime, tz: tzinfo) -> int:
    try:
        return to_ns(moment, tz)
    except (ValueError, OverflowError) as error:
        raise LensError(str(error)) from None


def _resolve_relative(match: re.Match[str], data: Window) -> int:
    anchor = data.start if match["anchor"] == "start" else data.end
    if match["sign"] is None:
        return anchor
    amount = 0.0
    for number, unit in re.findall(_AMOUNT, match["offset"]):
        if unit not in _UNITS:
            raise LensError(f"unknown time unit '{unit}'. Use s, m, h, d or w")
        amount += float(number) * _UNITS[unit]
    if math.isinf(amount):
        raise LensError(f"the time offset '{match[0][:20]}...' is too large")
    offset = round(amount)
    return anchor + offset if match["sign"] == "+" else anchor - offset


def _resolve_date(text: str, edge: Edge | None, tz: tzinfo) -> int:
    if edge is None:
        raise LensError(f"'{text}' is a whole day; add a time")
    try:
        day = date.fromisoformat(text)
        # Where clocks change at midnight, fold selects the earliest start and the latest end.
        if edge == "start":
            return to_ns(datetime.combine(day, time.min, tz))
        return to_ns(datetime.combine(day, time.max, tz).replace(fold=1))
    except (ValueError, OverflowError) as error:
        raise LensError(f"cannot use the date '{text}': {error}") from None


def _resolve_clock(match: re.Match[str], data: Window, tz: tzinfo) -> int:
    """Find the one moment in the data that shows this clock time."""
    text = match[0]
    first_day, last_day = (from_ns(ns, tz).date() for ns in data)
    if last_day - first_day > timedelta(days=1):
        raise LensError(f"'{text}' needs a date: the data spans several days")

    clock = _clock_time(match)
    days = sorted({first_day, last_day})
    candidates = [ns for day in days for ns in wall_clock_to_ns(datetime.combine(day, clock), tz)]
    inside = [ns for ns in candidates if data.start <= ns <= data.end]
    if len(inside) > 1:
        options = " or ".join(from_ns(ns, tz).isoformat() for ns in inside)
        raise LensError(f"'{text}' is ambiguous. Use {options}")
    if inside:
        return inside[0]
    if len(candidates) == 1:  # slightly before or after single-day data is still clear
        return candidates[0]
    raise LensError(f"'{text}' is outside the data; include the date")


def _clock_time(match: re.Match[str]) -> time:
    microsecond = int((match["fraction"] or "0").ljust(6, "0")[:6])
    try:
        return time(int(match["hour"]), int(match["minute"]), int(match["second"] or 0), microsecond)
    except ValueError as error:
        raise LensError(str(error)) from None
