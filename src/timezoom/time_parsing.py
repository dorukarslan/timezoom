"""Parsing of the time expressions a model is likely to write."""

from __future__ import annotations

import math
import re
from datetime import datetime, time, timedelta, tzinfo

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

_UNITS = {"s": SECOND, "m": MINUTE, "h": HOUR, "d": DAY, "w": WEEK}
_RELATIVE = re.compile(
    r"^(?P<anchor>start|end)\s*(?:(?P<sign>[+-])\s*(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>[smhdw]))?$"
)
_CLOCK = re.compile(
    r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.(?P<fraction>\d{1,9}))?)?$"
)


def parse_time(value: str | datetime, data: Window, tz: tzinfo) -> int:
    """Resolve ISO-8601, ``start+30m``, ``end-2h`` or ``HH:MM`` against the data.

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
    try:
        moment = parse_iso(text)
    except ValueError:
        raise LensError(f"cannot parse time '{text}'. Use ISO-8601, 'start+30m' or 'end-2h'") from None
    return _to_instant(moment, tz)


def _to_instant(moment: datetime, tz: tzinfo) -> int:
    try:
        return to_ns(moment, tz)
    except (ValueError, OverflowError) as error:
        raise LensError(str(error)) from None


def _resolve_relative(match: re.Match[str], data: Window) -> int:
    anchor = data.start if match["anchor"] == "start" else data.end
    if match["sign"] is None:
        return anchor
    amount = float(match["amount"]) * _UNITS[match["unit"]]
    if math.isinf(amount):
        raise LensError(f"the time offset '{match[0][:20]}...' is too large")
    offset = round(amount)
    return anchor + offset if match["sign"] == "+" else anchor - offset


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
