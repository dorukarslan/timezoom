"""Conversion between timestamps and the internal format: int64 nanoseconds, UTC."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, NamedTuple

import numpy as np

MICROSECOND = 1_000
MILLISECOND = 1_000 * MICROSECOND
SECOND = 1_000 * MILLISECOND
MINUTE = 60 * SECOND
HOUR = 60 * MINUTE
DAY = 24 * HOUR
WEEK = 7 * DAY

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_LATEST_PLAUSIBLE_EPOCH_SECONDS = 1e11


class Window(NamedTuple):
    """A time range in nanoseconds. Both ends are included."""

    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


def to_ns(moment: datetime, tz: tzinfo = timezone.utc) -> int:
    """Convert a datetime; one without a time zone is wall-clock time in ``tz``."""
    if moment.tzinfo is not None:
        return _aware_to_ns(moment)
    candidates = wall_clock_to_ns(moment, tz)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"{moment} does not exist in {tz}: the clocks skip it")
    options = " or ".join(from_ns(ns, tz).isoformat() for ns in candidates)
    raise ValueError(f"{moment} happens twice in {tz}: add the UTC offset ({options})")


def wall_clock_to_ns(moment: datetime, tz: tzinfo) -> list[int]:
    """Every instant at which clocks in ``tz`` show this time.

    Usually one. None or two when daylight saving time starts or ends.
    """
    earlier, later = (moment.replace(tzinfo=tz, fold=fold) for fold in (0, 1))
    if earlier.utcoffset() == later.utcoffset():
        return [_aware_to_ns(earlier)]
    candidates = [_aware_to_ns(earlier), _aware_to_ns(later)]
    shown = moment.replace(tzinfo=None, fold=0)
    return [ns for ns in candidates if from_ns(ns, tz).replace(tzinfo=None, fold=0) == shown]


def _aware_to_ns(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(microseconds=1) * MICROSECOND


def from_ns(ns: int, tz: tzinfo = timezone.utc) -> datetime:
    return (_EPOCH + timedelta(microseconds=int(ns) // MICROSECOND)).astimezone(tz)


def parse_iso(text: str) -> datetime:
    """``datetime.fromisoformat`` that also accepts a trailing Z on Python 3.10."""
    return datetime.fromisoformat(text.strip().replace("Z", "+00:00"))


def times_to_ns(times: Any, tz: tzinfo = timezone.utc) -> np.ndarray:
    """Convert datetime64, pandas times, datetimes, ISO strings or epoch *seconds*."""
    if getattr(getattr(times, "dtype", None), "tz", None) is not None:
        return _aware_pandas_to_ns(times)
    array = np.asarray(times)
    if array.dtype.kind == "M":
        return _datetime64_to_ns(array, tz)
    if array.dtype.kind in "iuf":
        return _epoch_seconds_to_ns(array)
    return _objects_to_ns(array.tolist(), tz)


def _aware_pandas_to_ns(times: Any) -> np.ndarray:
    accessor = getattr(times, "dt", times)  # a Series needs .dt, an Index does not
    return accessor.tz_convert("UTC").to_numpy(dtype="datetime64[ns]").astype("int64")


def _datetime64_to_ns(array: np.ndarray, tz: tzinfo) -> np.ndarray:
    if np.isnat(array).any():
        raise ValueError("timestamps contain missing values (NaT)")
    ns = array.astype("datetime64[ns]").astype("int64")
    if tz is timezone.utc:
        return ns
    wall_clock = (from_ns(n).replace(tzinfo=None) for n in ns)
    return np.array([to_ns(moment, tz) for moment in wall_clock], dtype="int64")


def _epoch_seconds_to_ns(array: np.ndarray) -> np.ndarray:
    if not np.isfinite(array).all():
        raise ValueError("timestamps contain missing values")
    if (np.abs(array) > _LATEST_PLAUSIBLE_EPOCH_SECONDS).any():
        raise ValueError("numeric timestamps must be epoch seconds; these look like milliseconds or finer")
    if array.dtype.kind in "iu":
        return array.astype("int64") * SECOND
    return np.round(array * 1e6).astype("int64") * MICROSECOND


def _objects_to_ns(items: Iterable[Any], tz: tzinfo) -> np.ndarray:
    converted = []
    for item in items:
        moment = parse_iso(item) if isinstance(item, str) else item
        if not isinstance(moment, datetime):
            raise TypeError(f"unsupported timestamp: {moment!r}")
        converted.append(to_ns(moment, tz))
    return np.array(converted, dtype="int64")
