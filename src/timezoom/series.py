"""The core data type: one signal over time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from .timestamps import Window

SWITCH_LABELS = ("off", "on")  # how booleans are shown

_GAP_FACTOR = 10  # a silence this many times the usual spacing is a gap


class Holes(NamedTuple):
    """Where a signal has no data although the window covers that time."""

    before: Window | None  # from the start of the window to the first sample
    gaps: list[Window]  # from the last sample before to the first sample after
    after: Window | None  # from the last sample to the end of the window

    @property
    def duration(self) -> int:
        periods = [self.before, *self.gaps, self.after]
        return sum(period.duration for period in periods if period)


@dataclass(frozen=True)
class Series:
    """Sorted samples of one signal.

    A *state* signal such as a gear or a switch has ``labels``; its ``values``
    are indices into them.

    A *held* signal is recorded only when it changes. Each value then lasts until
    the next sample, until a missing value, or until ``held_until``.
    """

    name: str
    times: np.ndarray  # int64 nanoseconds, ascending
    values: np.ndarray  # float64, always finite
    unit: str = ""
    labels: tuple[str, ...] = ()
    missing_times: np.ndarray = field(default_factory=lambda: np.zeros(0, "int64"))  # no usable value
    gap_threshold: int = 0  # nanoseconds; 0 when the spacing is unknown
    held_until: int | None = None  # None for a signal that is sampled regularly
    is_carried: bool = False  # whether the first sample repeats a value from before the window

    @classmethod
    def from_samples(
        cls, name: str, times: np.ndarray, values: np.ndarray, unit: str = "", labels: tuple[str, ...] = ()
    ) -> Series:
        """Build a series from samples in any order, dropping those that are not finite."""
        usable = np.isfinite(values)
        missing_times = np.sort(times[~usable])
        times, values = times[usable], values[usable]
        order = np.argsort(times, kind="stable")
        times, values = times[order], values[order]
        steps = np.diff(times)
        steps = steps[steps > 0]
        gap_threshold = int(np.median(steps) * _GAP_FACTOR) if len(steps) else 0
        return cls(name, times, values, unit, labels, missing_times, gap_threshold)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def recorded(self) -> int:
        """How many samples were really recorded in this window."""
        return len(self) - self.is_carried

    @property
    def missing(self) -> int:
        """How many samples had no usable value. They are not in ``times``."""
        return len(self.missing_times)

    @property
    def is_state(self) -> bool:
        return bool(self.labels)

    @property
    def title(self) -> str:
        return f"{self.name} [{self.unit}]" if self.unit else self.name

    @property
    def spread(self) -> float:
        """Distance between the smallest and the largest value."""
        return float(np.ptp(self.values)) if len(self) else 0.0

    # ------------------------------------------------------------ silence

    @property
    def usual_spacing(self) -> float:
        """Between two samples; 0 if unknown, or if the signal is held."""
        return self.gap_threshold / _GAP_FACTOR if self.held_until is None else 0

    @property
    def ends(self) -> np.ndarray:
        """When each value stops being known. For a regular signal, that is its own timestamp."""
        if self.held_until is None:
            return self.times
        limits = np.append(self.missing_times, self.held_until)
        next_missing = limits[np.searchsorted(self.missing_times, self.times, "right")]
        return np.minimum(np.append(self.times[1:], self.held_until), next_missing)

    @property
    def silences(self) -> np.ndarray:
        """For each pair of neighbouring samples, whether a gap separates them."""
        if self.held_until is not None:
            return self.ends[:-1] < self.times[1:]
        if not self.gap_threshold:
            return np.zeros(max(len(self) - 1, 0), dtype=bool)
        return np.diff(self.times) > self.gap_threshold

    def holes(self, window: Window) -> Holes:
        """The periods without data, including a late start and an early end. Needs a sample."""
        ends = self.ends
        gaps = [Window(int(ends[i]), int(self.times[i + 1])) for i in np.flatnonzero(self.silences)]
        before = Window(window.start, int(self.times[0]))
        after = Window(int(ends[-1]), window.end)
        return Holes(self._if_gap(before), gaps, self._if_gap(after))

    def _if_gap(self, period: Window) -> Window | None:
        tolerance = self.gap_threshold if self.held_until is None else 0
        return period if period.duration > tolerance else None

    def is_silent_at(self, moment: int, latest: int) -> bool:
        """Whether nothing is known at ``moment``, which follows the sample ``latest``."""
        if self.held_until is not None:
            end = int(self.ends[latest])
            return moment > end or (moment == end and bool(np.isin(end, self.missing_times)))
        if latest + 1 < len(self):
            return bool(self.silences[latest])
        return moment - int(self.times[latest]) > self.gap_threshold

    # ------------------------------------------------------------ windows

    def hold(self, until: int) -> Series:
        """The same samples, read as changes of a value that lasts."""
        return replace(self, held_until=until)

    def window(self, window: Window) -> Series:
        samples = _slice_within(self.times, window)
        part = replace(
            self,
            times=self.times[samples],
            values=self.values[samples],
            missing_times=self.missing_times[_slice_within(self.missing_times, window)],
        )
        return part if self.held_until is None else self._carry_into(part, samples.start, window)

    def _carry_into(self, part: Series, first: int, window: Window) -> Series:
        """Begin the window with the value that was already in effect, if it is known."""
        assert self.held_until is not None
        part = replace(part, held_until=min(window.end, self.held_until), is_carried=False)
        starts_with_sample = len(part) > 0 and part.times[0] == window.start
        if starts_with_sample or first == 0 or self.is_silent_at(window.start, first - 1):
            return part
        return replace(
            part,
            times=np.insert(part.times, 0, window.start),
            values=np.insert(part.values, 0, self.values[first - 1]),
            is_carried=True,
        )

    # --------------------------------------------------------- statistics

    @property
    def weights(self) -> np.ndarray | None:
        """How long each value of a held signal lasted. None if all samples count the same."""
        if self.held_until is None:
            return None
        durations = self.ends - self.times
        return durations if durations.any() else np.ones(len(self))

    def mean(self) -> float:
        return float(np.average(self.values, weights=self.weights))

    def deviation(self) -> float:
        """Standard deviation."""
        if self.weights is None:
            return float(self.values.std())
        return float(np.sqrt(np.average((self.values - self.mean()) ** 2, weights=self.weights)))

    def percentiles(self, *ranks: float) -> list[float]:
        weights = self.weights
        if weights is None:
            return [float(value) for value in np.percentile(self.values, ranks)]
        order = np.argsort(self.values)
        reached = np.cumsum(weights[order]) / weights.sum() * 100
        positions = np.minimum(np.searchsorted(reached, ranks), len(self) - 1)
        return [float(value) for value in self.values[order][positions]]

    def state_shares(self) -> np.ndarray:
        """The fraction of samples, or of time if held, in each state, in the order of ``labels``."""
        shares = np.bincount(self.values.astype(int), weights=self.weights, minlength=len(self.labels))
        return shares / shares.sum()

    def top_states(self, count: int) -> list[tuple[str, float]]:
        """The most frequent states that occur, as (label, share)."""
        shares = self.state_shares()
        ranked = np.argsort(-shares, kind="stable")[:count]
        return [(self.labels[i], float(shares[i])) for i in ranked if shares[i] > 0]


def shared_holes(signals: Sequence[Series], window: Window) -> Holes | None:
    """The holes of several signals if they all have the same ones."""
    holes = [signal.holes(window) for signal in signals if len(signal)]
    are_shared = len(holes) > 1 and any(holes[0]) and all(other == holes[0] for other in holes)
    return holes[0] if are_shared else None


def align_states(first: Series, second: Series) -> tuple[Series, Series]:
    """Give two recordings of one state signal the same labels, so that their states compare."""
    if not first.is_state or not second.is_state or first.labels == second.labels:
        return first, second
    labels = tuple(sorted({*first.labels, *second.labels}))
    codes = {label: code for code, label in enumerate(labels)}

    def recode(signal: Series) -> Series:
        mapping = np.array([codes[label] for label in signal.labels], dtype=float)
        return replace(signal, values=mapping[signal.values.astype(int)], labels=labels)

    return recode(first), recode(second)


def _slice_within(times: np.ndarray, window: Window) -> slice:
    first = np.searchsorted(times, window.start, "left")
    last = np.searchsorted(times, window.end, "right")
    return slice(int(first), int(last))
