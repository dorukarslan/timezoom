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
    """

    name: str
    times: np.ndarray  # int64 nanoseconds, ascending
    values: np.ndarray  # float64, always finite
    unit: str = ""
    labels: tuple[str, ...] = ()
    missing_times: np.ndarray = field(default_factory=lambda: np.zeros(0, "int64"))  # no usable value
    gap_threshold: int = 0  # nanoseconds; 0 when the spacing is unknown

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

    @property
    def silences(self) -> np.ndarray:
        """For each pair of neighbouring samples, whether a gap separates them."""
        if not self.gap_threshold:
            return np.zeros(max(len(self) - 1, 0), dtype=bool)
        return np.diff(self.times) > self.gap_threshold

    def holes(self, window: Window) -> Holes:
        """The periods without data, including a late start and an early end. Needs a sample."""
        gaps = [Window(int(self.times[i]), int(self.times[i + 1])) for i in np.flatnonzero(self.silences)]
        before = Window(window.start, int(self.times[0]))
        after = Window(int(self.times[-1]), window.end)
        return Holes(self._if_gap(before), gaps, self._if_gap(after))

    def _if_gap(self, period: Window) -> Window | None:
        return period if period.duration > self.gap_threshold else None

    def window(self, window: Window) -> Series:
        samples = _slice_within(self.times, window)
        return replace(
            self,
            times=self.times[samples],
            values=self.values[samples],
            missing_times=self.missing_times[_slice_within(self.missing_times, window)],
        )

    def state_shares(self) -> np.ndarray:
        """The fraction of samples in each state, in the order of ``labels``."""
        return np.bincount(self.values.astype(int), minlength=len(self.labels)) / len(self)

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


def _slice_within(times: np.ndarray, window: Window) -> slice:
    first = np.searchsorted(times, window.start, "left")
    last = np.searchsorted(times, window.end, "right")
    return slice(int(first), int(last))
