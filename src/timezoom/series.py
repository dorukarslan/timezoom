"""The core data type: one signal over time."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .timestamps import Window

SWITCH_LABELS = ("off", "on")  # how booleans are shown

_GAP_FACTOR = 10  # a silence this many times the usual spacing is a gap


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
    missing: int = 0  # samples without a usable value, removed on load
    gap_threshold: int = 0  # nanoseconds; 0 when the spacing is unknown

    @classmethod
    def from_samples(
        cls, name: str, times: np.ndarray, values: np.ndarray, unit: str = "", labels: tuple[str, ...] = ()
    ) -> Series:
        """Build a series from samples in any order, dropping those that are not finite."""
        usable = np.isfinite(values)
        times, values = times[usable], values[usable]
        order = np.argsort(times, kind="stable")
        times, values = times[order], values[order]
        steps = np.diff(times)
        steps = steps[steps > 0]
        gap_threshold = int(np.median(steps) * _GAP_FACTOR) if len(steps) else 0
        return cls(name, times, values, unit, labels, int((~usable).sum()), gap_threshold)

    def __len__(self) -> int:
        return len(self.times)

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

    def gaps(self) -> list[Window]:
        """The periods without data, as (last sample before, first sample after)."""
        return [Window(int(self.times[i]), int(self.times[i + 1])) for i in np.flatnonzero(self.silences)]

    def window(self, window: Window) -> Series:
        first = np.searchsorted(self.times, window.start, "left")
        last = np.searchsorted(self.times, window.end, "right")
        is_complete = first == 0 and last == len(self)
        return replace(
            self,
            times=self.times[first:last],
            values=self.values[first:last],
            missing=self.missing if is_complete else 0,
        )

    def state_shares(self) -> np.ndarray:
        """The fraction of samples in each state, in the order of ``labels``."""
        return np.bincount(self.values.astype(int), minlength=len(self.labels)) / len(self)

    def top_states(self, count: int) -> list[tuple[str, float]]:
        """The most frequent states that occur, as (label, share)."""
        shares = self.state_shares()
        ranked = np.argsort(-shares, kind="stable")[:count]
        return [(self.labels[i], float(shares[i])) for i in ranked if shares[i] > 0]
