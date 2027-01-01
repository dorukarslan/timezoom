"""Budget-aware segmentation shared by all signals in a view.

Fixed buckets spend as many tokens on a flat hour as on an eventful one. Here a
window is split greedily: every step cuts the segment whose split explains the
most remaining variance. Cuts are shared between signals, so each segment is
aligned in time across all of them.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from .formatting import clock_resolution
from .series import Series
from .timestamps import DAY, HOUR, MICROSECOND, MILLISECOND, MINUTE, SECOND, Window

# Cell positions cut together: one for a level shift, two to isolate a burst.
Cut = tuple[int, ...]

_MAX_CELLS = 2048
_MIN_GAIN = 1e-9
_CONSTANT_TOLERANCE = 1e-12
_CELL_SIZES = (
    *(n * MICROSECOND for n in (1, 10, 100)),
    *(n * MILLISECOND for n in (1, 2, 5, 10, 20, 50, 100, 200, 500)),
    *(n * SECOND for n in (1, 2, 5, 10, 15, 30)),
    *(n * MINUTE for n in (1, 2, 5, 10, 15, 30)),
    *(n * HOUR for n in (1, 2, 4, 6, 12)),
    *(n * DAY for n in (1, 2, 7, 14, 28, 56, 112)),
)


@dataclass(frozen=True)
class Segments:
    """Aggregates per signal (row) and segment (column)."""

    counts: np.ndarray
    means: np.ndarray
    lows: np.ndarray
    highs: np.ndarray


@dataclass(frozen=True)
class Grid:
    """Aggregates of several signals on one regular time grid, [signal, cell]."""

    cell_size: int
    edges: np.ndarray  # int64 nanoseconds, one more than there are cells
    counts: np.ndarray
    sums: np.ndarray  # of the values minus the signal's center
    lows: np.ndarray
    highs: np.ndarray
    centers: np.ndarray  # mean per signal
    weights: np.ndarray  # 1 / total variance per signal, 0 when it is constant

    @property
    def cells(self) -> int:
        return self.counts.shape[1]

    def boundaries(self, cuts: Sequence[Cut]) -> np.ndarray:
        """Cell positions that delimit the segments, including both ends."""
        return np.array(sorted({0, self.cells, *(position for cut in cuts for position in cut)}))

    def aggregate(self, boundaries: np.ndarray) -> Segments:
        starts = boundaries[:-1]
        counts = np.add.reduceat(self.counts, starts, axis=1)
        sums = np.add.reduceat(self.sums, starts, axis=1)
        return Segments(
            counts=counts,
            means=_divide(sums, counts) + self.centers[:, None],
            lows=np.minimum.reduceat(self.lows, starts, axis=1),
            highs=np.maximum.reduceat(self.highs, starts, axis=1),
        )


def build_grid(signals: Sequence[Series], window: Window, smallest_cell: int = 0) -> Grid:
    cell_size = _choose_cell_size(signals, window, smallest_cell)
    first_cell = window.start // cell_size
    cells = window.end // cell_size - first_cell + 1
    shape = (len(signals), cells)
    grid = Grid(
        cell_size=cell_size,
        edges=np.maximum((first_cell + np.arange(cells + 1)) * cell_size, window.start),
        counts=np.zeros(shape),
        sums=np.zeros(shape),
        lows=np.full(shape, np.inf),
        highs=np.full(shape, -np.inf),
        centers=np.zeros(len(signals)),
        weights=np.zeros(len(signals)),
    )
    for row, signal in enumerate(signals):
        if len(signal):
            _fill_row(grid, row, *_samples_per_cell(signal, grid.edges[:-1], cell_size), first_cell)
    return grid


def _samples_per_cell(
    signal: Series, cell_starts: np.ndarray, cell_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times, values and weights. The value of a held signal counts in every cell that it lasts through."""
    if signal.held_until is None:
        return signal.times, signal.values, np.ones(len(signal))
    ends = signal.ends
    source = np.searchsorted(signal.times, cell_starts, "right") - 1
    lasting = (source >= 0) & (signal.times[source] < cell_starts) & (cell_starts < ends[source])
    times = np.concatenate([signal.times, cell_starts[lasting]])
    sources = np.concatenate([np.arange(len(signal)), source[lasting]])
    order = np.argsort(times, kind="stable")
    times, sources = times[order], sources[order]
    until = np.minimum(np.append(times[1:], signal.held_until), ends[sources])
    durations = until - times + (times == signal.held_until)
    return times, signal.values[sources], durations / cell_size


def _choose_cell_size(signals: Sequence[Series], window: Window, smallest: int) -> int:
    """The finest round cell size that keeps the grid small.

    Cells finer than the fastest signal would place cuts between samples.
    """
    spacings = [_usual_spacing(signal) for signal in signals if len(signal) > 1]
    fastest = min((spacing for spacing in spacings if spacing > 0), default=0)
    largest = _CELL_SIZES[-1]
    max_inner_cells = _MAX_CELLS - 2  # both ends of the window may start a partial cell
    needed = max(window.duration, 1) / max_inner_cells
    for size in _CELL_SIZES:
        if size >= max(needed, smallest, min(fastest, largest)):
            return size
    return int(np.ceil(needed / largest)) * largest


def _usual_spacing(signal: Series) -> float:
    if signal.held_until is not None:  # changes are irregular, but happen at whole seconds or minutes
        return clock_resolution([signal])
    return float(np.median(np.diff(signal.times)))


def _fill_row(
    grid: Grid, row: int, times: np.ndarray, values: np.ndarray, weights: np.ndarray, first_cell: int
) -> None:
    cell_of_sample = times // grid.cell_size - first_cell
    total = weights.sum()
    center = (values * weights).sum() / total
    centered = values - center
    grid.centers[row] = center
    grid.counts[row] = np.bincount(cell_of_sample, weights=weights, minlength=grid.cells)
    grid.sums[row] = np.bincount(cell_of_sample, weights=centered * weights, minlength=grid.cells)

    first_samples = np.flatnonzero(np.diff(cell_of_sample, prepend=-1))
    filled_cells = cell_of_sample[first_samples]
    grid.lows[row, filled_cells] = np.minimum.reduceat(values, first_samples)
    grid.highs[row, filled_cells] = np.maximum.reduceat(values, first_samples)

    variance = float((centered * centered * weights).sum())
    if variance > _CONSTANT_TOLERANCE * max(1.0, center**2) * total:
        grid.weights[row] = 1 / variance


def rank_cuts(grid: Grid, max_segments: int, min_row_gain: float = 0) -> list[Cut]:
    """Greedy cuts, most valuable first. Any prefix is a valid, coarser segmentation.

    Cuts end when a row would explain less than ``min_row_gain`` of the variation per signal.
    """
    min_gain = max(_MIN_GAIN, min_row_gain * np.count_nonzero(grid.weights))
    finder = _CutFinder(grid)
    candidates = [finder.best_cut(0, grid.cells)]
    cuts: list[Cut] = []
    segments = 1
    while candidates and segments < max_segments and candidates[0].gain > min_gain:
        chosen = heapq.heappop(candidates)
        cuts.append(chosen.cut)
        segments += len(chosen.cut)
        for start, end in pairwise((chosen.start, *chosen.cut, chosen.end)):
            heapq.heappush(candidates, finder.best_cut(start, end))
    return cuts


class _Candidate(NamedTuple):
    """The best cut inside one segment. Sorts by gain, largest first."""

    negative_gain: float
    start: int
    end: int
    cut: Cut

    @property
    def gain(self) -> float:
        return -self.negative_gain


class _CutFinder:
    """Finds the most valuable cut inside a segment, in time linear in its length."""

    def __init__(self, grid: Grid):
        self._counts = _cumulative(grid.counts)
        self._sums = _cumulative(grid.sums)
        self._weights = grid.weights[:, None]

    def best_cut(self, start: int, end: int) -> _Candidate:
        if end - start < 2:
            return _Candidate(0.0, start, end, ())
        best_gain, best = self._best_level_shift(start, end)
        width = 1
        while width < end - start - 1:
            gain, cut = self._best_burst(start, end, width)
            if gain > best_gain:
                best_gain, best = gain, cut
            width *= 2
        return _Candidate(-best_gain, start, end, best)

    def _best_level_shift(self, start: int, end: int) -> tuple[float, Cut]:
        positions = np.arange(start + 1, end)
        gains = self._gains(start, end, np.full_like(positions, start), positions)
        best = int(gains.argmax())
        return float(gains[best]), (int(positions[best]),)

    def _best_burst(self, start: int, end: int, width: int) -> tuple[float, Cut]:
        positions = np.arange(start + 1, end - width)
        gains = self._gains(start, end, positions, positions + width) / 2  # it costs two rows, not one
        best = int(gains.argmax())
        position = int(positions[best])
        return float(gains[best]), (position, position + width)

    def _gains(self, start: int, end: int, inner_start: np.ndarray, inner_end: np.ndarray) -> np.ndarray:
        """Variance explained by separating [inner_start, inner_end) from the rest of [start, end)."""
        count = (self._counts[:, end] - self._counts[:, start])[:, None]
        total = (self._sums[:, end] - self._sums[:, start])[:, None]
        inner_count = self._counts[:, inner_end] - self._counts[:, inner_start]
        inner_sum = self._sums[:, inner_end] - self._sums[:, inner_start]
        deviation = inner_sum - inner_count * _divide(total, count)
        explained = _divide(deviation * deviation * count, inner_count * (count - inner_count))
        return (explained * self._weights).sum(axis=0)


def _cumulative(values: np.ndarray) -> np.ndarray:
    """Running totals per row with a leading zero, so a range sum is one subtraction."""
    return np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division that yields 0 where the denominator is 0."""
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
