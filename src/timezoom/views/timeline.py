"""A table whose rows are dense where signals change and sparse where they do not."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..axis import Axis
from ..formatting import decimals_for, format_number, join_row
from ..segmentation import Cut, Grid, Segments, build_grid, rank_cuts
from ..series import Series
from ..timestamps import Window

_NOTE = (
    "Timeline: each row lasts until the next one; rows are denser where signals change. "
    "Cells: mean[min..max], range shown only if it exceeds 5% of the signal's span; - = no data. "
    "A row's time is not the time of its extreme: see min and max above, or zoom in."
)
_VISIBLE_RANGE_SHARE = 0.05
_BRIEF_STATE_SHARE = 0.01


@dataclass(frozen=True)
class Timeline:
    """Signals together with the ranked cuts that describe them best."""

    signals: Sequence[Series]
    grid: Grid
    cuts: Sequence[Cut]

    @classmethod
    def plan(
        cls,
        signals: Sequence[Series],
        window: Window,
        max_rows: int,
        smallest_cell: int = 0,
        min_row_gain: float = 0,
    ) -> Timeline:
        grid = build_grid(signals, window, smallest_cell)
        return cls(signals, grid, rank_cuts(grid, max_rows, min_row_gain))

    @property
    def varying_signals(self) -> list[Series]:
        return [signal for signal, weight in zip(self.signals, self.grid.weights) if weight > 0]

    def render(self, cut_count: int, axis: Axis, hidden_signals: int = 0) -> str:
        """Apply the best ``cut_count`` cuts and write one row per segment."""
        boundaries = self.grid.boundaries(self.cuts[:cut_count])
        segments = self.grid.aggregate(boundaries)
        edges = self.grid.edges[boundaries]
        clock = axis.running_clock(self.grid.cell_size)
        columns = [
            _state_column(signal, segments.counts[i], edges)
            if signal.is_state
            else _number_column(signal, segments, i)
            for i, signal in enumerate(self.signals)
        ]
        rows = [join_row([clock(start), *cells]) for start, *cells in zip(edges[:-1], *columns)]
        note = _NOTE
        if hidden_signals:
            note += f" {hidden_signals} varying signal(s) not shown; name them to see them."
        header = join_row(["start", *(signal.name for signal in self.signals)])
        return "\n".join([note, header, *rows])


def _number_column(signal: Series, segments: Segments, index: int) -> list[str]:
    decimals = decimals_for(signal.spread)
    visible_range = _VISIBLE_RANGE_SHARE * signal.spread

    def cell(count: float, mean: float, low: float, high: float) -> str:
        if not count:
            return "-"
        text = format_number(mean, decimals)
        if high - low > visible_range:
            text += f"[{format_number(low, decimals)}..{format_number(high, decimals)}]"
        return text

    aggregates = (segments.counts, segments.means, segments.lows, segments.highs)
    return [cell(*values) for values in zip(*(aggregate[index] for aggregate in aggregates))]


def _state_column(signal: Series, counts: Sequence[float], edges: Sequence[int]) -> list[str]:
    return [
        _state_cell(signal.window(Window(start, end - 1))) if count else "-"
        for count, start, end in zip(counts, edges[:-1], edges[1:])
    ]


def _state_cell(segment: Series) -> str:
    (main, main_share), *others = segment.top_states(2)
    if not others:
        return main
    other, other_share = others[0]
    if other_share < _BRIEF_STATE_SHARE:
        return f"{main} (briefly {other})"
    return f"{main} {main_share:.0%}/{other} {other_share:.0%}"
