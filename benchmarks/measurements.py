"""What the benchmarks measure. No model or API key needed.

Information loss is NRMSE: how far the timeline's step function is from the raw
samples, relative to each signal's standard deviation, averaged over signals. The
fixed baseline uses the same renderer and budget, but equally sized buckets.
"""

import json
import sys
from collections.abc import Iterable, Iterator
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken

from timezoom import Lens
from timezoom.axis import TimeAxis
from timezoom.loading import load_signals
from timezoom.segmentation import build_grid, rank_cuts
from timezoom.timestamps import Window
from timezoom.views.timeline import Timeline

sys.path.append(str(Path(__file__).parents[1] / "examples"))
import vehicle_day  # noqa: E402

_ENCODING = tiktoken.get_encoding("o200k_base")
_MAX_ROWS = 300
_CHUNK = 200_000  # characters; the tokenizer is slow on very long texts


def count_tokens(text: str) -> int:
    return sum(len(_ENCODING.encode(text[i : i + _CHUNK])) for i in range(0, len(text), _CHUNK))


def scenarios(seed: int) -> Iterator[tuple[str, pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=20_000, freq="s")
    size = len(index)
    load = np.full(size, 20.0) + rng.normal(0, 1, size)
    for start in rng.integers(0, 19_000, 5):
        load[start : start + rng.integers(20, 600)] += rng.uniform(30, 70)
    walk = rng.normal(size=size).cumsum()
    sine = np.sin(np.arange(size) / 600) + rng.normal(0, 0.05, size)
    yield "vehicle day, 6 signals", vehicle_day.make(seed)
    yield "server load with bursts", pd.DataFrame({"load": load}, index=index)
    yield "random walk", pd.DataFrame({"x": walk}, index=index)
    yield "steady sine", pd.DataFrame({"x": sine}, index=index)


def render(timeline: Timeline) -> str:
    return timeline.render(len(timeline.cuts), TimeAxis(timezone.utc))


def timeline_tokens(timeline: Timeline) -> int:
    """The cost inside an answer, where a line break separates it from the statistics."""
    return count_tokens("\n" + render(timeline))


def compare_timelines(data: pd.DataFrame, budget: int) -> tuple[Timeline, Timeline]:
    """The most detailed (fixed, adaptive) timelines that fit the same budget."""
    signals = list(load_signals(data, {}, TimeAxis(timezone.utc)).values())
    first = min(int(signal.times[0]) for signal in signals)
    last = max(int(signal.times[-1]) for signal in signals)
    grid = build_grid(signals, Window(first, last))
    ranked = rank_cuts(grid, _MAX_ROWS)

    def equal_buckets(count: int) -> list[tuple[int]]:
        return [(int(position),) for position in np.linspace(0, grid.cells, count + 1)[1:-1]]

    fixed = (Timeline(signals, grid, equal_buckets(count)) for count in range(1, _MAX_ROWS + 1))
    adaptive = (Timeline(signals, grid, ranked[:count]) for count in range(len(ranked) + 1))
    return _last_that_fits(fixed, budget), _last_that_fits(adaptive, budget)


def _last_that_fits(timelines: Iterable[Timeline], budget: int) -> Timeline:
    timelines = iter(timelines)
    best = next(timelines)
    for timeline in timelines:
        if timeline_tokens(timeline) > budget:
            break
        best = timeline
    return best


def loss(timeline: Timeline) -> float:
    grid = timeline.grid
    boundaries = grid.boundaries(timeline.cuts)
    means = grid.aggregate(boundaries).means
    errors = []
    for signal, segment_means, weight in zip(timeline.signals, means, grid.weights):
        if weight:  # a constant signal cannot lose information
            segment = np.searchsorted(grid.edges[boundaries], signal.times, "right") - 1
            residuals = signal.values - segment_means[segment]
            errors.append(np.sqrt(np.mean(residuals**2)) / signal.values.std())
    return float(np.mean(errors))


def information_loss(budget: int = 1000, seeds: int = 5) -> dict[str, tuple[float, float]]:
    """{scenario: (fixed buckets, timezoom)}, averaged over seeds."""
    losses: dict[str, list[tuple[float, float]]] = {}
    for seed in range(seeds):
        for name, data in scenarios(seed):
            fixed, adaptive = compare_timelines(data, budget)
            losses.setdefault(name, []).append((loss(fixed), loss(adaptive)))
    return {name: tuple(np.mean(pairs, axis=0)) for name, pairs in losses.items()}


def whole_day_tokens() -> dict[str, int]:
    data = vehicle_day.make()
    return {
        "JSON records": count_tokens(data.reset_index().to_json(orient="records", date_format="iso")),
        "CSV": count_tokens(data.to_csv()),
        "timezoom overview": count_tokens(Lens(data, units=vehicle_day.UNITS).overview()),
    }


def raw_sample_tokens(columns: list[str]) -> dict[str, int]:
    """The same 300 exact samples per signal, written in different ways."""
    data = vehicle_day.make().loc["2026-03-02 10:30:00":"2026-03-02 10:34:59", columns]
    rows = [[_cell(value) for value in row] for row in data.itertuples(index=False)]
    records = [
        {"time": str(time), **{name: _json_value(value) for name, value in zip(columns, row)}}
        for time, row in zip(data.index, data.itertuples(index=False))
    ]
    toon = [f"rows[{len(rows)}]{{time,{','.join(columns)}}}:"]
    toon += ["  " + ",".join([str(time), *row]) for time, row in zip(data.index, rows)]
    clock = ["|".join(["time", *columns])]
    clock += ["|".join([f"{time:%H:%M:%S}", *row]) for time, row in zip(data.index, rows)]
    return {
        "JSON records": count_tokens(json.dumps(records)),
        "TOON-style table": count_tokens("\n".join(toon)),
        "Clock on every row": count_tokens("\n".join(clock)),
        "timezoom raw view": count_tokens(Lens(data, budget=100_000).zoom("start", "end")),
    }


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _cell(value: float | bool) -> str:
    return ("on" if value else "off") if _is_bool(value) else f"{value:g}"


def _json_value(value: float | bool) -> float | bool:
    return bool(value) if _is_bool(value) else float(value)
