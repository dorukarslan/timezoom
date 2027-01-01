"""Finding the odd one out among many similar signals, such as one host of 200."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from .formatting import decimals_for, format_number
from .series import Series

_MIN_PEERS = 8
_MIN_SCORE = 6  # robust standard deviations from the median of the peers
_LISTED = 3
_MAD_TO_DEVIATION = 1.4826  # for normally distributed values


class Outlier(NamedTuple):
    signal: Series
    score: float
    text: str


def find_outliers(signals: Sequence[Series]) -> list[Outlier]:
    """Signals whose level or fluctuation is far from that of their peers, most unusual first.

    Peers have the same unit and the same name apart from its numbers.
    """
    groups: dict[tuple[str, str], list[Series]] = {}
    for signal in signals:
        pattern = re.sub(r"\d+", "#", signal.name)
        if len(signal) and not signal.is_state and pattern != signal.name:
            groups.setdefault((pattern, signal.unit), []).append(signal)
    found = [outlier for peers in groups.values() if len(peers) >= _MIN_PEERS for outlier in _compare(peers)]
    return sorted(found, key=lambda outlier: -outlier.score)


def describe_outliers(outliers: Sequence[Outlier]) -> str:
    listed = "; ".join(outlier.text for outlier in outliers[:_LISTED])
    more = f"; and {len(outliers) - _LISTED} more" if len(outliers) > _LISTED else ""
    return f"Unlike similar signals: {listed}{more}"


def _compare(peers: Sequence[Series]) -> list[Outlier]:
    fluctuation = float(np.median([signal.deviation() for signal in peers]))
    found: dict[str, Outlier] = {}
    # A shift must also exceed the usual fluctuation, or tiny differences between steady signals would count.
    measures: tuple[tuple[str, Callable[[Series], float]], ...] = (
        ("mean", Series.mean),
        ("standard deviation", Series.deviation),
    )
    for label, measure in measures:
        values = np.array([measure(signal) for signal in peers])
        typical = float(np.median(values))
        distances = np.abs(values - typical)
        scale = float(np.median(distances)) * _MAD_TO_DEVIATION
        for i in np.flatnonzero((distances > _MIN_SCORE * scale) & (distances > fluctuation)):
            signal, score = peers[int(i)], float(distances[i] / scale) if scale else np.inf
            if signal.name in found and found[signal.name].score >= score:
                continue
            decimals = decimals_for(float(distances[i]))
            value, usual = (format_number(number, decimals) for number in (values[i], typical))
            found[signal.name] = Outlier(signal, score, f"{signal.name} {label} {value} (typical {usual})")
    return list(found.values())
