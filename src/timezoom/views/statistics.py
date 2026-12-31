"""One line of exact statistics per signal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import tzinfo

import numpy as np

from ..budget import TokenBudget
from ..formatting import (
    TimeFormatter,
    decimals_for,
    format_duration,
    format_exact,
    format_holes,
    format_number,
    standalone_clock,
)
from ..series import Series
from ..timestamps import Window

_STATES_LISTED = 4
_OMITTED_NAMES_SHARE = 6  # names of omitted signals may use 1/6 of the budget


@dataclass(frozen=True)
class StatisticsView:
    """A heading and one line per signal, of which any number can be shown."""

    heading: str
    names: list[str]
    lines: list[str]
    budget: TokenBudget

    @classmethod
    def create(
        cls, heading: str, signals: Sequence[Series], window: Window, tz: tzinfo, budget: TokenBudget
    ) -> StatisticsView:
        holes = [signal.holes(window) for signal in signals if len(signal)]
        are_shared = len(holes) > 1 and any(holes[0]) and all(other == holes[0] for other in holes)
        if are_shared:  # state them once instead of once per signal
            heading += f"\nAll signals: {'; '.join(format_holes(holes[0], standalone_clock(signals, tz)))}"
        lines = [_describe(signal, window, tz, with_holes=not are_shared) for signal in signals]
        return cls(heading, [signal.name for signal in signals], lines, budget)

    def render(self, count: int) -> str:
        """Show the first ``count`` signals and say which ones are left out."""
        parts = [self.heading, *self.lines[:count]]
        if count < len(self.lines):
            parts.append(self._omission_note(self.names[count:]))
        return "\n".join(parts)

    def _omission_note(self, names: Sequence[str]) -> str:
        note = f"({len(names)} more signals without statistics: {', '.join(names)})"
        if self.budget.count(note) <= self.budget.limit // _OMITTED_NAMES_SHARE:
            return note
        return f"({len(names)} more signals not listed; name them to see them)"


def _describe(signal: Series, window: Window, tz: tzinfo, with_holes: bool) -> str:
    if not len(signal):
        return f"- {signal.title}: no samples"
    format_time = standalone_clock([signal], tz)
    facts = [_sampling(signal), *_value_facts(signal, format_time)]
    if with_holes:
        facts += format_holes(signal.holes(window), format_time)
    if signal.missing:
        facts.append(f"{signal.missing} missing values ignored")
    return f"- {signal.title}: {'; '.join(facts)}"


def _sampling(signal: Series) -> str:
    if len(signal) == 1:
        return "n=1"
    return f"n={len(signal)} every ~{format_duration(np.median(np.diff(signal.times)))}"


def _value_facts(signal: Series, format_time: TimeFormatter) -> list[str]:
    values = signal.values
    if signal.is_state:
        states = ", ".join(f"{label} {share:.0%}" for label, share in signal.top_states(_STATES_LISTED))
        return [f"states {states}", f"{np.count_nonzero(np.diff(values))} changes"]
    lowest, highest = values.argmin(), values.argmax()
    if values[lowest] == values[highest]:
        return [f"constant {format_exact(values[0])}"]
    return [
        f"min {format_exact(values[lowest])} @{format_time(signal.times[lowest])}",
        f"max {format_exact(values[highest])} @{format_time(signal.times[highest])}",
        f"mean {format_number(values.mean(), decimals_for(signal.spread))}",
        f"first {format_exact(values[0])}",
        f"last {format_exact(values[-1])}",
    ]
