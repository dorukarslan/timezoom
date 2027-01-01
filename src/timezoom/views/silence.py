"""Saying where data is missing."""

from __future__ import annotations

from collections.abc import Sequence

from ..axis import Axis
from ..series import Holes, Series
from ..timestamps import Window

_GAPS_LISTED = 3


def describe_holes(holes: Holes, signals: Sequence[Series], axis: Axis) -> list[str]:
    """One phrase for each kind of hole. ``signals`` decide how precise the times are."""
    format_time = axis.standalone_clock(signals)

    def with_duration(text: str, period: Window) -> str:
        return f"{text} ({axis.format_duration(period.duration)})"

    facts = []
    if holes.before:
        facts.append(with_duration(f"no data before {format_time(holes.before.end)}", holes.before))
    if holes.gaps:
        longest = sorted(holes.gaps, key=lambda gap: -gap.duration)[:_GAPS_LISTED]
        listed = [
            with_duration(f"{format_time(gap.start)}-{format_time(gap.end)}", gap) for gap in sorted(longest)
        ]
        qualifier = ", longest" if len(holes.gaps) > _GAPS_LISTED else ""
        facts.append(f"{len(holes.gaps)} data gap(s){qualifier}: {', '.join(listed)}")
    if holes.after:
        facts.append(with_duration(f"no data after {format_time(holes.after.start)}", holes.after))
    return facts
