"""Matching the names that a model writes with the names that exist."""

from __future__ import annotations

from collections.abc import Iterable


def match_name(name: str, known: Iterable[str]) -> str | None:
    """The known name that is meant. Upper and lower case may differ if only one name fits."""
    known = list(known)
    if name in known:
        return name
    similar = [candidate for candidate in known if candidate.casefold() == name.casefold()]
    return similar[0] if len(similar) == 1 else None
