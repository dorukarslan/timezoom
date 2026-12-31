"""Token budgets: how much text an answer may use."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from .errors import LensError

TokenCounter = Callable[[str], int]

MIN_BUDGET = 200

_TOKEN_LIKE = re.compile(r"\d{1,3}|[A-Za-z]{1,5}|[^\sA-Za-z0-9]|\n")


def estimate_tokens(text: str) -> int:
    """Deliberately high estimate for numeric tables, without a tokenizer dependency.

    Tokenizers differ per model. Pass your own ``count_tokens`` to ``Lens`` when
    the budget must be exact for one specific model.
    """
    return len(_TOKEN_LIKE.findall(text))


@dataclass(frozen=True)
class TokenBudget:
    """A token limit together with the counter that measures it."""

    limit: int
    count: TokenCounter = estimate_tokens

    def __post_init__(self) -> None:
        if self.limit < MIN_BUDGET:
            raise LensError(f"budget must be at least {MIN_BUDGET} tokens")

    def with_limit(self, limit: int) -> TokenBudget:
        return replace(self, limit=limit)

    def half(self) -> TokenBudget:
        return self.with_limit(max(self.limit // 2, MIN_BUDGET))

    def fits(self, text: str) -> bool:
        return self.count(text) <= self.limit

    def largest_fit(self, render: Callable[[int], str], most: int) -> str | None:
        """Return ``render(n)`` for the largest ``n <= most`` that fits, or None.

        ``render`` must produce longer text for larger ``n``.
        """
        best = None
        low, high = 0, most
        while low <= high:
            middle = (low + high) // 2
            text = render(middle)
            if self.fits(text):
                best, low = text, middle + 1
            else:
                high = middle - 1
        return best

    def require_fit(self, render: Callable[[int], str], most: int) -> str:
        """Like ``largest_fit``, but an answer that cannot fit at all is an error."""
        text = self.largest_fit(render, most)
        if text is None:
            raise LensError(
                f"nothing useful fits in {self.limit} tokens; raise the budget or name fewer signals"
            )
        return text
