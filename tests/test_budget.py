"""Fitting text into a token limit."""

import pytest

from timezoom import LensError
from timezoom.budget import TokenBudget


def test_largest_fit_matches_a_linear_search():
    budget = TokenBudget(200, count=len)
    for size in (1, 7, 50, 199, 200):
        text = budget.largest_fit(lambda n, size=size: "x" * (n * size), most=1000)
        assert len(text) == min(1000, 200 // size) * size


def test_nothing_fits():
    budget = TokenBudget(200, count=len)
    assert budget.largest_fit(lambda n: "x" * 201, most=5) is None
    with pytest.raises(LensError, match="nothing useful fits"):
        budget.require_fit(lambda n: "x" * 201, most=5)


def test_half_never_goes_below_the_minimum():
    assert TokenBudget(1000).half().limit == 500
    assert TokenBudget(250).half().limit == 200
