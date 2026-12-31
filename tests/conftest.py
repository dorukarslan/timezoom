"""Shared test data."""

import pytest
import vehicle_day

from tszoom import Lens


@pytest.fixture(scope="session")
def day():
    """A synthetic vehicle day with a known overheat, voltage dip and data gap."""
    return Lens(vehicle_day.make(), units=vehicle_day.UNITS)
