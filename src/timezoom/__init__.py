"""Zoomable, token-budgeted time series for LLMs."""

from .budget import estimate_tokens
from .errors import LensError
from .lazy import LazyLens
from .lens import Lens

__all__ = ["LazyLens", "Lens", "LensError", "estimate_tokens"]
__version__ = "0.1.6"
