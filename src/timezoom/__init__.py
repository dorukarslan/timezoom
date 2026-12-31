"""Zoomable, token-budgeted time series for LLMs."""

from .budget import estimate_tokens
from .errors import LensError
from .lens import Lens

__all__ = ["Lens", "LensError", "estimate_tokens"]
__version__ = "0.1.2"
