"""Errors raised on purpose."""


class LensError(ValueError):
    """A request that cannot be answered.

    The message is written for the model that made the request, so that it can
    correct itself on the next call.
    """


class NoDataError(ValueError):
    """There is not a single sample to look at."""
