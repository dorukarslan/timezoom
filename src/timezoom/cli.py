"""Command line: ``timezoom data.csv`` prints an overview, ``--mcp`` serves the file."""

from __future__ import annotations

import argparse
import asyncio
from typing import TYPE_CHECKING

from . import __version__
from .lens import DEFAULT_BUDGET, Lens

if TYPE_CHECKING:
    import pandas as pd

_PARQUET_SUFFIXES = (".parquet", ".pq")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        lens = Lens(read_table(args.file, args.time), tz=args.tz, budget=args.budget)
        if args.mcp:
            # Imported on demand: only this option needs the "mcp" extra.
            from .mcp_server import serve

            asyncio.run(serve(lens, __version__))
        else:
            print(lens.zoom(*args.zoom) if args.zoom else lens.overview())
    except ImportError as error:
        parser.error(f'{error}. Install what the command line needs: pip install "timezoom[mcp]"')
    except (ValueError, OSError) as error:
        parser.error(str(error))


def read_table(path: str, time_column: str | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet file and index it by time."""
    # Imported on demand: the library itself does not need pandas.
    import pandas as pd

    frame = pd.read_parquet(path) if path.endswith(_PARQUET_SUFFIXES) else pd.read_csv(path)
    if time_column is None and isinstance(frame.index, pd.DatetimeIndex):
        return frame
    times = frame.pop(time_column or frame.columns[0])
    unit = "s" if pd.api.types.is_numeric_dtype(times) else None  # epoch seconds, as in the Python API
    frame.index = pd.DatetimeIndex(pd.to_datetime(times, unit=unit))
    return frame


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="timezoom", description="Zoomable time series for LLMs")
    parser.add_argument("file", help="CSV or Parquet file, one column per signal")
    parser.add_argument("--time", help="timestamp column (default: DatetimeIndex or first column)")
    parser.add_argument("--tz", default="UTC", help="time zone for reading and showing times")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="maximum tokens per answer")
    parser.add_argument("--zoom", nargs=2, metavar=("START", "END"), help="print a window")
    parser.add_argument("--mcp", action="store_true", help="serve the file over MCP (stdio)")
    return parser
