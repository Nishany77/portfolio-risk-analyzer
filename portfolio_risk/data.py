"""Price data loading.

Two sources are supported:

* ``csv``    - a local file with a date column and one column per ticker.
* ``yfinance`` - downloaded on demand (optional dependency).

Keeping the loader separate from the metrics means the analytics can be unit
tested without any network access.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path, date_column: str = "Date") -> pd.DataFrame:
    """Load a wide price file: one date column, one column per ticker."""
    df = pd.read_csv(path)
    if date_column not in df.columns:
        raise KeyError(
            f"column {date_column!r} not found; available columns: {list(df.columns)}"
        )
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.set_index(date_column).sort_index()
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")


def load_yfinance(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices via yfinance.

    Raises a clear error if the optional dependency is missing, so the CSV
    workflow keeps working in environments without network access.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "yfinance is required for live downloads. Install it with "
            "`pip install yfinance`, or use the CSV loader instead."
        ) from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"no data returned for tickers {tickers}")

    # yfinance returns a MultiIndex frame for multiple tickers, flat for one.
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    elif len(tickers) == 1 and list(prices.columns) == ["Close"]:
        prices.columns = tickers

    return prices.sort_index().dropna(how="all")


def align(prices: pd.DataFrame, benchmark: pd.Series | None = None):
    """Restrict all series to their common date range and drop gaps."""
    if benchmark is None:
        return prices.dropna(), None
    joined = prices.join(benchmark.rename("__benchmark__"), how="inner").dropna()
    return joined.drop(columns="__benchmark__"), joined["__benchmark__"]
