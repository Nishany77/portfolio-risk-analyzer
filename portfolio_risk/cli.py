"""Command line interface for the portfolio risk analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import data, metrics, report


def parse_weights(pairs: list[str]) -> dict[str, float]:
    """Parse ``TICKER=WEIGHT`` arguments into a dict."""
    weights: dict[str, float] = {}
    for pair in pairs:
        if "=" not in pair:
            raise argparse.ArgumentTypeError(
                f"invalid weight {pair!r}; expected format TICKER=WEIGHT (e.g. INFY=0.25)"
            )
        ticker, raw = pair.split("=", 1)
        try:
            weights[ticker.strip()] = float(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"weight for {ticker!r} is not a number: {raw!r}")
    return weights


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="portfolio-risk",
        description="Compute risk and return metrics for a portfolio of assets.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="path to a wide CSV of prices (date column + one column per ticker)")
    src.add_argument("--tickers", nargs="+", help="download these tickers via yfinance")

    p.add_argument("--weights", nargs="+", default=None,
                   help="portfolio weights as TICKER=WEIGHT; defaults to equal weight")
    p.add_argument("--benchmark", default=None,
                   help="benchmark column name (CSV) or ticker (yfinance)")
    p.add_argument("--start", default=None, help="start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="end date YYYY-MM-DD")
    p.add_argument("--risk-free", type=float, default=0.0,
                   help="annual risk-free rate as a decimal, e.g. 0.07 for 7%%")
    p.add_argument("--periods-per-year", type=int, default=metrics.TRADING_DAYS,
                   help="observations per year (252 daily, 12 monthly)")
    p.add_argument("--charts", metavar="DIR", default=None,
                   help="write growth/drawdown/correlation charts to this directory")
    p.add_argument("--json", action="store_true", help="emit metrics as JSON instead of a table")
    return p


def load_prices(args) -> pd.DataFrame:
    if args.csv:
        prices = data.load_csv(args.csv)
        if args.start:
            prices = prices[prices.index >= pd.to_datetime(args.start)]
        if args.end:
            prices = prices[prices.index <= pd.to_datetime(args.end)]
        return prices

    tickers = list(args.tickers)
    if args.benchmark and args.benchmark not in tickers:
        tickers.append(args.benchmark)
    return data.load_yfinance(tickers, start=args.start, end=args.end)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        prices = load_prices(args)
    except (FileNotFoundError, KeyError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if prices.empty:
        print("error: no price data in the selected range", file=sys.stderr)
        return 1

    benchmark_returns = None
    if args.benchmark:
        if args.benchmark not in prices.columns:
            print(
                f"error: benchmark {args.benchmark!r} not found in data; "
                f"available: {list(prices.columns)}",
                file=sys.stderr,
            )
            return 1
        benchmark_returns = metrics.to_returns(prices[[args.benchmark]]).iloc[:, 0]
        prices = prices.drop(columns=[args.benchmark])

    asset_returns = metrics.to_returns(prices)

    if args.weights:
        try:
            weights = parse_weights(args.weights)
        except argparse.ArgumentTypeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    else:
        weights = {c: 1.0 for c in asset_returns.columns}

    try:
        port = metrics.portfolio_returns(asset_returns, weights)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if benchmark_returns is not None:
        aligned = pd.concat([port, benchmark_returns], axis=1).dropna()
        port, benchmark_returns = aligned.iloc[:, 0], aligned.iloc[:, 1]

    stats = metrics.summary(
        port, benchmark_returns, args.risk_free, args.periods_per_year
    )

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        span = f"{port.index[0]:%Y-%m-%d} to {port.index[-1]:%Y-%m-%d} ({len(port)} periods)"
        print(report.format_summary(stats, f"Portfolio summary  |  {span}"))
        if len(asset_returns.columns) > 1:
            print()
            print(report.format_risk_contribution(
                metrics.risk_contribution(asset_returns, weights)
            ))
            print()
            print(report.format_correlations(metrics.correlation_matrix(asset_returns)))

    if args.charts:
        corr = metrics.correlation_matrix(asset_returns) if len(asset_returns.columns) > 1 else None
        written = report.save_charts(port, args.charts, benchmark_returns, corr)
        print(f"\nCharts written to {Path(args.charts).resolve()}:")
        for path in written:
            print(f"  - {path.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
