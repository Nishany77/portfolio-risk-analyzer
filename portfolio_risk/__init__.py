"""Portfolio risk and returns analyzer.

A small toolkit for measuring the risk-adjusted performance of a portfolio:
returns, volatility, Sharpe/Sortino, drawdowns, VaR, and benchmark-relative
metrics such as beta, alpha and tracking error.
"""

from .metrics import (  # noqa: F401
    alpha,
    annualised_volatility,
    beta,
    cagr,
    calmar_ratio,
    conditional_var,
    correlation_matrix,
    cumulative_growth,
    drawdown_series,
    historical_var,
    information_ratio,
    max_drawdown,
    portfolio_returns,
    risk_contribution,
    sharpe_ratio,
    sortino_ratio,
    summary,
    to_returns,
    total_return,
    tracking_error,
)

__version__ = "0.1.0"

__all__ = [name for name in dir() if not name.startswith("_")]
