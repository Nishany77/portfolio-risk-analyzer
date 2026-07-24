"""Core risk and return metrics for a portfolio of assets.

All functions operate on pandas Series/DataFrames of *simple* returns
(not log returns) unless stated otherwise. Annualisation assumes
`periods_per_year` observations per year (252 for daily data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Dispersion below this is treated as zero. Guards against a constant series
# producing a non-zero standard deviation (~1e-19) through floating point
# error, which would otherwise blow up ratio metrics to absurd magnitudes.
_ZERO_TOL = 1e-12


# ---------------------------------------------------------------------------
# Return construction
# ---------------------------------------------------------------------------

def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert a price series/frame into simple periodic returns."""
    return prices.sort_index().pct_change().dropna(how="all")


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float] | pd.Series) -> pd.Series:
    """Weighted portfolio return series.

    Weights are normalised to sum to 1 so the caller can pass raw allocations
    (e.g. rupee amounts) without pre-processing.
    """
    w = pd.Series(weights, dtype="float64")
    missing = set(w.index) - set(returns.columns)
    if missing:
        raise KeyError(f"weights reference unknown assets: {sorted(missing)}")
    if w.sum() == 0:
        raise ValueError("weights sum to zero")
    w = w / w.sum()
    return (returns[w.index] * w).sum(axis=1)


def cumulative_growth(returns: pd.Series) -> pd.Series:
    """Growth of 1 unit of currency invested at the start."""
    return (1 + returns).cumprod()


# ---------------------------------------------------------------------------
# Return metrics
# ---------------------------------------------------------------------------

def total_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate implied by the return series."""
    n_periods = len(returns)
    if n_periods == 0:
        return float("nan")
    years = n_periods / periods_per_year
    growth = (1 + returns).prod()
    if growth <= 0 or years <= 0:
        return float("nan")
    return float(growth ** (1 / years) - 1)


def annualised_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Standard deviation of returns, scaled to annual terms."""
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


# ---------------------------------------------------------------------------
# Risk-adjusted metrics
# ---------------------------------------------------------------------------

def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe ratio.

    `risk_free_rate` is an annual rate; it is de-annualised before subtracting
    so that the excess-return series is on the same periodicity as `returns`.
    """
    rf_per_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - rf_per_period
    sd = excess.std(ddof=1)
    if np.isnan(sd) or sd < _ZERO_TOL:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Like Sharpe, but penalises only downside deviation."""
    rf_per_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - rf_per_period
    downside = excess[excess < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else np.nan
    if np.isnan(dd) or dd < _ZERO_TOL:
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough decline, as a negative fraction."""
    curve = cumulative_growth(returns)
    peak = curve.cummax()
    return float((curve / peak - 1).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    curve = cumulative_growth(returns)
    return curve / curve.cummax() - 1


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """CAGR divided by the magnitude of max drawdown."""
    mdd = abs(max_drawdown(returns))
    if np.isnan(mdd) or mdd < _ZERO_TOL:
        return float("nan")
    return float(cagr(returns, periods_per_year) / mdd)


# ---------------------------------------------------------------------------
# Tail risk
# ---------------------------------------------------------------------------

def historical_var(returns: pd.Series, level: float = 0.05) -> float:
    """Historical Value at Risk at the given confidence level.

    Returned as a negative number, e.g. -0.021 means "on the worst 5% of days
    the portfolio lost at least 2.1%".
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    return float(returns.quantile(level))


def conditional_var(returns: pd.Series, level: float = 0.05) -> float:
    """Expected shortfall: the mean loss in the worst `level` tail."""
    var = historical_var(returns, level)
    tail = returns[returns <= var]
    return float(tail.mean()) if len(tail) else float("nan")


# ---------------------------------------------------------------------------
# Benchmark-relative metrics
# ---------------------------------------------------------------------------

def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    """Sensitivity of the portfolio to benchmark moves (OLS slope)."""
    joined = pd.concat([returns, benchmark], axis=1).dropna()
    if len(joined) < 2:
        return float("nan")
    port, bench = joined.iloc[:, 0], joined.iloc[:, 1]
    var_b = bench.var(ddof=1)
    if np.isnan(var_b) or var_b < _ZERO_TOL ** 2:
        return float("nan")
    return float(port.cov(bench) / var_b)


def alpha(
    returns: pd.Series,
    benchmark: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Jensen's alpha versus the benchmark (CAPM residual)."""
    b = beta(returns, benchmark)
    if np.isnan(b):
        return float("nan")
    rp = cagr(returns, periods_per_year)
    rb = cagr(benchmark, periods_per_year)
    return float(rp - (risk_free_rate + b * (rb - risk_free_rate)))


def tracking_error(
    returns: pd.Series, benchmark: pd.Series, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised standard deviation of active (portfolio minus benchmark) returns."""
    joined = pd.concat([returns, benchmark], axis=1).dropna()
    active = joined.iloc[:, 0] - joined.iloc[:, 1]
    return float(active.std(ddof=1) * np.sqrt(periods_per_year))


def information_ratio(
    returns: pd.Series, benchmark: pd.Series, periods_per_year: int = TRADING_DAYS
) -> float:
    """Active return per unit of tracking error."""
    te = tracking_error(returns, benchmark, periods_per_year)
    if np.isnan(te) or te < _ZERO_TOL:
        return float("nan")
    active = cagr(returns, periods_per_year) - cagr(benchmark, periods_per_year)
    return float(active / te)


# ---------------------------------------------------------------------------
# Portfolio structure
# ---------------------------------------------------------------------------

def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def risk_contribution(returns: pd.DataFrame, weights: dict[str, float] | pd.Series) -> pd.Series:
    """Each holding's share of total portfolio variance.

    Uses marginal contribution to risk: w_i * (Cov @ w)_i / portfolio variance.
    Contributions sum to 1 and can be negative for diversifying assets.
    """
    w = pd.Series(weights, dtype="float64")
    w = w / w.sum()
    cov = returns[w.index].cov()
    port_var = float(w @ cov @ w)
    if port_var == 0:
        raise ValueError("portfolio variance is zero")
    contrib = w * (cov @ w) / port_var
    return contrib.sort_values(ascending=False)


def summary(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict[str, float]:
    """Full metric set for a single return series."""
    out = {
        "total_return": total_return(returns),
        "cagr": cagr(returns, periods_per_year),
        "annual_volatility": annualised_volatility(returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar_ratio": calmar_ratio(returns, periods_per_year),
        "var_95": historical_var(returns, 0.05),
        "cvar_95": conditional_var(returns, 0.05),
    }
    if benchmark is not None:
        out.update(
            {
                "beta": beta(returns, benchmark),
                "alpha": alpha(returns, benchmark, risk_free_rate, periods_per_year),
                "tracking_error": tracking_error(returns, benchmark, periods_per_year),
                "information_ratio": information_ratio(returns, benchmark, periods_per_year),
            }
        )
    return out
