"""Unit tests for the risk and return metrics.

Where possible the expected values are derived analytically rather than
hard-coded from a previous run, so the tests catch real regressions.
"""

import numpy as np
import pandas as pd
import pytest

from portfolio_risk import metrics


@pytest.fixture
def flat_returns():
    """A constant 0.1% daily return over one trading year."""
    idx = pd.bdate_range("2024-01-01", periods=252)
    return pd.Series(0.001, index=idx)


@pytest.fixture
def two_assets():
    idx = pd.bdate_range("2024-01-01", periods=100)
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "AAA": rng.normal(0.0005, 0.01, 100),
            "BBB": rng.normal(0.0003, 0.015, 100),
        },
        index=idx,
    )


# --- return construction ----------------------------------------------------

def test_to_returns_matches_manual_calculation():
    prices = pd.DataFrame({"X": [100.0, 110.0, 99.0]}, index=pd.bdate_range("2024-01-01", periods=3))
    result = metrics.to_returns(prices)["X"]
    assert result.iloc[0] == pytest.approx(0.10)
    assert result.iloc[1] == pytest.approx(-0.10)


def test_portfolio_returns_normalises_weights(two_assets):
    """Passing raw allocations should equal passing normalised weights."""
    raw = metrics.portfolio_returns(two_assets, {"AAA": 60, "BBB": 40})
    normalised = metrics.portfolio_returns(two_assets, {"AAA": 0.6, "BBB": 0.4})
    pd.testing.assert_series_equal(raw, normalised)


def test_portfolio_returns_rejects_unknown_asset(two_assets):
    with pytest.raises(KeyError, match="CCC"):
        metrics.portfolio_returns(two_assets, {"CCC": 1.0})


def test_portfolio_returns_rejects_zero_weights(two_assets):
    with pytest.raises(ValueError, match="sum to zero"):
        metrics.portfolio_returns(two_assets, {"AAA": 0.0, "BBB": 0.0})


# --- return metrics ---------------------------------------------------------

def test_total_return_compounds(flat_returns):
    assert metrics.total_return(flat_returns) == pytest.approx(1.001 ** 252 - 1)


def test_cagr_of_one_year_equals_total_return(flat_returns):
    """With exactly one year of data, CAGR and total return coincide."""
    assert metrics.cagr(flat_returns) == pytest.approx(metrics.total_return(flat_returns))


def test_volatility_of_constant_series_is_zero(flat_returns):
    assert metrics.annualised_volatility(flat_returns) == pytest.approx(0.0)


def test_volatility_scales_with_sqrt_time():
    idx = pd.bdate_range("2024-01-01", periods=252)
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.normal(0, 0.01, 252), index=idx)
    expected = daily.std(ddof=1) * np.sqrt(252)
    assert metrics.annualised_volatility(daily) == pytest.approx(expected)


# --- risk-adjusted metrics --------------------------------------------------

def test_sharpe_is_nan_when_no_variance(flat_returns):
    """Regression: a constant series has std ~1e-19 rather than exactly 0 in
    floating point, which previously produced a Sharpe of ~7e16."""
    assert np.isnan(metrics.sharpe_ratio(flat_returns))


def test_ratio_metrics_never_explode_on_constant_series(flat_returns):
    for value in (
        metrics.sharpe_ratio(flat_returns),
        metrics.sortino_ratio(flat_returns),
        metrics.calmar_ratio(flat_returns),
    ):
        assert np.isnan(value) or abs(value) < 1e6


def test_sharpe_falls_when_risk_free_rises(two_assets):
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    assert metrics.sharpe_ratio(port, 0.0) > metrics.sharpe_ratio(port, 0.07)


def test_sortino_exceeds_sharpe_when_downside_is_muted():
    """A series with small losses but large gains is penalised less by Sortino."""
    idx = pd.bdate_range("2024-01-01", periods=100)
    returns = pd.Series([0.03 if i % 2 else -0.005 for i in range(100)], index=idx)
    assert metrics.sortino_ratio(returns) > metrics.sharpe_ratio(returns)


# --- drawdown ---------------------------------------------------------------

def test_max_drawdown_of_monotonic_series_is_zero(flat_returns):
    assert metrics.max_drawdown(flat_returns) == pytest.approx(0.0)


def test_max_drawdown_matches_known_path():
    """+50% then -40% gives a peak-to-trough decline of exactly 40%."""
    idx = pd.bdate_range("2024-01-01", periods=2)
    returns = pd.Series([0.5, -0.4], index=idx)
    assert metrics.max_drawdown(returns) == pytest.approx(-0.4)


def test_drawdown_series_never_positive(two_assets):
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    assert (metrics.drawdown_series(port) <= 1e-12).all()


# --- tail risk --------------------------------------------------------------

def test_var_is_the_empirical_quantile(two_assets):
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    assert metrics.historical_var(port, 0.05) == pytest.approx(port.quantile(0.05))


def test_cvar_is_at_least_as_severe_as_var(two_assets):
    """Expected shortfall averages the tail, so it cannot be milder than VaR."""
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    assert metrics.conditional_var(port, 0.05) <= metrics.historical_var(port, 0.05)


def test_var_rejects_invalid_level(two_assets):
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    with pytest.raises(ValueError):
        metrics.historical_var(port, 1.5)


# --- benchmark-relative -----------------------------------------------------

def test_beta_against_itself_is_one(two_assets):
    series = two_assets["AAA"]
    assert metrics.beta(series, series) == pytest.approx(1.0)


def test_beta_of_double_leverage_is_two(two_assets):
    bench = two_assets["AAA"]
    assert metrics.beta(bench * 2, bench) == pytest.approx(2.0)


def test_tracking_error_against_itself_is_zero(two_assets):
    series = two_assets["AAA"]
    assert metrics.tracking_error(series, series) == pytest.approx(0.0)


def test_alpha_of_identical_series_is_zero(two_assets):
    series = two_assets["AAA"]
    assert metrics.alpha(series, series) == pytest.approx(0.0, abs=1e-9)


# --- portfolio structure ----------------------------------------------------

def test_risk_contributions_sum_to_one(two_assets):
    contrib = metrics.risk_contribution(two_assets, {"AAA": 0.7, "BBB": 0.3})
    assert contrib.sum() == pytest.approx(1.0)


def test_correlation_matrix_has_unit_diagonal(two_assets):
    corr = metrics.correlation_matrix(two_assets)
    assert np.allclose(np.diag(corr.values), 1.0)


def test_summary_includes_benchmark_metrics_only_when_given(two_assets):
    port = metrics.portfolio_returns(two_assets, {"AAA": 0.5, "BBB": 0.5})
    assert "beta" not in metrics.summary(port)
    assert "beta" in metrics.summary(port, two_assets["AAA"])
