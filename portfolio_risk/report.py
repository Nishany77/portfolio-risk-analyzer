"""Formatting and chart generation for analysis output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics  # noqa: E402

# Metrics that read naturally as percentages rather than raw ratios.
PERCENT_METRICS = {
    "total_return",
    "cagr",
    "annual_volatility",
    "max_drawdown",
    "var_95",
    "cvar_95",
    "alpha",
    "tracking_error",
}

LABELS = {
    "total_return": "Total return",
    "cagr": "CAGR",
    "annual_volatility": "Annualised volatility",
    "sharpe_ratio": "Sharpe ratio",
    "sortino_ratio": "Sortino ratio",
    "max_drawdown": "Max drawdown",
    "calmar_ratio": "Calmar ratio",
    "var_95": "Value at Risk (95%)",
    "cvar_95": "Conditional VaR (95%)",
    "beta": "Beta vs benchmark",
    "alpha": "Alpha (annualised)",
    "tracking_error": "Tracking error",
    "information_ratio": "Information ratio",
}


def format_value(name: str, value: float) -> str:
    if pd.isna(value):
        return "n/a"
    if name in PERCENT_METRICS:
        return f"{value * 100:,.2f}%"
    return f"{value:,.2f}"


def format_summary(stats: dict[str, float], title: str = "Portfolio summary") -> str:
    """Render the metric dict as an aligned plain-text table."""
    rows = [(LABELS.get(k, k), format_value(k, v)) for k, v in stats.items()]
    label_w = max(len(r[0]) for r in rows)
    value_w = max(len(r[1]) for r in rows)
    width = label_w + value_w + 3

    lines = [title, "=" * width]
    lines += [f"{label:<{label_w}}   {value:>{value_w}}" for label, value in rows]
    return "\n".join(lines)


def format_risk_contribution(contrib: pd.Series) -> str:
    rows = [(str(k), f"{v * 100:,.2f}%") for k, v in contrib.items()]
    label_w = max(len(r[0]) for r in rows)
    lines = ["Risk contribution (share of portfolio variance)", "=" * (label_w + 12)]
    lines += [f"{label:<{label_w}}   {value:>8}" for label, value in rows]
    return "\n".join(lines)


def format_correlations(corr: pd.DataFrame) -> str:
    return "Correlation matrix\n" + "=" * 18 + "\n" + corr.round(2).to_string()


def save_charts(
    portfolio: pd.Series,
    outdir: str | Path,
    benchmark: pd.Series | None = None,
    corr: pd.DataFrame | None = None,
) -> list[Path]:
    """Write growth, drawdown and correlation charts. Returns written paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Growth of 100 units
    fig, ax = plt.subplots(figsize=(10, 5))
    port_curve = metrics.cumulative_growth(portfolio) * 100
    ax.plot(port_curve.index, port_curve.values, label="Portfolio", lw=1.6)
    if benchmark is not None:
        bench_curve = metrics.cumulative_growth(benchmark) * 100
        ax.plot(bench_curve.index, bench_curve.values, label="Benchmark", lw=1.2, alpha=0.75)
    ax.set_title("Growth of 100 invested")
    ax.set_ylabel("Value")
    ax.set_xlabel("")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = outdir / "growth.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # 2. Drawdown
    fig, ax = plt.subplots(figsize=(10, 4))
    dd = metrics.drawdown_series(portfolio)
    ax.fill_between(dd.index, dd.values * 100, 0, color="#b3202c", alpha=0.35)
    ax.plot(dd.index, dd.values * 100, color="#b3202c", lw=1.1)
    ax.set_title("Portfolio drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = outdir / "drawdown.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # 3. Correlation heatmap
    if corr is not None and len(corr) > 1:
        fig, ax = plt.subplots(figsize=(1.1 * len(corr) + 2.5, 1.0 * len(corr) + 2))
        im = ax.imshow(corr.values, cmap="RdYlGn_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr)), corr.index)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(
                    j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=9,
                )
        ax.set_title("Asset correlation matrix")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        path = outdir / "correlation.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    return written
