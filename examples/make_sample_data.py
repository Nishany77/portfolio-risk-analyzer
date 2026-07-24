"""Generate the bundled sample price file.

Simulates five Indian large caps plus a NIFTY-style index using a one-factor
model, so the sample data has realistic correlation structure: each stock loads
on the market factor with its own beta plus idiosyncratic noise.

Run from the repo root:  python examples/make_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Seed chosen so the simulated market path realises roughly its intended drift
# (~9% CAGR after variance drag). Other seeds are valid draws but can produce a
# multi-year bear market, which makes for a confusing first-run demo.
SEED = 8
START = "2022-01-03"
N_DAYS = 750  # roughly three trading years

# ticker -> (beta to market, annual idiosyncratic vol, annual alpha drift)
UNIVERSE = {
    "RELIANCE": (1.05, 0.18, 0.04),
    "TCS": (0.75, 0.16, 0.03),
    "HDFCBANK": (1.10, 0.17, 0.01),
    "ITC": (0.65, 0.15, 0.06),
    "TATAMOTORS": (1.45, 0.28, 0.08),
}

MARKET_ANNUAL_RETURN = 0.11
MARKET_ANNUAL_VOL = 0.15
TRADING_DAYS = 252


def main() -> None:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range(START, periods=N_DAYS)

    mkt_daily_mu = MARKET_ANNUAL_RETURN / TRADING_DAYS
    mkt_daily_sd = MARKET_ANNUAL_VOL / np.sqrt(TRADING_DAYS)
    market = rng.normal(mkt_daily_mu, mkt_daily_sd, N_DAYS)

    frame = {"NIFTY": 100 * np.cumprod(1 + market)}

    for ticker, (beta, idio_vol, drift) in UNIVERSE.items():
        idio = rng.normal(
            drift / TRADING_DAYS, idio_vol / np.sqrt(TRADING_DAYS), N_DAYS
        )
        returns = beta * market + idio
        frame[ticker] = 100 * np.cumprod(1 + returns)

    df = pd.DataFrame(frame, index=dates).round(2)
    df.index.name = "Date"

    out = Path(__file__).resolve().parents[1] / "data" / "sample_prices.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"wrote {out} ({len(df)} rows, {len(df.columns)} series)")


if __name__ == "__main__":
    main()
