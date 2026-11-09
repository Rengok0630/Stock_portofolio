"""
Data Loader and Portfolio Construction Module
=============================================
Handles downloading daily market data from Yahoo Finance, local caching,
forward-fill data cleaning, log returns calculation, and constructing a
monthly-rebalanced equal-weight equity portfolio.
"""

import os
from typing import Tuple
import numpy as np
import pandas as pd
import yfinance as yf

from src.config import (
    DATA_DIR,
    TICKERS,
    BENCHMARK,
    VIX,
    START_DATE,
    END_DATE,
    FORCE_REFRESH,
    TRADING_DAYS_PER_YEAR,
)


def load_raw_data(
    force_refresh: bool = FORCE_REFRESH
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download or load cached daily adjusted prices and trading volumes.

    Parameters
    ----------
    force_refresh : bool
        If True, ignore cached files and fetch fresh data from Yahoo Finance.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        prices: Daily adjusted closing prices for tickers, benchmark, and VIX.
        volume: Daily trading volume for tickers and benchmark.
    """
    price_file = DATA_DIR / "prices.csv"
    volume_file = DATA_DIR / "volume.csv"
    all_symbols = TICKERS + [BENCHMARK, VIX]

    # Check if cached files are available and non-empty
    loaded_from_cache = False
    if price_file.exists() and volume_file.exists() and not force_refresh:
        prices = pd.read_csv(price_file, index_col=0, parse_dates=True)
        volume = pd.read_csv(volume_file, index_col=0, parse_dates=True)
        # Verify cached data integrity: must have rows and no entirely-NaN columns
        if len(prices) > 500 and not prices[all_symbols].isna().all().any():
            print(f"[Data Loader] Loaded from cache ({len(prices)} trading days).")
            loaded_from_cache = True
        else:
            print("[Data Loader] Cached price file corrupted or incomplete. Re-downloading...")

    if not loaded_from_cache:
        print(f"[Data Loader] Downloading {len(all_symbols)} tickers from Yahoo Finance...")
        # auto_adjust=True adjusts for stock splits and dividend distributions
        raw = yf.download(
            all_symbols,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False
        )

        prices = raw["Close"][all_symbols]
        volume = raw["Volume"][TICKERS + [BENCHMARK]]

        # Persist raw download locally for reproducibility and rate-limit prevention
        prices.to_csv(price_file)
        volume.to_csv(volume_file)
        print(f"[Data Loader] Downloaded and cached to {DATA_DIR}.")

    # --- Data Cleaning ---
    # Minor exchange quote gaps (e.g., bank holidays or late prints) are forward-filled
    # up to a maximum of 3 consecutive trading days. Any rows with remaining NaNs are dropped.
    prices = prices.ffill(limit=3).dropna()
    volume = volume.reindex(prices.index)

    # Sanity checks
    assert len(prices) > 500, f"Error: Cleaned prices has only {len(prices)} rows (expected > 500)!"
    assert prices.isna().sum().sum() == 0, "Error: Missing values remain in cleaned prices!"
    assert (prices[TICKERS + [BENCHMARK]] > 0).all().all(), "Error: Non-positive price detected!"

    return prices, volume


def build_monthly_rebalanced_portfolio(stock_prices: pd.DataFrame) -> pd.Series:
    """
    Build an equal-weight portfolio that rebalances to 1/N at the start of each month.

    FINANCIAL RATIONALE:
    1. Simple returns R_t = (P_t - P_{t-1}) / P_{t-1} must be used to aggregate across
       assets, because portfolio value is a linear sum of asset values:
       V_p = sum(w_i * V_i). Log returns cannot be summed linearly across assets!
    2. Between rebalance dates, asset weights drift with market price movements.
    3. At the first trading day of every calendar month, weights reset to 1/N.
    4. The resulting simple portfolio return is converted to log return for time-series modeling.

    Parameters
    ----------
    stock_prices : pd.DataFrame
        Daily adjusted closing prices for the 8 portfolio stocks.

    Returns
    -------
    pd.Series
        Daily log returns of the monthly-rebalanced equal-weight portfolio.
    """
    simple_ret = stock_prices[TICKERS].pct_change().dropna()

    # Identify monthly boundary transitions
    month_series = pd.Series(simple_ret.index.to_period("M"), index=simple_ret.index)
    is_first_day_of_month = month_series.ne(month_series.shift(1))

    # Track asset growth within the month, starting from equal weight 1/N
    # (1 + R_i) cumprod gives the relative multiplier for each asset within its month
    growth_in_month = (1 + simple_ret).groupby(month_series).cumprod()

    # Average portfolio value within the month (starts each month normalized at 1.0)
    value_in_month = growth_in_month.mean(axis=1)

    # Calculate daily portfolio simple return as day-over-day change in portfolio value
    prev_value = value_in_month.shift(1)
    prev_value[is_first_day_of_month] = 1.0  # Reset base at each monthly rebalance
    port_simple = (value_in_month / prev_value) - 1

    # Convert simple return to log return: r_t = ln(1 + R_t)
    portfolio_log = np.log1p(port_simple).rename("PORTFOLIO")
    return portfolio_log


def prepare_returns_dataset(
    prices: pd.DataFrame,
    save: bool = True
) -> pd.DataFrame:
    """
    Calculate log returns for stocks and SPY benchmark, construct portfolio return,
    align VIX level, and save returns.csv.

    Parameters
    ----------
    prices : pd.DataFrame
        Cleaned price dataframe containing stocks, SPY, and VIX.
    save : bool
        Whether to save output to data/returns.csv.

    Returns
    -------
    pd.DataFrame
        Aligned dataframe containing stock log returns, portfolio log return,
        SPY benchmark log return, and VIX level.
    """
    stock_and_bench_prices = prices[TICKERS + [BENCHMARK]]
    
    # Calculate daily log returns: r_t = ln(P_t / P_{t-1})
    log_ret = np.log(stock_and_bench_prices / stock_and_bench_prices.shift(1)).dropna()

    # Align VIX index level.
    # Note: VIX is kept as a level (% annualized implied vol), NOT converted to a return!
    vix_series = prices[VIX].reindex(log_ret.index).rename("VIX")

    # Compute monthly-rebalanced portfolio log returns
    portfolio_log = build_monthly_rebalanced_portfolio(stock_and_bench_prices[TICKERS])

    # Combine into a unified returns matrix
    returns_df = log_ret[TICKERS].copy()
    returns_df["PORTFOLIO"] = portfolio_log
    returns_df["SPY"] = log_ret[BENCHMARK]
    returns_df["VIX"] = vix_series
    returns_df = returns_df.dropna()

    # Assert integrity
    assert returns_df.isna().sum().sum() == 0, "Returns dataframe has NaNs!"
    assert returns_df.index.is_monotonic_increasing, "Returns index is not monotonic!"

    if save:
        out_path = DATA_DIR / "returns.csv"
        returns_df.to_csv(out_path)
        print(f"[Data Loader] Saved clean returns dataset to {out_path} ({returns_df.shape}).")

    return returns_df


if __name__ == "__main__":
    prices, volume = load_raw_data()
    returns = prepare_returns_dataset(prices)
    ann_vol = (returns.drop(columns="VIX").std() * np.sqrt(TRADING_DAYS_PER_YEAR)).sort_values()
    print("\n--- Annualized Realized Volatility ---")
    for asset, vol in ann_vol.items():
        print(f"  {asset:10s}: {vol * 100:5.2f}%")
    print(f"\nPortfolio Volatility: {ann_vol['PORTFOLIO']*100:.2f}% vs Average Stock Volatility: {ann_vol[TICKERS].mean()*100:.2f}%")
