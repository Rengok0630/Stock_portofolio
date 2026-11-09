"""
Exploratory Data Analysis and Financial Risk Diagnostics Module
==============================================================
Provides diagnostic functions to analyze stylized empirical facts of financial returns:
1. Cumulative wealth progression and drawdowns
2. Volatility clustering and long-memory persistence in absolute returns
3. Time-varying cross-asset correlations (stress co-movement)
4. Non-normality and fat tails (excess kurtosis, 4-sigma shocks)
5. Stationarity testing via the Augmented Dickey-Fuller (ADF) test
"""

import warnings
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, skew, kurtosis
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

warnings.filterwarnings("ignore")

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    TICKERS,
    TRADING_DAYS_PER_YEAR,
    HORIZON,
)

WINDOW = HORIZON


def compute_cumulative_growth(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute wealth growth of a $1 investment compounded over time.
    For log returns r_t: Wealth_T = exp(sum(r_t)).
    """
    return np.exp(returns_df.cumsum())


def compute_rolling_volatility(
    returns_df: pd.DataFrame,
    window: int = WINDOW
) -> pd.DataFrame:
    """
    Compute annualized rolling sample standard deviation over a sliding window.
    sigma_annual = std(r) * sqrt(252)
    """
    return returns_df.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def compute_drawdown(log_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the percentage drawdown below the running peak (high-water mark).

    Drawdown_t = (Wealth_t / Peak_t) - 1.
    Values are in [ -1.0, 0.0 ], where 0 indicates an all-time high.
    """
    wealth = np.exp(log_returns.cumsum())
    peak = wealth.cummax()
    return (wealth / peak) - 1.0


def compute_avg_pairwise_corr(returns_df: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    Compute rolling average pairwise correlation across all asset pairs.

    FINANCIAL INSIGHT:
    During market panic or liquidity crunches, correlations across sectors spike toward 1.0
    ("in a crash, all correlations go to 1"), eroding the benefits of portfolio diversification
    exactly when needed most.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Daily returns for the stock basket.
    window : int
        Rolling window in trading days (default 63 ~ 3 months).

    Returns
    -------
    pd.Series
        Rolling average pairwise correlation excluding diagonal 1.0s.
    """
    n_assets = returns_df.shape[1]
    # rolling(window).corr() creates a MultiIndex (date, asset) dataframe
    rolling_corr = returns_df.rolling(window).corr()
    
    # Reshape into a 3D tensor: (n_dates, n_assets, n_assets)
    mats = rolling_corr.values.reshape(-1, n_assets, n_assets)
    dates = rolling_corr.index.get_level_values(0).unique()
    
    # Subtract diagonal entries (which equal n_assets since Corr(X,X)=1)
    # and divide by the number of off-diagonal elements: n * (n - 1)
    off_diag_avg = (mats.sum(axis=(1, 2)) - n_assets) / (n_assets * (n_assets - 1))
    return pd.Series(off_diag_avg, index=dates)


def run_stationarity_tests(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    rolling_vol: pd.Series
) -> pd.DataFrame:
    """
    Perform Augmented Dickey-Fuller (ADF) tests to evaluate unit roots / stationarity.

    HYPOTHESIS:
    - H0: Series has a unit root (non-stationary).
    - H1: Series is stationary (p-value < 0.05).
    Asset prices are non-stationary (I(1) integrated), while returns and realized
    volatilities are stationary (I(0)), satisfying machine learning input assumptions.
    """
    def adf_pvalue(series: pd.Series) -> float:
        return adfuller(series.dropna(), autolag="AIC")[1]

    rows = []
    # Test key stock prices (non-stationary) vs log returns (stationary)
    for name in ["SPY", "AAPL", "XOM"]:
        rows.append({
            "Series": f"{name} log price",
            "p_value": adf_pvalue(np.log(prices[name]))
        })
        rows.append({
            "Series": f"{name} log return",
            "p_value": adf_pvalue(returns[name])
        })

    # Test rolling portfolio volatility and VIX index level
    rows.append({
        "Series": "Portfolio 21d Volatility",
        "p_value": adf_pvalue(rolling_vol)
    })
    rows.append({
        "Series": "VIX Level",
        "p_value": adf_pvalue(returns["VIX"])
    })

    adf_df = pd.DataFrame(rows)
    adf_df["Stationary? (p < 0.05)"] = np.where(adf_df["p_value"] < 0.05, "Yes", "No")
    adf_df["p_value"] = adf_df["p_value"].round(4)
    return adf_df


def generate_all_eda_plots(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    save: bool = True
) -> None:
    """
    Generate and save all diagnostic exploratory plots:
    1. Cumulative Growth ($1 invested)
    2. Rolling Realized Volatility vs VIX
    3. Volatility Clustering (Autocorrelation of r vs |r|)
    4. Correlation Heatmap & Rolling Average Correlation vs Volatility
    5. Drawdowns Over Time
    6. Return Distribution and Fat Tails vs Normal Curve
    """
    assets = TICKERS + ["PORTFOLIO", "SPY"]
    growth = compute_cumulative_growth(returns[assets])
    rolling_vol = compute_rolling_volatility(returns[assets])
    port_returns = returns["PORTFOLIO"]

    # 1. Cumulative Growth
    fig, ax = plt.subplots(figsize=(12, 5))
    growth[TICKERS].plot(ax=ax, alpha=0.35, linewidth=1)
    growth["PORTFOLIO"].plot(ax=ax, color="black", linewidth=2.5, label="Portfolio (Monthly Rebal)")
    growth["SPY"].plot(ax=ax, color="tab:red", linewidth=2, linestyle="--", label="SPY Benchmark")
    ax.set_title("Growth of $1 Compounded Over 10 Years")
    ax.set_ylabel("Wealth ($)")
    ax.legend(ncol=5, fontsize=8)
    if save:
        fig.savefig(FIGURES_DIR / "eda_01_cumulative_growth.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Rolling Volatility
    fig, ax = plt.subplots(figsize=(12, 5))
    (rolling_vol["PORTFOLIO"] * 100).plot(ax=ax, color="black", label="Portfolio (21d Realized Vol)")
    (rolling_vol["SPY"] * 100).plot(ax=ax, color="tab:red", alpha=0.7, label="SPY (21d Realized Vol)")
    returns["VIX"].plot(ax=ax, color="tab:blue", alpha=0.5, label="VIX Index (Implied Vol)")
    ax.set_title("21-Day Rolling Annualized Volatility (%)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend()
    if save:
        fig.savefig(FIGURES_DIR / "eda_02_rolling_volatility.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Volatility Clustering (Autocorrelation)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(port_returns, lags=60, ax=axes[0], zero=False, title="Autocorrelation of Daily Returns (Noise)")
    plot_acf(port_returns.abs(), lags=60, ax=axes[1], zero=False, title="Autocorrelation of |Returns| (Volatility Memory)")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "eda_03_volatility_clustering.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation Matrix & Rolling Pairwise Correlation
    corr_matrix = returns[TICKERS].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Pairwise Return Correlation Matrix (Full Sample)")
    if save:
        fig.savefig(FIGURES_DIR / "eda_04_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Rolling average correlation vs volatility
    avg_corr = compute_avg_pairwise_corr(returns[TICKERS], window=63)
    fig, ax1 = plt.subplots(figsize=(12, 4))
    avg_corr.plot(ax=ax1, color="tab:purple", label="Avg Pairwise Correlation (63d)")
    ax1.set_ylabel("Correlation")
    ax2 = ax1.twinx()
    (rolling_vol["PORTFOLIO"] * 100).plot(ax=ax2, color="black", alpha=0.3, label="Portfolio Vol (%)")
    ax2.set_ylabel("Volatility (%)")
    ax1.set_title("Co-movement Spikes During Market Stress")
    fig.legend(loc="upper left")
    if save:
        fig.savefig(FIGURES_DIR / "eda_05_rolling_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Drawdowns
    dd = compute_drawdown(returns[assets])
    fig, ax = plt.subplots(figsize=(12, 4))
    (dd["PORTFOLIO"] * 100).plot(ax=ax, color="black", label="Portfolio")
    (dd["SPY"] * 100).plot(ax=ax, color="tab:red", alpha=0.7, label="SPY")
    ax.fill_between(dd.index, dd["PORTFOLIO"] * 100, 0, color="black", alpha=0.1)
    ax.set_title("Historical Drawdowns (% Below High-Water Mark)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    if save:
        fig.savefig(FIGURES_DIR / "eda_06_drawdowns.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Fat Tails and Non-Normality
    z = (port_returns - port_returns.mean()) / port_returns.std()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(z, bins=120, density=True, alpha=0.6, label="Standardized Portfolio Returns")
    x_axis = np.linspace(-8, 8, 400)
    ax.plot(x_axis, norm.pdf(x_axis), color="tab:red", linewidth=2, label="Theoretical Normal Gaussian")
    ax.set_xlim(-8, 8)
    ax.set_title("Empirical Return Distribution vs Normal Bell Curve (Fat Tails)")
    ax.set_xlabel("Standard Deviations from Mean (z-score)")
    ax.legend()
    if save:
        fig.savefig(FIGURES_DIR / "eda_07_fat_tails.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[EDA] Diagnostic figures saved to {FIGURES_DIR}.")


if __name__ == "__main__":
    from src.data_loader import load_raw_data, prepare_returns_dataset
    prices, volume = load_raw_data()
    returns = prepare_returns_dataset(prices)
    generate_all_eda_plots(returns, prices)
    rolling_vol = compute_rolling_volatility(returns[["PORTFOLIO"]])["PORTFOLIO"]
    adf_summary = run_stationarity_tests(prices, returns, rolling_vol)
    print("\n--- Augmented Dickey-Fuller (ADF) Stationarity Results ---")
    print(adf_summary.to_string(index=False))
