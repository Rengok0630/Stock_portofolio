"""
Volatility Targeting Strategy Backtest Module
=============================================
Evaluates the economic utility of volatility forecasts via a systematic
volatility-targeting (risk-parity) portfolio allocation overlay.

FINANCIAL CONCEPT:
Institutional risk parity strategies scale leverage inversely to predicted volatility:
    Exposure_t = min( MAX_LEVERAGE, Target_Volatility / Forecast_Volatility_t )
When forecast risk is elevated, exposure is trimmed to prevent catastrophic drawdowns.
When forecast risk is subdued, exposure is safely expanded.
The primary goal is NOT necessarily higher returns, but risk stabilization
(flatter realized volatility profile, reduced max drawdown, and improved Sharpe ratio).
"""

from typing import Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    STEP,
    TRADING_DAYS_PER_YEAR,
    FIGURES_DIR,
)


def compute_performance_metrics(daily_returns: pd.Series) -> Dict[str, float]:
    """
    Compute comprehensive portfolio performance and risk statistics.

    Metrics:
    - Annualized Return (%): Compounded annual growth rate (CAGR)
    - Annualized Volatility (%): Realized standard deviation * sqrt(252)
    - Sharpe Ratio: Annualized mean return / Annualized volatility (assuming rf=0)
    - Maximum Drawdown (%): Worst peak-to-trough drop in portfolio wealth
    - Risk Stability (Vol of Vol, %): Standard deviation of rolling 63-day realized volatility
    """
    clean_r = daily_returns.dropna()
    wealth = (1.0 + clean_r).cumprod()
    n_years = len(clean_r) / TRADING_DAYS_PER_YEAR

    # Compound Annual Growth Rate (CAGR)
    ann_ret = (wealth.iloc[-1] ** (1.0 / n_years)) - 1.0 if n_years > 0 else 0.0
    # Annualized volatility
    ann_vol = clean_r.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    # Sharpe ratio
    sharpe = (clean_r.mean() * TRADING_DAYS_PER_YEAR) / ann_vol if ann_vol > 0 else 0.0
    # Maximum drawdown
    drawdowns = (wealth / wealth.cummax()) - 1.0
    max_dd = drawdowns.min() * 100.0
    # Rolling 3-month realized volatility standard deviation (Vol of Vol)
    rolling_vol = clean_r.rolling(63).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    vol_of_vol = rolling_vol.std() * 100.0

    return {
        "Return (%/yr)": ann_ret * 100.0,
        "Volatility (%/yr)": ann_vol * 100.0,
        "Sharpe": sharpe,
        "Max drawdown (%)": max_dd,
        "Risk stability (vol of vol)": vol_of_vol,
    }


def simulate_volatility_targeting(
    forecast_vol: pd.Series,
    asset_simple_returns: pd.Series,
    target_vol: float,
    max_exposure: float = 1.5,
    rebalance_step: int = STEP,
    cost_per_turnover: float = 0.001
) -> pd.Series:
    """
    Simulate a realistic systematic volatility-targeting overlay strategy.

    REALISTIC EXECUTION RULES:
    1. Lookahead Prevention: Weight decided on day t close is executed on day t+1 open (shift(1)).
    2. Periodic Rebalancing: Exposure rebalances on a fixed 21-day schedule to control turnover costs.
    3. Transaction Costs: 10 basis points (0.10%) charged on absolute change in exposure.
    4. Leverage Cap: Exposure is bounded in [0, max_exposure] (1.5 = max 50% leverage).

    Parameters
    ----------
    forecast_vol : pd.Series
        Out-of-sample volatility forecast series.
    asset_simple_returns : pd.Series
        Underlying daily simple returns of the portfolio.
    target_vol : float
        Annualized target volatility (e.g. 15%).
    max_exposure : float
        Maximum allowable portfolio weight / leverage multiplier.
    rebalance_step : int
        Trading day cadence between exposure re-adjustments (21 days).
    cost_per_turnover : float
        One-way trading fee per unit exposure adjusted (0.001 = 10 bps).

    Returns
    -------
    pd.Series
        Daily net simple returns of the strategy.
    """
    # Inverse volatility scaling
    raw_exposure = (target_vol / forecast_vol).clip(0.0, max_exposure)

    # Rebalance periodically (every 21 trading days)
    rebalance_mask = np.arange(len(forecast_vol)) % rebalance_step == 0
    exposure = raw_exposure.where(rebalance_mask).ffill()

    # Calculate transaction costs when exposure changes
    turnover = exposure.diff().abs().fillna(exposure.iloc[0])
    costs = cost_per_turnover * turnover

    # shift(1): Decision made at time t is traded and earns returns at t+1
    strategy_returns = (exposure.shift(1).fillna(0.0) * asset_simple_returns) - costs
    return strategy_returns


def run_strategy_benchmark(
    forecasts_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    best_ml_name: str,
    save_fig: bool = True
) -> pd.DataFrame:
    """
    Backtest volatility targeting using Historical Vol, HAR, and Best ML model,
    comparing against unmanaged Buy-and-Hold portfolio and SPY benchmark.
    """
    test_dates = forecasts_df.index
    # Convert log returns back to simple returns: R = exp(r) - 1
    port_simple_ret = np.expm1(returns_df["PORTFOLIO"]).loc[test_dates]
    spy_simple_ret = np.expm1(returns_df["SPY"]).loc[test_dates]

    # Target volatility is set to the pre-test historical portfolio volatility
    pre_test_returns = returns_df["PORTFOLIO"].loc[:test_dates[0]].iloc[:-1]
    target_vol = float(np.sqrt(TRADING_DAYS_PER_YEAR * (pre_test_returns ** 2).mean()))
    print(f"[Backtest] Pre-test Target Volatility: {target_vol * 100:.2f}%")

    strategies = {
        "Buy & hold portfolio": port_simple_ret,
        "SPY Benchmark": spy_simple_ret,
        "Vol target: Historical vol": simulate_volatility_targeting(
            forecasts_df["Historical vol"], port_simple_ret, target_vol
        ),
        "Vol target: HAR": simulate_volatility_targeting(
            forecasts_df["HAR"], port_simple_ret, target_vol
        ),
        f"Vol target: {best_ml_name}": simulate_volatility_targeting(
            forecasts_df[best_ml_name], port_simple_ret, target_vol
        ),
    }

    # Generate performance table
    perf_table = pd.DataFrame({name: compute_performance_metrics(ret) for name, ret in strategies.items()}).T

    # Generate Comparative Visualizations
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # 1. Wealth progression
    for name, r in strategies.items():
        (1.0 + r).cumprod().plot(ax=axes[0], label=name)
    axes[0].set_title("Growth of $1 Across Strategies (Out-of-Sample Test Period)")
    axes[0].set_ylabel("Wealth ($)")
    axes[0].legend(fontsize=8)

    # 2. Realized Volatility Stabilization
    for name, r in strategies.items():
        (r.rolling(63).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0).plot(ax=axes[1], label=name)
    axes[1].axhline(target_vol * 100.0, color="black", linestyle=":", label=f"Target ({target_vol*100:.1f}%)")
    axes[1].set_title("Rolling 3-Month Realized Volatility (%): Flatter Line = Superior Risk Control")
    axes[1].set_ylabel("Annualized Volatility (%)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    if save_fig:
        fig.savefig(FIGURES_DIR / "backtest_volatility_targeting.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return perf_table
