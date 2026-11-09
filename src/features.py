"""
Feature Engineering and Data Leakage Audit Module
=================================================
Constructs 12 multi-scale financial features reflecting:
1. Multi-horizon realized volatility (HAR framework: daily, weekly, monthly, quarterly)
2. Exponentially Weighted Moving Average volatility (RiskMetrics standard, lambda = 0.94)
3. Downside semi-variance (capturing the asymmetric leverage effect)
4. Cumulative monthly returns
5. Implied volatility (VIX level, VIX momentum, and Volatility Risk Premium)
6. Cross-asset co-movement (rolling average pairwise stock correlation)
7. Abnormal trading volume pressure (liquidity and turnover shocks)

Also includes an automated strict leakage test verifying that all features on day t
strictly depend on information available at or before day t.
"""

from typing import Tuple, List
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    TICKERS,
    HORIZON,
    TRADING_DAYS_PER_YEAR,
)
from src.walk_forward import compute_realized_volatility, compute_target_realized_volatility
from src.eda import compute_avg_pairwise_corr


def build_features(returns: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the 12 candidate predictive features.

    FEATURE DICTIONARY & ECONOMIC RATIONALE:
    ---------------------------------------
    - rv_1: sqrt(252) * |r_t|
      Daily volatility proxy. Captures instantaneous market shocks.
    - rv_5: 5-day realized volatility.
      Captures weekly persistence and clustering.
    - rv_21: 21-day realized volatility.
      Captures monthly memory.
    - rv_63: 63-day realized volatility.
      Captures quarterly macro volatility trend (HAR multi-component framework).
    - ewma_vol: Exponentially Weighted Moving Average volatility (lambda = 0.94).
      Places higher weights on recent returns, reacting rapidly to sudden regime shifts.
    - down_vol_21: Realized downside semi-volatility from negative daily returns only.
      Leverage effect (Black, 1976): equity volatility spikes much harder during market drops.
    - ret_21: 21-day cumulative log return.
      Reflects medium-term momentum and trend direction.
    - vix: CBOE Volatility Index.
      Market-implied 30-day forward risk-neutral volatility expectations.
    - vix_change_5: 5-day log difference in VIX.
      Measures the velocity of rising fear and sudden liquidity stress.
    - vix_minus_rv: (VIX / 100) - rv_21.
      Proxy for the Volatility Risk Premium (VRP). Investors pay an insurance premium,
      causing implied volatility to typically trade higher than realized volatility.
    - avg_corr_63: 63-day rolling average pairwise stock correlation.
      Measures diversification breakdown. Correlations rise toward 1 during panic.
    - volume_ratio: 5-day smoothed average log volume ratio vs 63-day mean volume.
      Abnormal trading volume surges indicate portfolio rebalancing and market nervousness.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log returns including stock columns, PORTFOLIO, SPY, and VIX.
    volume : pd.DataFrame
        Daily trading volume for stock tickers.

    Returns
    -------
    pd.DataFrame
        Matrix of engineered features.
    """
    r = returns["PORTFOLIO"]
    vix = returns["VIX"]
    features_df = pd.DataFrame(index=returns.index)

    # 1. Multi-scale Realized Volatility
    features_df["rv_1"] = np.sqrt(TRADING_DAYS_PER_YEAR) * r.abs()
    features_df["rv_5"] = compute_realized_volatility(r, window=5)
    features_df["rv_21"] = compute_realized_volatility(r, window=21)
    features_df["rv_63"] = compute_realized_volatility(r, window=63)

    # 2. EWMA Volatility (RiskMetrics standard: lambda = 0.94 -> alpha = 1 - 0.94 = 0.06)
    ewma_variance = (r ** 2).ewm(alpha=1.0 - 0.94, adjust=False).mean()
    features_df["ewma_vol"] = np.sqrt(TRADING_DAYS_PER_YEAR * ewma_variance)

    # 3. Asymmetric Downside Volatility (Leverage Effect)
    downside_returns = np.minimum(r, 0.0)
    features_df["down_vol_21"] = np.sqrt(TRADING_DAYS_PER_YEAR * (downside_returns ** 2).rolling(21).mean())

    # 4. Past 1-Month Trend
    features_df["ret_21"] = r.rolling(21).sum()

    # 5. Implied Volatility & Volatility Risk Premium
    features_df["vix"] = vix
    features_df["vix_change_5"] = np.log(vix / vix.shift(5))
    features_df["vix_minus_rv"] = (vix / 100.0) - features_df["rv_21"]

    # 6. Co-movement / Correlation Breakdown
    features_df["avg_corr_63"] = compute_avg_pairwise_corr(returns[TICKERS], window=63)

    # 7. Volume Activity Shocks
    # Volume relative to its 63-day baseline across all portfolio stocks
    vol_ratio = np.log(volume[TICKERS] / volume[TICKERS].rolling(63).mean())
    clean_vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan).mean(axis=1)
    features_df["volume_ratio"] = clean_vol_ratio.rolling(5).mean()

    return features_df


def audit_data_leakage(
    returns: pd.DataFrame,
    volume: pd.DataFrame,
    features: pd.DataFrame,
    test_indices: List[int] = (300, 1000, -50)
) -> None:
    """
    Formally audit features for future lookahead bias (data leakage).

    METHODOLOGY:
    Truncates the raw inputs at selected historical cutoff dates and recalculates
    all features strictly using data <= cutoff. The resulting feature vector must be
    numerically identical (np.allclose) to the feature values computed on the full dataset.
    """
    valid_dates = features.dropna().index
    for idx in test_indices:
        cutoff = valid_dates[idx]
        f_truncated = build_features(returns.loc[:cutoff], volume.loc[:cutoff]).loc[cutoff]
        f_full = features.loc[cutoff]

        diff_found = not np.allclose(f_truncated.values, f_full.values, equal_nan=True)
        if diff_found:
            raise ValueError(f"CRITICAL ERROR: Data leakage detected at cutoff date {cutoff.date()}!")

        print(f"[Leakage Audit] PASSED: No future lookahead bias on {cutoff.date()}.")


def prepare_feature_dataset(
    returns: pd.DataFrame,
    volume: pd.DataFrame,
    save: bool = True
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Build features, compute future target, perform leakage audit, drop missing rows,
    and optionally save features.csv.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.DataFrame]
        X: Feature matrix.
        y: Target volatility series (21-day forward realized volatility).
        data: Combined dataframe (features + target).
    """
    features = build_features(returns, volume)
    _, target = compute_target_realized_volatility(returns["PORTFOLIO"], horizon=HORIZON)

    # Strict audit before joining with forward target
    audit_data_leakage(returns, volume, features)

    # Merge features and future target
    data = features.join(target).dropna()
    X = data.drop(columns="target")
    y = data["target"]

    if save:
        out_path = DATA_DIR / "features.csv"
        data.to_csv(out_path)
        print(f"[Features] Saved {len(data)} aligned rows and {len(X.columns)} features to {out_path}.")

    return X, y, data


if __name__ == "__main__":
    from src.data_loader import load_raw_data, prepare_returns_dataset
    prices, volume = load_raw_data()
    returns = prepare_returns_dataset(prices)
    X, y, data = prepare_feature_dataset(returns, volume)
    print("\nFeature matrix summary:")
    print(X.describe().T[["mean", "std", "min", "max"]])
