"""
Evaluation Metrics and Statistical Testing Module
=================================================
Implements standard and asymmetric risk loss functions:
1. Mean Absolute Error (MAE): Linear penalty in volatility points
2. Root Mean Squared Error (RMSE): Quadratic penalty
3. Quasi-Likelihood (QLIKE): The standard asymmetric volatility loss function
4. Diebold-Mariano (DM) Test with Newey-West autocorrelation correction for overlapping horizons
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import HORIZON


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Mean Absolute Error (in annualized volatility points).
    MAE = mean( |sigma - sigma_hat| )
    """
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Root Mean Squared Error.
    RMSE = sqrt( mean( (sigma - sigma_hat)^2 ) )
    """
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def qlike_daily(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    Calculate Quasi-Likelihood (QLIKE) loss for each observation independently.

    MATHEMATICAL FORMULATION:
    Let actual variance sigma^2 = actual^2, and forecast variance h = forecast^2.
    QLIKE(sigma^2, h) = (sigma^2 / h) - ln(sigma^2 / h) - 1.

    FINANCIAL PROPERTIES:
    1. Robustness: Patton (2011) proved that QLIKE is homogeneous of degree 0
       and strictly robust to noise in proxy realized variance.
    2. Asymmetry: Under-predicting risk (h < sigma^2) triggers a severe penalty
       because (sigma^2 / h) explodes, reflecting the asymmetric catastrophic cost
       of under-hedging or underestimating margin requirements prior to a crash.
    """
    ratio = (actual ** 2) / (forecast ** 2)
    return ratio - np.log(ratio) - 1.0


def qlike(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean QLIKE loss across all observations."""
    return float(np.mean(qlike_daily(actual, forecast)))


def score(actual: np.ndarray, forecast: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE, RMSE, and QLIKE for a pair of actual and forecast volatility vectors.
    """
    return {
        "MAE": mae(actual, forecast),
        "RMSE": rmse(actual, forecast),
        "QLIKE": qlike(actual, forecast),
    }


def diebold_mariano(
    loss_a: pd.Series,
    loss_b: pd.Series,
    lags: int = HORIZON
) -> Tuple[float, float]:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy with Newey-West correction.

    HYPOTHESIS:
    - H0: Models A and B have equal expected loss: E[ d_t ] = 0, where d_t = loss_A,t - loss_B,t
    - H1: One model is significantly more accurate: E[ d_t ] != 0

    CRITICAL CORRECTION (Newey-West):
    Because forecasts predict a 21-day overlapping future, consecutive daily forecast
    errors are autocorrelated up to lag 20 (moving average MA(20) error structure).
    Failing to correct the variance of d_t would artificially inflate the test statistic
    and falsely reject H0 (type I error). The Bartlett kernel down-weights higher lags.

    Parameters
    ----------
    loss_a : pd.Series
        Daily loss series of candidate model A.
    loss_b : pd.Series
        Daily loss series of benchmark model B.
    lags : int
        Number of autocorrelation lags to correct for (equal to forecast horizon, 21).

    Returns
    -------
    Tuple[float, float]
        stat : Diebold-Mariano test statistic (standard normal z-score).
               Negative means Model A has lower loss (superior accuracy).
        p_value : Two-sided p-value.
    """
    # Align and drop missing observations
    d = (loss_a - loss_b).dropna().values
    n = len(d)
    if n == 0:
        return 0.0, 1.0

    mean_d = np.mean(d)
    d_centered = d - mean_d

    # Sample variance (lag 0)
    lrv = np.sum(d_centered ** 2) / n

    # Autocovariances up to lag 'lags' with Bartlett kernel weights w_k = 1 - k / (lags + 1)
    for k in range(1, lags + 1):
        weight = 1.0 - (k / (lags + 1.0))
        autocov = np.sum(d_centered[k:] * d_centered[:-k]) / n
        lrv += 2.0 * weight * autocov

    # Avoid negative or zero variance due to numerical precision
    lrv = max(lrv, 1e-12)

    # Standardized DM statistic and two-tailed p-value
    stat = float(mean_d / np.sqrt(lrv / n))
    p_value = float(2.0 * (1.0 - norm.cdf(abs(stat))))

    return stat, p_value


def dm_table(losses_df: pd.DataFrame, benchmark: str = "HAR", lags: int = HORIZON) -> pd.DataFrame:
    """
    Generate a formatted summary table of Diebold-Mariano tests against a chosen benchmark.
    """
    rows = []
    for model_name in losses_df.columns:
        if model_name == benchmark:
            continue
        stat, p_val = diebold_mariano(losses_df[model_name], losses_df[benchmark], lags=lags)
        verdict = ("Superior to " if stat < 0 else "Inferior to ") + benchmark
        sig = " (Statistically Significant)" if p_val < 0.05 else " (Not Significant)"
        rows.append({
            "Candidate Model": model_name,
            "Benchmark": benchmark,
            "DM Statistic": round(stat, 2),
            "p-value": round(p_val, 4),
            "Verdict": verdict + sig
        })
    return pd.DataFrame(rows).set_index("Candidate Model")
