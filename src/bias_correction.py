"""
Forecast Bias Correction Module
===============================
Implements a strictly causal, expanding-window bias correction to resolve
Jensen's inequality downward bias resulting from logarithmic target transformations.
"""

from typing import Union
import numpy as np
import pandas as pd

from src.config import HORIZON


def bias_correct(
    forecast: Union[pd.Series, pd.DataFrame],
    actual: pd.Series,
    horizon: int = HORIZON,
    min_history: int = 63
) -> Union[pd.Series, pd.DataFrame]:
    """
    Rescale volatility forecasts using past out-of-sample errors.

    MATHEMATICAL & FINANCIAL DERIVATION:
    1. Jensen's Inequality Bias:
       When a machine learning model optimizes E[ ln(RV) | X ], predicting via
       exp( E[ ln(RV) ] ) produces an estimate of the conditional MEDIAN (geometric mean),
       not the conditional mean:
           E[ RV | X ] >= exp( E[ ln(RV) | X ] )
       This creates a systematic downward bias (models predict ~1-2% too low on average).
    2. QLIKE Sensitivity:
       Because QLIKE penalizes under-predicting risk exponentially more than over-predicting,
       this mathematical artifact heavily degrades QLIKE scores.
    3. Optimal Scaling Factor:
       The scaling factor c that minimizes QLIKE is:
           c* = sqrt( mean( actual^2 / forecast^2 ) )
    4. Strict Causality:
       Because target outcomes take `horizon` days to realize, on day t we can ONLY
       observe forecast accuracy for predictions made on or before day t - horizon.
       We shift the ratio by `horizon` days so no unrevealed future outcomes are used.
       The initial `min_history` observations are left uncorrected until sufficient
       sample size is accumulated.

    Parameters
    ----------
    forecast : pd.Series or pd.DataFrame
        Raw out-of-sample volatility forecasts.
    actual : pd.Series
        Actual out-of-sample realized volatility target.
    horizon : int
        Forecast horizon in days (21 days).
    min_history : int
        Minimum historical days before applying correction (default 63 days ~ 3 months).

    Returns
    -------
    pd.Series or pd.DataFrame
        Bias-corrected volatility forecasts.
    """
    if isinstance(forecast, pd.DataFrame):
        corrected_df = pd.DataFrame(index=forecast.index)
        for col in forecast.columns:
            corrected_df[col] = bias_correct(forecast[col], actual, horizon=horizon, min_history=min_history)
        return corrected_df

    # Ratio of actual variance to forecast variance: (actual / forecast)^2
    ratio = (actual / forecast) ** 2

    # A forecast made on day t only reveals its outcome on day t + horizon.
    # Therefore, shift(horizon) gives the history of completed forecasts known on day t.
    known_historical_ratios = ratio.shift(horizon)

    # Expanding mean of past variance ratios
    c2 = known_historical_ratios.expanding(min_periods=min_history).mean()

    # Scale forecast by sqrt(c2). If insufficient history, scale factor is 1.0 (no change).
    scale_factor = np.sqrt(c2.fillna(1.0))
    return forecast * scale_factor
