"""
Walk-Forward Validation Engine
==============================
Implements an expanding-window time-series walk-forward cross-validation scheme
with a mandatory purging gap to prevent lookahead bias from overlapping multi-step targets.
"""

from typing import Callable, Generator, Tuple, Dict
import numpy as np
import pandas as pd

from src.config import (
    HORIZON,
    MIN_TRAIN,
    STEP,
    GAP,
    TRADING_DAYS_PER_YEAR,
)
from src.metrics import score


def compute_realized_volatility(returns: pd.Series, window: int = HORIZON) -> pd.Series:
    """
    Compute annualized realized volatility over the past `window` days.

    RV_t = sqrt( 252 * (1 / window) * sum_{k=0}^{window-1} r_{t-k}^2 )
    Note: De-meaning is omitted because daily equity mean returns are negligible (order of 10^-4)
    and de-meaning introduces small-sample estimation noise.
    """
    return np.sqrt(TRADING_DAYS_PER_YEAR * (returns ** 2).rolling(window).mean())


def compute_target_realized_volatility(
    portfolio_returns: pd.Series,
    horizon: int = HORIZON
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate the future realized volatility target aligned with current information day t.

    ALIGNMENT LOGIC:
    - On day t, past_rv covers days [t - horizon + 1 ... t] (already realized and observable).
    - On day t, target covers days [t + 1 ... t + horizon] (future unobservable risk to predict).
    - Shifting past_rv by -horizon aligns day t with its future outcome.

    Parameters
    ----------
    portfolio_returns : pd.Series
        Daily portfolio log returns.
    horizon : int
        Forecast horizon (21 trading days).

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        past_rv: Historical realized volatility up to day t.
        target: Future realized volatility over [t+1, ..., t+horizon].
    """
    past_rv = compute_realized_volatility(portfolio_returns, window=horizon)
    target = past_rv.shift(-horizon).rename("target")
    return past_rv, target


def walk_forward_splits(
    n_samples: int,
    min_train: int = MIN_TRAIN,
    step: int = STEP,
    gap: int = GAP
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Generate expanding-window train and test index arrays for walk-forward evaluation.

    PURGING GAP RATIONALE:
    Because target_t spans days [t+1 ... t+21], the target of the last training observation
    t_train contains returns from days up to t_train + 21. If test_start were simply
    t_train + 1, the model would be evaluated on returns that were already part of its
    training targets! Inserting a gap equal to the horizon (21 days) guarantees that
    no return in the test set has ever been seen in any training target.

    Parameters
    ----------
    n_samples : int
        Total number of valid historical observations.
    min_train : int
        Number of initial training days (~756 days or 3 years).
    step : int
        Re-training frequency in days (~21 days or 1 month).
    gap : int
        Purging buffer between training and test folds (21 days).

    Yields
    ------
    Tuple[np.ndarray, np.ndarray]
        train_indices: Array of integer positions for training.
        test_indices: Array of integer positions for out-of-sample evaluation.
    """
    test_start = min_train + gap
    while test_start < n_samples:
        train_end = test_start - gap
        train = np.arange(0, train_end)
        test = np.arange(test_start, min(test_start + step, n_samples))
        
        # Verify strict separation
        assert train[-1] + gap <= test[0], f"Data leakage detected! Train end {train[-1]} + gap > test start {test[0]}"
        yield train, test
        test_start += step


def walk_forward_predict(
    model_fn: Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: pd.Series,
    min_train: int = MIN_TRAIN,
    step: int = STEP,
    gap: int = GAP
) -> pd.Series:
    """
    Run an arbitrary model fitting function across all walk-forward folds.

    Parameters
    ----------
    model_fn : Callable
        Function with signature (X_train, y_train, X_test) -> np.ndarray of volatility forecasts.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target volatility series.

    Returns
    -------
    pd.Series
        Out-of-sample forecasts indexed by the out-of-sample dates.
    """
    predictions = []
    splits = walk_forward_splits(len(X), min_train=min_train, step=step, gap=gap)
    
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test = X.iloc[test_idx]

        # Call model prediction function
        pred = model_fn(X_train, y_train, X_test)
        pred_series = pd.Series(np.asarray(pred, dtype=float), index=X.index[test_idx])
        predictions.append(pred_series)

    return pd.concat(predictions)


def generate_results_table(
    forecasts_dict: Dict[str, pd.Series],
    actual: pd.Series
) -> pd.DataFrame:
    """
    Evaluate and summarize MAE, RMSE, and QLIKE for multiple candidate models.

    Parameters
    ----------
    forecasts_dict : Dict[str, pd.Series]
        Dictionary mapping model names to out-of-sample forecast Series.
    actual : pd.Series
        Actual out-of-sample realized volatility target Series.

    Returns
    -------
    pd.DataFrame
        Table sorted by QLIKE loss (ascending, lower is better).
    """
    table = {}
    for name, fc in forecasts_dict.items():
        aligned_actual = actual.loc[fc.index].values
        table[name] = score(aligned_actual, fc.values)

    df = pd.DataFrame(table).T
    return df.sort_values("QLIKE")
