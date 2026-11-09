"""
Predictive Volatility Models Module
===================================
Implements econometrics and machine learning models under a standardized signature:
    model_fn(X_train, y_train, X_test) -> np.ndarray (forecasts)

Models include:
1. No-learning Baselines:
   - Historical Volatility (21-day trailing realized volatility)
   - EWMA (RiskMetrics exponential decay with lambda = 0.94)
2. Econometric Benchmarks:
   - HAR (Heterogeneous Autoregressive model of Corsi, 2009)
   - GARCH(1,1) with Student-t innovations (Bollerslev, 1986)
3. Machine Learning Models:
   - Ridge Regression with in-fold StandardScaler
   - Random Forest Regressor
   - XGBoost Gradient Boosted Trees

MODELING CONVENTIONS:
All learning models are trained on log(target) and convert predictions back via exp(y_hat).
This enforces strictly positive volatility forecasts and linearizes exponential variance dynamics.
"""

from typing import Dict, Callable
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from arch import arch_model

from src.config import (
    VOL_COLS,
    SEED,
    HORIZON,
    MIN_TRAIN,
    STEP,
    GAP,
    TRADING_DAYS_PER_YEAR,
)
from src.walk_forward import walk_forward_splits


def to_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """
    Log-transform skewed volatility features.
    Values are clipped at 1e-3 to prevent log(0) numerical singularities.
    """
    X_trans = X.copy()
    X_trans[VOL_COLS] = np.log(X_trans[VOL_COLS].clip(lower=1e-3))
    return X_trans


# -----------------------------------------------------------------------------
# 1. No-Learning Baselines
# -----------------------------------------------------------------------------
def historical_vol(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    Random walk / persistence baseline:
    Assumes next month's volatility equals last month's realized volatility (rv_21).
    """
    return X_test["rv_21"].values


def ewma(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    RiskMetrics EWMA baseline:
    Forecast equals the latest exponentially weighted volatility (ewma_vol).
    """
    return X_test["ewma_vol"].values


# -----------------------------------------------------------------------------
# 2. Econometric Learning Models
# -----------------------------------------------------------------------------
def har(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    Heterogeneous Autoregressive (HAR) model of Realized Volatility (Corsi, 2009).

    ECONOMETRIC SPECIFICATION:
    ln(RV_{t+1:t+21}) = beta_0 + beta_d * ln(RV_t^(1d)) + beta_w * ln(RV_t^(5d)) + beta_m * ln(RV_t^(21d)) + epsilon

    Captures market participants with differing time horizons (intraday traders,
    portfolio managers, and long-term institutional investors).
    """
    har_cols = ["rv_1", "rv_5", "rv_21"]
    X_tr = to_inputs(X_train)[har_cols]
    X_te = to_inputs(X_test)[har_cols]
    y_tr_log = np.log(y_train)

    model = LinearRegression().fit(X_tr, y_tr_log)
    pred_log = model.predict(X_te)
    return np.exp(pred_log)


def ridge_regression(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    L2-regularized Ridge regression using all 12 candidate features.

    LEAKAGE PREVENTION:
    StandardScaler is fitted strictly on X_train inside a Scikit-Learn pipeline.
    Test features are transformed using only the training mean and standard deviation.
    """
    X_tr = to_inputs(X_train)
    X_te = to_inputs(X_test)
    y_tr_log = np.log(y_train)

    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED))
    pipeline.fit(X_tr, y_tr_log)
    pred_log = pipeline.predict(X_te)
    return np.exp(pred_log)


# -----------------------------------------------------------------------------
# 3. Non-Linear Machine Learning Models
# -----------------------------------------------------------------------------
def random_forest(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    Random Forest ensemble regressor.
    Uses shallow trees (min_samples_leaf=20) and feature subsampling (max_features=0.5)
    to combat overfitting in noisy financial time series.
    """
    X_tr = to_inputs(X_train)
    X_te = to_inputs(X_test)
    y_tr_log = np.log(y_train)

    rf = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        max_features=0.5,
        n_jobs=-1,
        random_state=SEED
    )
    rf.fit(X_tr, y_tr_log)
    pred_log = rf.predict(X_te)
    return np.exp(pred_log)


def xgboost_model(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """
    XGBoost gradient boosted decision trees.
    Employs conservative shrinkage (learning_rate=0.03, max_depth=3) and column/row
    subsampling to prevent memorization of transient market regimes.
    """
    X_tr = to_inputs(X_train)
    X_te = to_inputs(X_test)
    y_tr_log = np.log(y_train)

    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1
    )
    xgb.fit(X_tr, y_tr_log)
    pred_log = xgb.predict(X_te)
    return np.exp(pred_log)


# Standard dictionary mapping of primary models
MODELS_REGISTRY: Dict[str, Callable] = {
    "Historical vol": historical_vol,
    "EWMA": ewma,
    "HAR": har,
    "Ridge (all features)": ridge_regression,
    "Random Forest": random_forest,
    "XGBoost": xgboost_model,
}


# -----------------------------------------------------------------------------
# 4. GARCH(1,1) Walk-Forward Runner
# -----------------------------------------------------------------------------
def run_garch_walk_forward(
    returns: pd.DataFrame,
    feature_dates: pd.DatetimeIndex,
    horizon: int = HORIZON,
    min_train: int = MIN_TRAIN,
    step: int = STEP,
    gap: int = GAP
) -> pd.Series:
    """
    Fit a classic Bollerslev (1986) GARCH(1,1) model with Student-t distribution
    under the identical walk-forward retraining schedule.

    MATHEMATICAL SPECIFICATION:
    r_t = mu + epsilon_t,  epsilon_t = sigma_t * z_t,  z_t ~ t_nu(0, 1)
    sigma_t^2 = omega + alpha * epsilon_{t-1}^2 + beta * sigma_{t-1}^2

    Multi-step variance forecasting:
    Analytically projects daily variance over t+1 ... t+horizon, sums the projected
    variances, and annualizes to produce a 21-day volatility forecast.
    """
    # Arch library performs numerical optimization best on returns in percent (% units)
    r_pct = returns["PORTFOLIO"] * 100.0
    garch_preds = []

    splits = walk_forward_splits(len(feature_dates), min_train=min_train, step=step, gap=gap)
    for train_idx, test_idx in splits:
        train_end_date = feature_dates[train_idx[-1]]
        test_days = feature_dates[test_idx]

        # Fit GARCH(1,1) strictly on training data
        model = arch_model(r_pct, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
        fit_res = model.fit(last_obs=train_end_date, disp="off")

        # Multi-step variance forecast across horizon
        fc = fit_res.forecast(horizon=horizon, start=test_days[0], reindex=False)
        # Sum predicted daily variances over the next 21 trading days (in %^2)
        var_21 = fc.variance.loc[test_days].sum(axis=1)
        # Annualized volatility as a decimal fraction: sqrt( sum_var / 21 * 252 ) / 100
        ann_vol_forecast = np.sqrt(var_21 / horizon * TRADING_DAYS_PER_YEAR) / 100.0
        garch_preds.append(ann_vol_forecast)

    garch_series = pd.concat(garch_preds)
    garch_series.name = "GARCH(1,1)"
    return garch_series
