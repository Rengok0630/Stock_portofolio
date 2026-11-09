"""
Model Performance Diagnostics and Regime Analysis Module
========================================================
Implements deep-dive diagnostic tools to analyze where and why volatility models succeed:
1. Regime-conditioned breakdown (Calm vs Normal vs Turbulent market states via VIX terciles)
2. Year-by-year stability and consistency analysis
3. Forecast bias and directional under-prediction diagnostics
4. Feature importance extraction for tree-based models (Random Forest, XGBoost)
5. Headline visualization export for README and GitHub presentation
"""

from typing import Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.config import (
    FIGURES_DIR,
    SEED,
    VOL_COLS,
)
from src.metrics import qlike_daily
from src.models import to_inputs


def analyze_volatility_regimes(
    losses_df: pd.DataFrame,
    vix_series: pd.Series,
    save_fig: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate model QLIKE performance partitioned by market volatility regime.

    REGIME PARTITIONING:
    Test days are partitioned into terciles based on the prevailing VIX level
    at the time the forecast was issued:
    - Calm (Low VIX)
    - Normal (Medium VIX)
    - Turbulent (High VIX)

    FINANCIAL INSIGHT:
    Models that only excel in calm regimes offer limited practical value.
    The primary test of an institutional risk model is accuracy in the turbulent regime,
    which accounts for the vast majority of cumulative hedging and drawdown losses.
    """
    aligned_vix = vix_series.loc[losses_df.index]
    regime = pd.qcut(aligned_vix, 3, labels=["Calm (Low VIX)", "Normal", "Turbulent (High VIX)"])

    by_regime = losses_df.groupby(regime, observed=False).mean().T
    
    # Relative QLIKE against HAR benchmark (values < 1.0 denote outperformance)
    relative_to_har = by_regime.div(by_regime.loc["HAR"], axis=1)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(relative_to_har, annot=True, fmt=".2f", cmap="RdYlGn_r", center=1.0, ax=ax)
    ax.set_title("QLIKE Relative to HAR by VIX Regime (< 1.0 = Superior to HAR)")
    if save_fig:
        fig.savefig(FIGURES_DIR / "analysis_regimes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return by_regime, relative_to_har


def analyze_yearly_stability(
    losses_df: pd.DataFrame,
    save_fig: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Analyze model consistency across individual calendar years.
    Identifies whether the overall winner was consistently superior or merely lucky
    during a single outlier event.
    """
    yearly_loss = losses_df.groupby(losses_df.index.year).mean()
    best_per_year = yearly_loss.idxmin(axis=1)

    # Relative to HAR
    relative_to_har = yearly_loss.div(yearly_loss["HAR"], axis=0).T

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(relative_to_har, annot=True, fmt=".2f", cmap="RdYlGn_r", center=1.0, ax=ax)
    ax.set_title("Year-by-Year QLIKE Relative to HAR (< 1.0 = Outperformed HAR)")
    ax.set_xlabel("Year")
    if save_fig:
        fig.savefig(FIGURES_DIR / "analysis_yearly_stability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return yearly_loss, best_per_year


def analyze_forecast_bias(
    forecasts_df: pd.DataFrame,
    actual_series: pd.Series
) -> pd.DataFrame:
    """
    Diagnose systematic under-prediction and over-prediction tendencies.

    Returns:
    - Average Forecast (%)
    - Average Actual (%)
    - Share of Days Too Low (%): Percentage of days where forecast < actual.
      Values significantly > 50% indicate systematic downward bias.
    """
    bias_df = pd.DataFrame({
        "Average Forecast (%)": forecasts_df.mean() * 100.0,
        "Average Actual (%)": actual_series.mean() * 100.0,
        "Days Under-Predicting (%)": (forecasts_df.lt(actual_series, axis=0)).mean() * 100.0
    }).round(2)
    return bias_df


def analyze_feature_importance(
    X: pd.DataFrame,
    y: pd.Series,
    save_fig: bool = True
) -> pd.DataFrame:
    """
    Fit Random Forest and XGBoost on the full sample (for post-hoc explainability only)
    and extract Gini/split feature importance scores.
    """
    X_trans = to_inputs(X)
    y_log = np.log(y)

    rf = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=SEED
    ).fit(X_trans, y_log)

    xgb = XGBRegressor(
        n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1
    ).fit(X_trans, y_log)

    importance_df = pd.DataFrame({
        "Random Forest": rf.feature_importances_,
        "XGBoost": xgb.feature_importances_
    }, index=X.columns)

    fig, ax = plt.subplots(figsize=(9, 6))
    importance_df.sort_values("XGBoost").plot(kind="barh", ax=ax)
    ax.set_title("Feature Importance in Tree-Based Volatility Models")
    ax.set_xlabel("Normalized Relative Importance")
    if save_fig:
        fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return importance_df


def generate_headline_forecast_plot(
    actual: pd.Series,
    corrected_forecasts: pd.DataFrame,
    best_ml_name: str,
    save_fig: bool = True
) -> None:
    """
    Generate the flagship publication chart comparing out-of-sample forecasts
    of HAR and the Best ML model against actual realized volatility.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    (actual * 100.0).plot(ax=ax, color="black", linewidth=1.75, label="Actual (Next 21 Days Realized Vol)")
    (corrected_forecasts["Historical vol"] * 100.0).plot(ax=ax, color="tab:gray", alpha=0.5, label="Historical Trailing Vol")
    (corrected_forecasts["HAR"] * 100.0).plot(ax=ax, color="tab:blue", alpha=0.85, label="HAR Benchmark")
    (corrected_forecasts[best_ml_name] * 100.0).plot(ax=ax, color="tab:red", alpha=0.85, label=f"Best ML ({best_ml_name})")
    
    ax.set_title("21-Day Portfolio Volatility Forecasting: Out-of-Sample Predictions vs Realized Risk")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right")
    plt.tight_layout()

    if save_fig:
        out_path = FIGURES_DIR / "forecast_vs_actual.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[Analysis] Headline figure saved to {out_path}.")
    plt.close(fig)
