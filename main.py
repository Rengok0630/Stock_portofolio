"""
Main Pipeline Runner
====================
End-to-end execution script for the 21-Day Portfolio Volatility Forecasting project.

Usage:
    python main.py             # Runs the entire end-to-end pipeline
    python main.py --phase 1   # Phase 1: Data download, cleaning, portfolio setup
    python main.py --phase 2   # Phase 2: Exploratory Data Analysis & stylized facts
    python main.py --phase 3   # Phase 3: Walk-forward validation & baseline testing
    python main.py --phase 4   # Phase 4 & 5: Feature engineering & model training
    python main.py --phase 5   # Phase 6, 7 & 8: Deep-dive analysis & strategy backtest
"""

import argparse
import sys
import time
import warnings
from typing import Tuple, Optional
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    TICKERS,
    HORIZON,
    MIN_TRAIN,
    STEP,
    GAP,
    FORCE_REFRESH,
)

# phase 1
from src.data_loader import load_raw_data, prepare_returns_dataset
# phase 2
from src.eda import generate_all_eda_plots, run_stationarity_tests, compute_rolling_volatility
# phase 3
from src.walk_forward import (
    compute_target_realized_volatility,
    walk_forward_predict,
    generate_results_table,
)
# phase 4-5
from src.features import prepare_feature_dataset
from src.models import (
    MODELS_REGISTRY,
    historical_vol, # phase 3
    run_garch_walk_forward, # phase 6+
)
from src.neural import walk_forward_predict_rnn, DISPLAY_NAMES
# phase 6+
from src.metrics import score, qlike_daily, dm_table
from src.bias_correction import bias_correct
from src.analysis import (
    analyze_volatility_regimes,
    analyze_yearly_stability,
    analyze_forecast_bias,
    analyze_feature_importance,
    generate_headline_forecast_plot,
)
from src.backtest import run_strategy_benchmark


def run_phase_1(force_refresh: bool = False) -> pd.DataFrame:
    """Phase 1: Download raw data, clean quotes, calculate returns, build portfolio."""
    print("\n=======================================================")
    print(" [Phase 1] Data Setup & Monthly-Rebalanced Portfolio")
    print("=======================================================")
    prices, volume = load_raw_data(force_refresh=force_refresh)
    returns = prepare_returns_dataset(prices, save=True)
    print(f"Data period: {returns.index.min().date()} to {returns.index.max().date()} ({len(returns)} trading days)")
    return returns


def run_phase_2(returns: pd.DataFrame = None) -> None:
    """Phase 2: Exploratory Data Analysis, stylised financial facts, and ADF tests."""
    print("\n=======================================================")
    print(" [Phase 2] Exploratory Data Analysis & Risk Diagnostics")
    print("=======================================================")
    if returns is None:
        prices, _ = load_raw_data()
        returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    else:
        prices = pd.read_csv(DATA_DIR / "prices.csv", index_col=0, parse_dates=True)

    print("Generating diagnostic charts (saved to figures/)...")
    generate_all_eda_plots(returns, prices, save=True)

    rolling_vol = compute_rolling_volatility(returns[["PORTFOLIO"]])["PORTFOLIO"]
    adf_results = run_stationarity_tests(prices, returns, rolling_vol)
    print("\nStationarity (ADF Unit Root Test) Results:")
    print(adf_results.to_string(index=False))


def run_phase_3() -> None:
    """Phase 3: Validation engine verification with no-learning baselines."""
    print("\n=======================================================")
    print(" [Phase 3] Evaluation Plan & Walk-Forward Baselines")
    print("=======================================================")
    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    port = returns["PORTFOLIO"]
    past_rv, target = compute_target_realized_volatility(port, horizon=HORIZON)

    # Clean aligned dataset for baseline testing
    baseline_data = pd.DataFrame({"rv_21": past_rv, "target": target}).dropna()
    X = baseline_data[["rv_21"]]
    y = baseline_data["target"]

    print(f"Valid aligned samples: {len(baseline_data)}")
    print(f"Running Historical Vol baseline through walk-forward splits...")

    fc_hist = walk_forward_predict(historical_vol, X, y, min_train=MIN_TRAIN, step=STEP, gap=GAP)
    
    baseline_results = generate_results_table({"Historical Vol (21d)": fc_hist}, y)
    print("\nBaseline Results:")
    print(baseline_results.round(4).to_string())

    baseline_data.to_csv(DATA_DIR / "target.csv")
    pd.DataFrame({"Historical vol": fc_hist}).to_csv(DATA_DIR / "forecasts_baseline.csv")
    print(f"Saved target.csv and forecasts_baseline.csv to {DATA_DIR}.")


def run_phase_4_5() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Phase 4 & 5: Feature engineering, leakage testing, and model fitting."""
    print("\n=======================================================")
    print(" [Phases 4 & 5] Feature Engineering & Model Evaluation")
    print("=======================================================")
    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    volume = pd.read_csv(DATA_DIR / "volume.csv", index_col=0, parse_dates=True)
    volume = volume.reindex(returns.index)

    # 1. Feature Engineering & Strict Leakage Audit
    X, y, data = prepare_feature_dataset(returns, volume, save=True)

    # 2. Walk-Forward Evaluation of all Models
    forecasts = {}
    print(f"\nEvaluating {len(MODELS_REGISTRY)} models across walk-forward folds...")
    for name, model_fn in MODELS_REGISTRY.items():
        t0 = time.time()
        fc = walk_forward_predict(model_fn, X, y, min_train=MIN_TRAIN, step=STEP, gap=GAP)
        forecasts[name] = fc
        print(f"  -> {name:22s} completed in {time.time() - t0:5.1f}s")

    # Recurrent sequence models: need the full feature history, so they use their own runner
    for cell in ["rnn", "gru", "lstm"]:
        name = DISPLAY_NAMES[cell]
        t0 = time.time()
        forecasts[name] = walk_forward_predict_rnn(X, y, cell, min_train=MIN_TRAIN, step=STEP, gap=GAP)
        print(f"  -> {name:22s} completed in {time.time() - t0:5.1f}s")

    forecasts_df = pd.DataFrame(forecasts)
    actual = y.loc[forecasts_df.index]

    # Compute raw results
    raw_results = generate_results_table(forecasts, actual)
    hist_base = raw_results.loc["Historical vol"]
    raw_results["QLIKE vs hist (%)"] = (1.0 - raw_results["QLIKE"] / hist_base["QLIKE"]) * 100.0
    raw_results["MAE vs hist (%)"] = (1.0 - raw_results["MAE"] / hist_base["MAE"]) * 100.0

    print("\n--- Out-of-Sample Results (Raw / Uncorrected) ---")
    print(raw_results.round(4).to_string())

    forecasts_df.to_csv(DATA_DIR / "forecasts_all.csv")
    raw_results.to_csv(DATA_DIR / "results.csv")
    print(f"Saved forecasts_all.csv and results.csv to {DATA_DIR}.")

    # Feature Importance
    print("\nExtracting feature importance for tree models...")
    importance_df = analyze_feature_importance(X, y, save_fig=True)
    print(importance_df.sort_values("XGBoost", ascending=False).round(3).to_string())

    return forecasts_df, X, y


def run_phase_6_7_8(
    forecasts_df: pd.DataFrame = None,
    X: pd.DataFrame = None,
    y: pd.Series = None
) -> None:
    """Phase 6, 7 & 8: Regime analysis, GARCH(1,1), bias correction, backtest, and report."""
    print("\n=======================================================")
    print(" [Phases 6, 7 & 8] Analysis, Extensions & Backtesting")
    print("=======================================================")
    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    if forecasts_df is None:
        data = pd.read_csv(DATA_DIR / "features.csv", index_col=0, parse_dates=True)
        forecasts_df = pd.read_csv(DATA_DIR / "forecasts_all.csv", index_col=0, parse_dates=True)
        actual = data["target"].loc[forecasts_df.index]
        vix_series = data["vix"].loc[forecasts_df.index]
        X = data.drop(columns="target")
        y = data["target"]
    else:
        actual = y.loc[forecasts_df.index]
        vix_series = X["vix"].loc[forecasts_df.index]

    # 1. Bias Correction (Jensen's inequality adjustment)
    print("\nApplying causal expanding-window bias correction...")
    corrected_df = bias_correct(forecasts_df, actual, horizon=HORIZON, min_history=63)

    # 2. Add GARCH(1,1) Benchmark
    print("Fitting GARCH(1,1) walk-forward benchmark...")
    t0 = time.time()
    garch_fc = run_garch_walk_forward(returns, X.index, horizon=HORIZON, min_train=MIN_TRAIN, step=STEP, gap=GAP)
    garch_fc = garch_fc.reindex(forecasts_df.index)
    forecasts_df["GARCH(1,1)"] = garch_fc
    corrected_df["GARCH(1,1)"] = bias_correct(garch_fc, actual, horizon=HORIZON, min_history=63)
    print(f"GARCH(1,1) completed in {time.time() - t0:5.1f}s.")

    # 3. Final Model Ranking
    final_results = generate_results_table(
        {m: corrected_df[m] for m in corrected_df.columns}, actual
    )
    print("\n=======================================================")
    print(" FINAL OUT-OF-SAMPLE RESULTS (BIAS-CORRECTED)")
    print("=======================================================")
    print(final_results.round(4).to_string())

    # 4. Diebold-Mariano Statistical Significance against HAR
    losses_df = pd.DataFrame({m: qlike_daily(actual.values, corrected_df[m].values) for m in corrected_df.columns}, index=actual.index)
    dm_summary = dm_table(losses_df, benchmark="HAR", lags=HORIZON)
    print("\nDiebold-Mariano Tests vs HAR (with Newey-West 21-lag correction):")
    print(dm_summary.to_string())

    # 5. Volatility Regime Analysis & Yearly Stability
    analyze_volatility_regimes(losses_df, vix_series, save_fig=True)
    analyze_yearly_stability(losses_df, save_fig=True)
    bias_diag = analyze_forecast_bias(forecasts_df, actual)
    print("\nForecast Bias Analysis (Under-prediction %):")
    print(bias_diag.to_string())

    # 6. Best ML Model Selection & Flagship Chart
    ml_models = [m for m in ["Random Forest", "XGBoost", "Ridge (all features)", "RNN", "GRU", "LSTM"] if m in corrected_df.columns]
    best_ml = final_results.loc[ml_models]["QLIKE"].idxmin()
    print(f"\nTop Performing Machine Learning Model: {best_ml}")
    generate_headline_forecast_plot(actual, corrected_df, best_ml_name=best_ml, save_fig=True)

    # 7. Volatility Targeting Strategy Backtest
    print("\nSimulating Volatility Targeting Economic Overlay...")
    backtest_results = run_strategy_benchmark(corrected_df, returns, best_ml_name=best_ml, save_fig=True)
    print("\n--- Strategy Performance & Risk Stabilization ---")
    print(backtest_results.round(2).to_string())
    print("\nAll analyses complete. Figures saved in figures/.")


def main():
    parser = argparse.ArgumentParser(description="21-Day Portfolio Volatility Forecasting Pipeline")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        help="Specify phase to execute: 1, 2, 3, 4, 5, or all (default: all)"
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force fresh download of stock data from Yahoo Finance"
    )
    args = parser.parse_args()

    t_start = time.time()

    if args.phase in ["1", "all"]:
        returns = run_phase_1(force_refresh=args.force_refresh)
    else:
        returns = None

    if args.phase in ["2", "all"]:
        run_phase_2(returns)

    if args.phase in ["3", "all"]:
        run_phase_3()

    if args.phase in ["4", "all"]:
        forecasts_df, X, y = run_phase_4_5()
    else:
        forecasts_df, X, y = None, None, None

    if args.phase in ["5", "all"]:
        run_phase_6_7_8(forecasts_df, X, y)

    total_time = time.time() - t_start
    print(f"\nPipeline successfully finished in {total_time:.1f}s.")


if __name__ == "__main__":
    main()
