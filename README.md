# 21-Day Portfolio Volatility Forecasting: Machine Learning vs. Econometric Benchmarks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: Scikit-Learn | XGBoost | ARCH](https://img.shields.io/badge/Frameworks-Scikit--Learn%20%7C%20XGBoost%20%7C%20ARCH-orange.svg)](#models-evaluated)
[![Validation: Walk-Forward with Purging Gap](https://img.shields.io/badge/Validation-Walk--Forward%20(Purged)-green.svg)](#validation-strategy)

An end-to-end quantitative finance and machine learning framework for forecasting **21-day forward realized volatility** of an equal-weight equity portfolio. The project compares traditional econometric benchmarks against machine learning architectures under strict walk-forward cross-validation, asymmetric loss metrics (**QLIKE**), statistical hypothesis testing (**Diebold-Mariano**), and an economic **volatility-targeting overlay backtest**.

---

## 📌 Research Question

> **Can non-linear machine learning models (Random Forest, XGBoost) and regularized linear models (Ridge) forecast 21-day-ahead realized portfolio volatility more accurately than classic econometrics (Historical, RiskMetrics EWMA, Corsi's HAR, and Bollerslev's GARCH), as evaluated by QLIKE and MAE under walk-forward validation with purging?**

---

## 🏗️ Project Architecture & Repository Structure

```
portfolio-volatility-forecasting/
├── data/                                # Cached raw quotes, returns, features, and forecasts
│   └── .gitkeep
├── figures/                             # Generated diagnostic plots and headline charts
│   └── .gitkeep
├── notebooks/                           # Interactive Jupyter notebooks for step-by-step exploration
│   ├── 01_data_setup.ipynb              # Phase 1: Data download, cleaning & portfolio construction
│   ├── 02_eda.ipynb                     # Phase 2: Stylized financial facts, fat tails & stationarity
│   ├── 03_evaluation.ipynb              # Phase 3: Evaluation plan, QLIKE & walk-forward engine
│   ├── 04_features_models.ipynb         # Phases 4 & 5: Feature engineering, leakage test & models
│   └── 05_analysis_backtest.ipynb       # Phases 6, 7 & 8: Regimes, GARCH, DM tests & backtest
├── src/                                 # Modular, production-grade Python package
│   ├── __init__.py
│   ├── config.py                        # Centralized configurations, asset tickers, and constants
│   ├── data_loader.py                   # Market data downloading, caching & portfolio rebalancing
│   ├── eda.py                           # Risk diagnostics, drawdowns, correlations & ADF tests
│   ├── metrics.py                       # MAE, RMSE, QLIKE & Diebold-Mariano tests (Newey-West)
│   ├── walk_forward.py                  # Expanding-window split generator with purging gap
│   ├── features.py                      # Multi-scale volatility, VRP, correlation & volume features
│   ├── models.py                        # Historical, EWMA, HAR, Ridge, Random Forest, XGBoost, GARCH
│   ├── neural.py                        # RNN / GRU / LSTM sequence models with their own walk-forward runner
│   ├── bias_correction.py               # Causal expanding-window Jensen's inequality correction
│   └── backtest.py                      # Volatility-targeting allocation strategy & metrics
├── main.py                              # End-to-end command-line pipeline execution script
├── requirements.txt                     # Pinned dependencies
├── .gitignore                           # Git configuration ignoring cache & OS artifacts
└── README.md                            # Project documentation
```

---

## 📊 Core Methodological Principles

### 1. The Target: Future Realized Volatility
For daily portfolio log returns $r_t$, the target realized volatility over the next 21 trading days (one calendar month) is:
$$\text{RV}_{t+1:t+21} = \sqrt{252 \times \frac{1}{21} \sum_{k=1}^{21} r_{t+k}^2}$$
*Note: De-meaning is omitted because daily mean equity returns are negligible ($\sim 10^{-4}$), and subtracting the mean introduces small-sample estimation variance.*

### 2. The Primary Loss Metric: Quasi-Likelihood (QLIKE)
Standard symmetric metrics like Mean Squared Error (MSE) or Mean Absolute Error (MAE) penalize over-estimation and under-estimation equally. In financial risk management, **under-predicting risk is catastrophic** (insufficient margin, unhedged tail risk).

QLIKE is defined on actual variance $\sigma^2$ and forecast variance $h = \hat{\sigma}^2$:
$$\text{QLIKE}(\sigma^2, h) = \frac{\sigma^2}{h} - \ln\left(\frac{\sigma^2}{h}\right) - 1$$

- **Robustness (Patton, 2011)**: QLIKE is strictly robust to measurement noise in the volatility proxy.
- **Asymmetric Penalty**: When $h < \sigma^2$ (under-forecasting), $\frac{\sigma^2}{h}$ explodes, imposing a heavy penalty.

### 3. Walk-Forward Validation with Purging Gap
Standard k-fold cross-validation is completely invalid for time-series data because shuffling leaks future information into past training folds.
- **Expanding Window**: Starts with 756 trading days ($\sim 3$ years) and expands forward.
- **Monthly Retraining**: Models are updated every 21 trading days.
- **Purging Gap (21 days)**: Because each target spans $[t+1 \dots t+21]$, the final training row's target uses returns up to $t_{\text{train}} + 21$. A 21-day gap before the test window guarantees that **zero test returns have ever appeared in any training target**.

### 4. Causal Bias Correction (Jensen's Inequality)
Machine learning models optimize $E[\ln(\text{RV}) | X]$ to guarantee positive predictions. Converting back via $\hat{y} = \exp(E[\ln(\text{RV})])$ predicts the **conditional median** rather than the conditional mean due to Jensen's inequality:
$$E[\text{RV} | X] \ge \exp\left(E[\ln(\text{RV}) | X]\right)$$
This produces a systematic downward bias ($\sim 1-2\%$ too low), which QLIKE heavily penalizes.
We apply a **strictly causal, expanding-window scaling factor**:
$$c_t^* = \sqrt{\frac{1}{M} \sum_{s \le t - 21} \frac{\text{actual}_s^2}{\text{forecast}_s^2}}$$
Shifting the ratio by 21 days guarantees that scaling parameters are estimated strictly from historical forecasts whose outcomes have already completed.

### 5. Diebold-Mariano Test with Newey-West HAC Correction
Because consecutive 21-day forecasts share 20 overlapping days, forecast errors exhibit moving average $\text{MA}(20)$ autocorrelation. We conduct the **Diebold-Mariano (1995) test** against the HAR benchmark using a **Newey-West Bartlett kernel with 21 lags** to produce heteroskedasticity- and autocorrelation-consistent (HAC) standard errors.

---

## 📈 Asset Universe & Features

### Portfolio Basket (8 Diversified Sector Stocks)
- **Technology**: Apple (`AAPL`), Microsoft (`MSFT`)
- **Financials**: JPMorgan Chase (`JPM`)
- **Energy**: ExxonMobil (`XOM`)
- **Healthcare**: Johnson & Johnson (`JNJ`)
- **Consumer Staples**: Procter & Gamble (`PG`)
- **Industrials**: Caterpillar (`CAT`)
- **Utilities**: NextEra Energy (`NEE`)
- **Benchmark**: S&P 500 ETF (`SPY`)
- **Market Sentiment**: CBOE Volatility Index (`^VIX`)

*Portfolio Construction*: Monthly-rebalanced equal weight. Simple percentage returns are used to aggregate across assets ($V_p = \sum w_i V_i$), weights drift during the month, reset to $1/8$ on the first trading day of each month, and are converted to log returns for time-series modeling.

### 12 Predictive Features
1. `rv_1`: Daily volatility shock proxy ($\sqrt{252} \cdot |r_t|$)
2. `rv_5`: 1-week realized volatility (weekly persistence)
3. `rv_21`: 1-month realized volatility (monthly baseline)
4. `rv_63`: 1-quarter realized volatility (macro volatility trend)
5. `ewma_vol`: RiskMetrics Exponentially Weighted Moving Average ($\lambda = 0.94$)
6. `down_vol_21`: Realized downside semi-volatility (captures Black's leverage effect)
7. `ret_21`: 1-month cumulative log return (directional market trend)
8. `vix`: CBOE Volatility Index level (forward 30-day implied risk)
9. `vix_change_5`: 5-day log difference in VIX (velocity of fear)
10. `vix_minus_rv`: Implied Volatility minus Realized Volatility (Volatility Risk Premium proxy)
11. `avg_corr_63`: 63-day rolling average pairwise stock correlation (diversification breakdown)
12. `volume_ratio`: Log ratio of volume to 63-day average volume (liquidity shocks)

---

## 🤖 Models Evaluated

1. **Historical Volatility**: Random walk persistence benchmark ($\hat{\sigma} = \text{rv}\_21$).
2. **EWMA**: RiskMetrics exponential smoothing ($\lambda = 0.94$).
3. **HAR (Heterogeneous Autoregressive model, Corsi 2009)**: Linear regression on daily, weekly, and monthly log volatility.
4. **Ridge Regression**: L2-penalized linear model across all 12 features with in-fold `StandardScaler`.
5. **Random Forest Regressor**: 300 shallow trees (`min_samples_leaf=20`, `max_features=0.5`).
6. **XGBoost Regressor**: 300 gradient boosted trees (`max_depth=3`, `learning_rate=0.03`, `subsample=0.8`).
7. **GARCH(1,1)**: Bollerslev's GARCH with Student-t innovations refitted on the walk-forward schedule.
8. **RNN, GRU and LSTM** (`src/neural.py`): single-layer recurrent networks (32 units) reading a 63-day window of all 12 features, plus a linear path from today's features so they can extrapolate to unseen volatility levels. Purged validation split for early stopping, in-fold scaling, 5-seed ensemble, retrained from scratch every fold. The three share everything except the recurrent cell (no gates, 2 gates, 3 gates + cell state).

---

## 💼 Economic Application: Volatility Targeting Backtest

Does superior statistical volatility forecasting translate to tangible investment benefits? We simulate a systematic institutional **volatility-targeting (risk-parity) strategy**:
$$\text{Exposure}_t = \min\left(1.5, \frac{\sigma_{\text{target}}}{\hat{\sigma}_t}\right)$$
- **Target Volatility**: Pre-test historical annualized volatility.
- **Rebalancing**: Re-allocated every 21 trading days.
- **Execution Lag**: 1-day trade lag (`shift(1)`) to avoid lookahead.
- **Transaction Costs**: 10 basis points (0.10%) per unit turnover.
- **Objective**: Stabilize realized volatility, reduce maximum drawdown, and enhance the Sharpe ratio.

---

## 🚀 Quickstart & Installation

### 1. Clone & Set Up Environment
```bash
# Clone the repository
git clone https://github.com/your-username/portfolio-volatility-forecasting.git
cd portfolio-volatility-forecasting

# Create a virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline via CLI
You can execute the entire pipeline or individual phases using `main.py`:

```bash
# Run the complete end-to-end pipeline (Data -> EDA -> Baselines -> Models -> Analysis -> Backtest)
python main.py

# Run specific phases:
python main.py --phase 1    # Data download & portfolio setup
python main.py --phase 2    # Exploratory Data Analysis & plots
python main.py --phase 3    # Evaluation plan & walk-forward baselines
python main.py --phase 4    # Feature engineering & ML training
python main.py --phase 5    # Regimes, GARCH, DM tests & backtest

# Force re-download of latest market quotes
python main.py --force-refresh
```

### 3. Run Interactively in Jupyter Notebooks
Navigate to the `notebooks/` directory and run the step-by-step notebooks in order:
```bash
jupyter notebook notebooks/
```
1. `01_data_setup.ipynb`
2. `02_eda.ipynb`
3. `03_evaluation.ipynb`
4. `04_features_models.ipynb`
5. `05_analysis_backtest.ipynb`

---

## 📋 How to Commit to GitHub

When you are ready to push this project to your GitHub account:

```bash
# Initialize git repository (if not already initialized)
git init

# Stage all files
git add .

# Verify staged files
git status

# Commit
git commit -m "feat: complete 21-day portfolio volatility forecasting framework"

# Link to your remote GitHub repository
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git

# Push to GitHub
git push -u origin main
```

---

## 📜 Educational Disclaimer & License

*This repository is created for educational, quantitative research, and portfolio evaluation purposes. It does not constitute investment advice or trading recommendations.*

Distributed under the **MIT License**. See `LICENSE` for details.
