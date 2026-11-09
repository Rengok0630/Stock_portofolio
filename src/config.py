"""
Project Configuration and Global Constants
=========================================
This module centralizes all parameters, asset definitions, and filesystem paths
used across the volatility forecasting pipeline.
"""

from pathlib import Path
import pandas as pd

# -----------------------------------------------------------------------------
# Base Directories
# -----------------------------------------------------------------------------
# Resolve root directory relative to this config file (one level up from /src)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Asset Universe & Benchmark Configuration
# -----------------------------------------------------------------------------
# A diversified 8-stock basket spanning 7 core GICS sectors:
# - Technology: Apple (AAPL), Microsoft (MSFT)
# - Financials: JPMorgan Chase (JPM)
# - Energy: ExxonMobil (XOM)
# - Healthcare: Johnson & Johnson (JNJ)
# - Consumer Staples: Procter & Gamble (PG)
# - Industrials: Caterpillar (CAT)
# - Utilities: NextEra Energy (NEE)
TICKERS = [
    "AAPL", "MSFT",  # Tech
    "JPM",           # Financials
    "XOM",           # Energy
    "JNJ",           # Healthcare
    "PG",            # Consumer Staples
    "CAT",           # Industrials
    "NEE"            # Utilities
]

BENCHMARK = "SPY"    # S&P 500 ETF (market proxy)
VIX = "^VIX"         # CBOE Volatility Index (implied volatility / market fear gauge)

# -----------------------------------------------------------------------------
# Timeline & Historical Sampling
# -----------------------------------------------------------------------------
# End date is normalized to today's date (midnight)
END_DATE = pd.Timestamp.today().normalize()
# 10-year lookback provides multiple market regimes (e.g. 2020 COVID shock, 2022 rate hikes)
START_DATE = END_DATE - pd.DateOffset(years=10)

# Set to True to bypass cached CSVs and re-download fresh data from Yahoo Finance
FORCE_REFRESH = False

# -----------------------------------------------------------------------------
# Volatility & Validation Parameters
# -----------------------------------------------------------------------------
TRADING_DAYS_PER_YEAR = 252  # Standard annualization factor for equity markets
HORIZON = 21                # Forecasting horizon: 21 trading days (~1 calendar month)
MIN_TRAIN = 756             # Initial training period: ~3 years of trading days (3 * 252)
STEP = 21                   # Re-training cadence: model retrains every 21 days
GAP = HORIZON               # Purging gap: 21 days skipped between train & test to prevent target overlap

SEED = 42                   # Random seed for reproducible machine learning splits and trees

# Volatility feature columns that require logarithmic transformation before model fitting
VOL_COLS = ["rv_1", "rv_5", "rv_21", "rv_63", "ewma_vol", "down_vol_21"]
