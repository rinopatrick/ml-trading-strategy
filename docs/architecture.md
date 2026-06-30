# Architecture

This document describes the system architecture of the ML Trading Strategy framework.

## System Overview

The framework follows a layered architecture where data flows from raw market data through feature engineering, model training, strategy signal generation, backtesting, and visualization. Each layer is independently testable and replaceable.

## Data Flow

```
Raw Market Data → Feature Matrix → Model Predictions → Strategy Signals → Backtest Results → Dashboard
     │                  │                 │                   │                 │                │
  (OHLCV,          (technical         (probability        (position        (equity curve,   (interactive
   sentiment)       indicators)        scores)            weights)          metrics)          charts)
```

### Stage 1: Data Ingestion

**Modules:** `src/data/`

Three data sources feed into a unified SQLite cache:

- **`stock_data.py`** — Fetches US equity OHLCV from yfinance. Returns standardized DataFrame with columns `[date, symbol, open, high, low, close, volume]`.
- **`crypto_data.py`** — Fetches cryptocurrency OHLCV from ccxt exchanges (Binance, Coinbase, etc.). Same column schema as equities.
- **`sentiment.py`** — Collects sentiment data for fundamental signal augmentation.
- **`database.py`** — SQLite persistence layer with three tables: `ohlcv` (raw prices), `features` (computed indicators), `backtest_results` (run history). Provides insert/query/upsert operations with deduplication via `UNIQUE(symbol, date)`.

### Stage 2: Feature Engineering

**Modules:** `src/features/`

Transforms raw OHLCV into model-ready feature matrices:

- **`momentum.py`** — RSI, MACD, rate of change, moving average crossovers, momentum factor scores.
- **`mean_reversion.py`** — Z-scores, Bollinger Band position, distance from moving averages.
- **`volatility.py`** — ATR, realized volatility, GARCH-based volatility estimates.
- **`volume.py`** — On-balance volume, VWAP deviation, volume momentum.
- **`sentiment.py`** — VADER sentiment scoring on collected text data.

All feature modules return DataFrames aligned to the same date index for consistent model input.

### Stage 3: ML Models

**Modules:** `src/models/`

Three model families with a shared walk-forward validation framework:

- **`xgboost_model.py`** — Gradient boosted trees via XGBoost. Supports classification (direction) and regression (return magnitude). Hyperparameter tuning via grid search.
- **`lightgbm_model.py`** — LightGBM variant with similar interface. Faster training on larger datasets.
- **`neural_net.py`** — PyTorch feedforward network for non-linear pattern recognition.
- **`walk_forward.py`** — Walk-forward validation splits. Default: 2-year training window, 6-month test window, rolling forward. Computes classification metrics (accuracy, precision, recall, F1) and regression metrics (MSE, MAE, R²). Prevents look-ahead bias by construction.

### Stage 4: Strategy Layer

**Modules:** `src/strategy/`

Converts model predictions into tradeable signals:

- **`momentum.py`** — Trend-following signals. Enters on momentum confirmation, exits on trend break.
- **`mean_reversion.py`** — Counter-trend signals. Enters on extreme Z-score, exits on mean return.
- **`stat_arb.py`** — Relative value signals. Identifies cointegrated pairs, trades spread convergence.
- **`regime.py`** — HMM-based regime detector. Extracts features (returns, volatility, correlation), fits Gaussian HMM with 3 states (bull/sideways/bear), provides regime probabilities for strategy weighting.
- **`portfolio.py`** — Portfolio construction. Combines strategy signals with regime-aware weighting, applies position sizing and risk limits.

### Stage 5: Backtesting

**Modules:** `src/backtest/`

Event-driven backtesting engine:

- **`engine.py`** — Core `BacktestEngine` class. Processes orders sequentially, tracks portfolio state (`cash`, `positions`, `holdings_value`, `total_value`), generates fills with realistic cost modeling. Key dataclasses: `Order`, `Fill`, `PortfolioState`.
- **`costs.py`** — Transaction cost models: commission (percentage-based), slippage (volume-dependent), market impact (square-root model). All costs subtracted from returns.
- **`metrics.py`** — Performance metric computation: Sharpe ratio, Sortino ratio, max drawdown, win rate, profit factor, Calmar ratio. All computed from equity curve.

### Stage 6: Visualization

**Modules:** `src/visualization/`

- **`charts.py`** — Standalone Plotly chart functions: equity curve, drawdown chart, monthly returns heatmap, feature importance bar chart, regime timeline.
- **`dashboard.py`** — Multi-page Streamlit application. Five pages: Overview, Strategy Comparison, Feature Analysis, Trade Analysis, Regime Analysis.

## Design Decisions

### Walk-Forward Over Cross-Validation

Standard k-fold cross-validation leaks future information into training. Walk-forward validation with expanding/rolling windows mimics real-world deployment where models only see historical data.

### SQLite for Local Caching

SQLite provides zero-configuration persistence for OHLCV data and feature matrices. Avoids re-downloading data across sessions. The `UNIQUE(symbol, date)` constraint prevents duplicate rows on re-fetch.

### HMM for Regime Detection

Hidden Markov Models naturally model latent market states that evolve over time. The 3-state model (bull/sideways/bear) captures the primary regime transitions observed in equity markets.

### Modular Strategy Layer

Each strategy is a standalone module with a consistent signal interface. This enables:
- Independent testing of each strategy
- Easy addition of new strategies
- Strategy-specific parameter tuning
- Ensemble combination via portfolio construction

### Event-Driven Backtesting

The backtesting engine processes orders sequentially through time, preventing look-ahead bias. Each order is filled at the next available price with realistic cost modeling.

### Graceful Degradation

Optional dependencies (streamlit, plotly, torch) are handled with try/except blocks. Core functionality works without visualization or neural network components.
