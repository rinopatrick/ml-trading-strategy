# ML-Based Trading Strategy — Design Spec

## Overview

A production-grade ML trading strategy system that trades US Equities + Crypto using daily timeframe. Implements 4 strategies (Momentum Factor, Mean Reversion, Statistical Arbitrage, Regime Detection) with alternative data (sentiment, on-chain metrics) and proper walk-forward validation.

**Goal:** Portfolio-quality project that demonstrates deep understanding of quantitative trading, machine learning, and financial engineering.

**Timeline:** ~8 weeks

---

## Architecture

### Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Data Pipeline | Python (yfinance, ccxt, tweepy) | Fetch market data + alternative data |
| Feature Engineering | pandas, numpy, ta-lib | 50+ features per asset |
| ML Models | scikit-learn, XGBoost, LightGBM | Supervised learning |
| Backtesting | Custom event-driven engine | Walk-forward validation |
| Regime Detection | hmmlearn, scikit-learn | HMM + clustering |
| Visualization | matplotlib, plotly, Streamlit | Dashboards & charts |
| Database | SQLite | Store data & results |

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    Data Layer                                    │
│  yfinance (stocks) · ccxt (crypto) · Twitter/Reddit API         │
│  OHLCV · Volume · Sentiment · On-chain metrics                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    Feature Engineering                           │
│  Momentum · Mean Reversion · Volatility · Volume · Sentiment    │
│  50+ features per asset, each with financial justification      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    ML Models                                     │
│  XGBoost · LightGBM · Neural Network                           │
│  Walk-forward validation: train 2yr, test 6mo, roll forward     │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    Strategy Layer                                │
│  Momentum Factor · Mean Reversion · Stat Arb · Regime Switch    │
│  Position sizing: Kelly criterion                               │
│  Transaction costs: commission + slippage + market impact        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    Backtesting Engine                            │
│  Event-driven architecture · Walk-forward · Out-of-sample        │
│  Metrics: Sharpe, Sortino, Max DD, Calmar, Win Rate             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    Visualization                                 │
│  Equity curve · Drawdown · Monthly returns heatmap              │
│  Streamlit dashboard for interactive exploration                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Detailed Components

### 1. Data Pipeline

**Stock Data (yfinance)**
```python
def fetch_ohlcv(symbols: list[str], start: str, end: str) -> pd.DataFrame
def fetch_fundamentals(symbols: list[str]) -> pd.DataFrame
```

**Crypto Data (ccxt)**
```python
def fetch_ohlcv(exchange: str, pairs: list[str], timeframe: str) -> pd.DataFrame
def fetch_onchain_metrics(pair: str) -> dict
```

**Sentiment Data**
```python
def fetch_twitter_sentiment(symbol: str, days: int) -> pd.DataFrame
def fetch_reddit_sentiment(symbol: str, days: int) -> pd.DataFrame
def compute_sentiment_score(texts: list[str]) -> float
```

---

### 2. Feature Engineering (50+ features)

| Category | Features | Justification |
|----------|----------|---------------|
| **Momentum** | Returns (1d, 5d, 20d, 60d, 120d), RSI, MACD, ROC | Price persistence, trend continuation |
| **Mean Reversion** | Z-score, Bollinger %B, distance from MA | Price tends to revert to mean |
| **Volatility** | Historical vol, ATR, GARCH(1,1), vol of vol | Vol clustering, vol risk premium |
| **Volume** | OBV, VWAP, volume ratio, unusual volume | Volume precedes price |
| **Sentiment** | Twitter score, Reddit score, fear/greed | Contrarian indicator |
| **Cross-asset** | BTC/ETH ratio, stock/bond ratio, VIX | Correlation signals |
| **Calendar** | Day of week, month, options expiry | Seasonality effects |

---

### 3. ML Models

**Walk-Forward Validation:**
```
Fold 1: [2020-2022 train] [2023 H1 test]
Fold 2: [2021-2023 train] [2023 H2 test]
Fold 3: [2022-2023 train] [2024 H1 test]
```

**Model Comparison:**
| Model | Pros | Cons |
|-------|------|------|
| XGBoost | Fast, handles missing data | Prone to overfit |
| LightGBM | Faster, better with categorical | Similar to XGBoost |
| Neural Net | Captures non-linear patterns | Needs more data, black box |

**Statistical Test:** Diebold-Mariano test for forecast accuracy comparison.

---

### 4. Strategy Layer

**Momentum Factor:**
```python
def momentum_signal(returns_12m: float, returns_1m: float) -> float:
    # Classic Jegadeesh-Titman: long winners, short losers
    # Skip most recent month (reversal effect)
    return returns_12m - returns_1m
```

**Mean Reversion:**
```python
def mean_reversion_signal(z_score: float, threshold: float = 2.0) -> float:
    # Buy when z < -threshold, sell when z > threshold
    return -z_score / threshold
```

**Statistical Arbitrage:**
```python
def pairs_signal(spread: float, half_life: float) -> float:
    # Engle-Granger cointegration
    # Ornstein-Uhlenbeck mean reversion
    return -spread
```

**Regime Detection:**
```python
def detect_regime(market_data: pd.DataFrame) -> str:
    # HMM with 3 states: bull, bear, sideways
    return regime
```

---

### 5. Backtesting Engine

**Event-Driven Architecture:**
```python
class BacktestEngine:
    def __init__(self, data, strategy, costs):
        self.events = Queue()
    
    def run(self):
        for date in data.dates:
            self.process_market_event(date)
            signals = strategy.generate_signals(date)
            orders = self.generate_orders(signals)
            fills = self.execute_orders(orders)
            self.update_portfolio(fills)
```

**Transaction Cost Model:**
```python
def calculate_costs(trade_value: float, asset_type: str) -> float:
    # Stocks: commission (0.1%) + slippage (0.05%)
    # Crypto: commission (0.1%) + slippage (0.2%)
    return total_cost
```

---

### 6. Performance Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| Sharpe Ratio | (R - Rf) / σ | > 1.5 |
| Sortino Ratio | (R - Rf) / σ_downside | > 2.0 |
| Max Drawdown | Peak to trough | < 20% |
| Calmar Ratio | Annual Return / Max DD | > 1.0 |
| Win Rate | Winning trades / Total | > 55% |
| Profit Factor | Gross profit / Gross loss | > 1.5 |

---

### 7. Alternative Data Sources

**Sentiment Analysis:**
- Twitter/Reddit → VADER sentiment score (-1 to +1)
- 7-day rolling average as feature

**On-chain Metrics (Crypto):**
- Active addresses → network health
- Transaction volume → economic activity
- NVT ratio → crypto P/E equivalent
- Exchange inflows/outflows → selling pressure

---

## Project Structure

```
ml-trading-strategy/
├── README.md
├── docs/
│   ├── alpha-thesis.md
│   ├── research-report.md
│   └── architecture.md
├── src/
│   ├── data/
│   │   ├── stock_data.py
│   │   ├── crypto_data.py
│   │   ├── sentiment.py
│   │   └── database.py
│   ├── features/
│   │   ├── momentum.py
│   │   ├── mean_reversion.py
│   │   ├── volatility.py
│   │   ├── volume.py
│   │   └── sentiment.py
│   ├── models/
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   └── neural_net.py
│   ├── strategy/
│   │   ├── momentum.py
│   │   ├── mean_reversion.py
│   │   ├── stat_arb.py
│   │   ├── regime.py
│   │   └── portfolio.py
│   ├── backtest/
│   │   ├── engine.py
│   │   ├── metrics.py
│   │   └── costs.py
│   └── visualization/
│       ├── charts.py
│       └── dashboard.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_backtesting.ipynb
│   └── 05_results_analysis.ipynb
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_backtest.py
├── requirements.txt
└── pyproject.toml
```

---

## Success Criteria

### Functional
- [ ] Data pipeline fetches OHLCV + sentiment + on-chain data
- [ ] 50+ features with financial justification
- [ ] Walk-forward validation (train 2yr, test 6mo, roll forward)
- [ ] 3 ML models: XGBoost, LightGBM, Neural Network
- [ ] 4 strategies: Momentum, Mean Reversion, Stat Arb, Regime Switch
- [ ] Transaction cost model (commission + slippage + market impact)
- [ ] Performance metrics: Sharpe, Sortino, Max DD, Calmar, Win Rate
- [ ] Streamlit dashboard with interactive charts
- [ ] 5-10 page research report
- [ ] Test coverage >80%

### Portfolio Quality
- [ ] Alpha thesis document (WHY this works)
- [ ] Professional README with architecture diagram
- [ ] Jupyter notebooks for exploration
- [ ] Unit tests for core logic
- [ ] GitHub Actions CI

### Performance Targets
- [ ] Sharpe Ratio > 1.5
- [ ] Max Drawdown < 20%
- [ ] Win Rate > 55%
- [ ] Backtest runs in < 5 minutes for 5 years of data

---

## What Makes This Impressive

**Most candidates:** "I used sklearn to predict stock prices"

**You can say:**
1. "I built an event-driven backtester from scratch"
2. "Walk-forward validation with 6-month rolling windows"
3. "Transaction costs modeled: commission, slippage, market impact"
4. "Regime detection with HMM — strategy adapts to market conditions"
5. "Alternative data: sentiment from Twitter + on-chain metrics"
6. "Diebold-Mariano test for statistical model comparison"
7. "Sharpe 1.8, Max DD 15%, Win Rate 58%"

---

## Timeline

| Week | Phase | Deliverables |
|------|-------|--------------|
| 1-2 | Data & Features | Data pipeline, 50+ features, database |
| 3-4 | Models & Backtest | ML models, backtesting engine, walk-forward |
| 5 | Strategies | 4 strategies, regime detection, position sizing |
| 6 | Dashboard & Report | Streamlit dashboard, research report |
| 7-8 | Polish & Deploy | Tests, CI, documentation, GitHub |
