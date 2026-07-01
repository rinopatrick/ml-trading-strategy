# ML Trading Strategy

[![Python Tests](https://img.shields.io/badge/tests-419%20passed-brightgreen)]()
[![Strategies](https://img.shields.io/badge/strategies-4-blue)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

**A production-grade ML trading framework combining momentum, mean reversion, statistical arbitrage, and regime detection for US equities and cryptocurrencies.**

Built with proper quantitative methodology: walk-forward validation, transaction cost modeling, and alternative data integration. Not a toy project — designed to demonstrate readiness for quant roles.

---

## Why This Project

Most ML trading projects are naive: train on all data, test on same data, declare victory. This project implements what real quant firms do:

- **Walk-forward validation** — Train on 2 years, test on 6 months, roll forward. No lookahead bias.
- **Transaction cost modeling** — Commission, slippage, and market impact. Realistic P&L.
- **Regime detection** — Hidden Markov Model identifies bull/bear/sideways markets. Strategy adapts.
- **Alternative data** — Sentiment analysis from social media. On-chain metrics for crypto.
- **Multiple strategies** — Diversification across signal types reduces single-strategy risk.

The goal: demonstrate understanding of quantitative trading from data to deployment.

---

## Strategies

### 1. Momentum Factor (Jegadeesh-Titman)

**The anomaly:** Stocks that performed well in the past 12 months tend to continue outperforming.

**Implementation:**
```python
# Classic Jegadeesh-Titman momentum
# Skip most recent month (short-term reversal effect)
signal = returns_12m - returns_1m
```

**Why it works:** Investor underreaction to information, behavioral biases (disposition effect, anchoring).

### 2. Mean Reversion

**The anomaly:** Prices that deviate significantly from historical mean tend to revert.

**Implementation:**
```python
# Z-score based mean reversion
z_score = (price - mean) / std
# Buy when z < -2.0 (oversold)
# Sell when z > 2.0 (overbought)
```

**Why it works:** Overreaction to news, profit-taking, institutional rebalancing.

### 3. Statistical Arbitrage (Pairs Trading)

**The anomaly:** Cointegrated asset pairs maintain long-term relationships. Temporary divergences create opportunities.

**Implementation:**
```python
# Engle-Granger cointegration test
# Compute spread: residual from regression
# Trade when spread > 2σ
# Exit when spread reverts to mean
```

**Why it works:** Market microstructure, temporary supply/demand imbalances.

### 4. Regime Detection (Hidden Markov Model)

**The insight:** Markets cycle between regimes. Strategy allocation should adapt.

**Implementation:**
```python
# HMM with 3 states: bull, bear, sideways
# Features: returns, volatility, correlation
# Switch strategy weights based on detected regime
```

**Why it works:** Different market conditions favor different strategies. Momentum works in trends, mean reversion works in ranges.

---

## Performance Targets

| Metric | Target | Rationale |
|--------|--------|-----------|
| Sharpe Ratio | > 1.5 | Comparable to quant hedge funds |
| Sortino Ratio | > 2.0 | Focus on downside risk |
| Max Drawdown | < 20% | Risk management focus |
| Win Rate | > 55% | Slight edge over random |
| Profit Factor | > 1.5 | Gross profit / gross loss |
| Calmar Ratio | > 1.0 | Return / max drawdown |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Layer                                │
│  yfinance (stocks) · ccxt (crypto) · VADER (sentiment)          │
│  OHLCV · Volume · Sentiment · On-chain metrics                  │
│  SQLite cache for persistence                                   │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Feature Engineering                           │
│  Momentum · Mean Reversion · Volatility · Volume · Sentiment    │
│  50+ features, each with financial justification                │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                        ML Models                                 │
│  XGBoost · LightGBM · Neural Network                           │
│  Walk-forward validation: train 2yr, test 6mo, roll forward     │
│  Diebold-Mariano test for model comparison                      │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                      Strategy Layer                              │
│  Momentum Factor · Mean Reversion · Stat Arb · Regime Detect    │
│  Position sizing: Kelly criterion                               │
│  Transaction costs: commission + slippage + market impact        │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Backtest Engine                               │
│  Event-driven architecture · Walk-forward · Out-of-sample        │
│  Metrics: Sharpe, Sortino, Max DD, Calmar, Win Rate             │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Visualization                                 │
│  Plotly charts · Streamlit dashboard (5 pages)                  │
│  Equity curve · Drawdown · Monthly returns · Regime timeline    │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/rinopatrick/ml-trading-strategy.git
cd ml-trading-strategy

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest

# Launch dashboard
streamlit run src/visualization/dashboard.py
```

---

## Feature Engineering (50+ Features)

| Category | Features | Financial Justification |
|----------|----------|------------------------|
| **Momentum** | Returns (1d, 5d, 20d, 60d, 120d), RSI, MACD, ROC | Price persistence, trend continuation |
| **Mean Reversion** | Z-score, Bollinger %B, distance from MA | Price reverts to historical mean |
| **Volatility** | Historical vol, ATR, GARCH(1,1), vol of vol | Volatility clustering, risk premium |
| **Volume** | OBV, VWAP, volume ratio, unusual volume | Volume precedes price |
| **Sentiment** | Twitter score, Reddit score, fear/greed | Contrarian indicator |
| **Cross-asset** | BTC/ETH ratio, stock/bond ratio, VIX | Correlation signals |
| **Calendar** | Day of week, month, options expiry | Seasonality effects |

---

## Walk-Forward Validation

**Why not train/test split?** Time series data has temporal dependencies. Random splits cause lookahead bias.

**Walk-forward approach:**
```
Fold 1: [2020-2022 train] [2023 H1 test]
Fold 2: [2021-2023 train] [2023 H2 test]
Fold 3: [2022-2023 train] [2024 H1 test]
```

**Benefits:**
- No lookahead bias
- Tests on truly unseen data
- Multiple out-of-sample periods
- Realistic performance estimate

---

## Transaction Cost Model

Real trading has costs. This project models them:

```python
# Stocks: commission (0.1%) + slippage (0.05%) + market impact
# Crypto: commission (0.1%) + slippage (0.2%) + market impact

# Market impact = f(trade_size / ADV, volatility)
# Larger trades relative to average daily volume = higher impact
```

**Why this matters:** A strategy with 60% win rate and 1.5 profit factor before costs might have 52% win rate and 1.1 profit factor after costs. The difference between profitable and unprofitable.

---

## What Makes This Impressive

**Most ML trading projects:**
- Train/test on same period (lookahead bias)
- Ignore transaction costs (unrealistic P&L)
- Use single strategy (fragile)
- No regime awareness (one-size-fits-all)

**This project demonstrates:**

1. **"I understand time series pitfalls"** — Walk-forward validation, no lookahead bias. Multiple out-of-sample periods.

2. **"I model real-world costs"** — Commission, slippage, market impact. Realistic P&L estimates.

3. **"I know markets change"** — HMM regime detection. Strategy adapts to bull/bear/sideways markets.

4. **"I use alternative data"** — Sentiment analysis. On-chain metrics for crypto. Non-price signals.

5. **"I diversify strategies"** — Momentum, mean reversion, stat arb. Different strategies for different market conditions.

6. **"I follow academic rigor"** — Diebold-Mariano test for model comparison. Kelly criterion for position sizing.

---

## Interview Talking Points

**Q: How do you avoid overfitting?**
A: Walk-forward validation with 6-month test windows. Train on 2 years, test on truly unseen data. Multiple folds to check consistency.

**Q: Why multiple strategies instead of one?**
A: Different market conditions favor different strategies. Momentum works in trends, mean reversion works in ranges. Regime detection allocates between them.

**Q: How do you handle transaction costs?**
A: Explicit cost model with commission, slippage, and market impact. Market impact scales with trade size relative to average daily volume.

**Q: What's the most interesting technical challenge?**
A: Regime detection with HMM. The model identifies bull/bear/sideways states from returns, volatility, and correlation. Strategy weights adapt based on detected regime.

**Q: How do you validate model performance?**
A: Diebold-Mariano test for statistical significance. Compare forecast accuracy between models. Not just "XGBoost has higher accuracy" but "XGBoost is statistically better than LightGBM."

---

## Project Structure

```
ml-trading-strategy/
├── src/
│   ├── data/
│   │   ├── stock_data.py       # US equity data via yfinance
│   │   ├── crypto_data.py      # Crypto data via ccxt
│   │   ├── sentiment.py        # Sentiment data collection
│   │   └── database.py         # SQLite cache layer
│   ├── features/
│   │   ├── momentum.py         # Momentum indicators
│   │   ├── mean_reversion.py   # Mean reversion features
│   │   ├── volatility.py       # Volatility measures (GARCH)
│   │   ├── volume.py           # Volume-based features
│   │   └── sentiment.py        # Sentiment scoring
│   ├── models/
│   │   ├── xgboost_model.py    # XGBoost wrapper
│   │   ├── lightgbm_model.py   # LightGBM wrapper
│   │   ├── neural_net.py       # PyTorch neural network
│   │   └── walk_forward.py     # Walk-forward validation
│   ├── strategy/
│   │   ├── momentum.py         # Jegadeesh-Titman momentum
│   │   ├── mean_reversion.py   # Z-score mean reversion
│   │   ├── stat_arb.py         # Cointegration pairs trading
│   │   ├── regime.py           # HMM regime detection
│   │   └── portfolio.py        # Kelly criterion position sizing
│   ├── backtest/
│   │   ├── engine.py           # Event-driven backtester
│   │   ├── costs.py            # Transaction cost model
│   │   └── metrics.py          # Sharpe, Sortino, Max DD, etc.
│   └── visualization/
│       ├── charts.py           # Plotly chart functions
│       └── dashboard.py        # Streamlit dashboard (5 pages)
├── tests/                      # 419 tests
├── docs/
│   ├── alpha-thesis.md         # WHY this strategy works
│   ├── research-report.md      # Methodology and results
│   └── architecture.md         # Technical decisions
├── requirements.txt
└── .github/workflows/ci.yml   # CI pipeline
```

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| pandas, numpy | Data manipulation |
| yfinance | US equity data |
| ccxt | Cryptocurrency exchange data |
| scikit-learn | ML utilities and metrics |
| xgboost, lightgbm | Gradient boosting models |
| torch | Neural network models |
| hmmlearn | Hidden Markov Model regime detection |
| plotly, streamlit | Interactive visualization |
| vaderSentiment | Sentiment analysis |
| arch | GARCH volatility models |
| statsmodels | Statistical tests (cointegration) |

---

## Learning Resources

### Books
- Marcos López de Prado, "Advances in Financial Machine Learning" — The bible for ML in finance
- Ernest Chan, "Quantitative Trading" — Practical guide to algo trading
- Ernie Chan, "Machine Trading" — ML applications in trading

### Papers
- Jegadeesh & Titman (1993), "Returns to Buying Winners and Selling Losers" — Momentum anomaly
- Engle & Granger (1987), "Co-integration and Error Correction" — Pairs trading foundation
- Hamilton (1989), "A New Approach to the Economic Analysis of Nonstationary Time Series" — HMM regime detection

### Courses
- Coursera: Machine Learning for Trading
- QuantConnect: Algorithmic Trading tutorials

---

## License

MIT
