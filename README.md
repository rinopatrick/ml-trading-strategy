# ML Trading Strategy

A machine learning-based trading strategy framework for US equities and cryptocurrencies on daily timeframes. Combines multiple signal strategies with walk-forward validation and regime-aware allocation.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Layer                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ yfinance │  │   ccxt   │  │ Sentiment│  │ SQLite Cache │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘    │
│       └──────────────┴─────────────┴───────────────┘            │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Feature Engineering                           │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌─────────────┐  │
│  │  Momentum  │ │Mean Revert │ │ Volatility │ │  Sentiment  │  │
│  └─────┬──────┘ └─────┬──────┘ └─────┬──────┘ └──────┬──────┘  │
│        └──────────────┴──────────────┴───────────────┘          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                        ML Models                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ XGBoost  │  │ LightGBM │  │  Neural Net  │  │Walk-Forward│  │
│  └────┬─────┘  └────┬─────┘  └──────┬───────┘  └─────┬──────┘  │
│       └──────────────┴───────────────┴────────────────┘          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                      Strategy Layer                              │
│  ┌────────────┐ ┌────────────┐ ┌──────────┐ ┌──────────────┐   │
│  │  Momentum  │ │Mean Revert │ │Stat Arb  │ │Regime Detect │   │
│  └─────┬──────┘ └─────┬──────┘ └────┬─────┘ └──────┬───────┘   │
│        └──────────────┴─────────────┴───────────────┘           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Backtest Engine                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │  Orders  │  │  Fills   │  │  Costs   │  │   Metrics    │    │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘    │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Visualization                                 │
│  ┌──────────────────┐  ┌──────────────────────────────────┐    │
│  │  Plotly Charts   │  │  Streamlit Dashboard (5 pages)   │    │
│  └──────────────────┘  └──────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd ml-trading-strategy

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest
```

### Launch Dashboard

```bash
streamlit run src/visualization/dashboard.py
```

## Strategies

### Momentum Factor
Trend-following signals based on price momentum. Captures persistent directional moves using momentum indicators and moving average crossovers.

### Mean Reversion
Counter-trend signals targeting price normalization. Identifies overextended moves likely to revert to statistical norms.

### Statistical Arbitrage
Pairs/basket trading exploiting relative mispricings between correlated assets. Market-neutral positions that profit from convergence.

### Regime Detection
Hidden Markov Model regime classification for adaptive strategy allocation. Classifies markets into bull, bear, and sideways regimes to dynamically weight strategy exposure.

## Performance Targets

| Metric | Target |
|--------|--------|
| Sharpe Ratio | > 1.5 |
| Sortino Ratio | > 2.0 |
| Max Drawdown | < 20% |
| Win Rate | > 55% |
| Profit Factor | > 1.5 |
| Calmar Ratio | > 1.0 |

## Project Structure

```
ml-trading-strategy/
├── src/
│   ├── data/               # Data ingestion and storage
│   │   ├── stock_data.py   # US equity data via yfinance
│   │   ├── crypto_data.py  # Crypto data via ccxt
│   │   ├── sentiment.py    # Sentiment data collection
│   │   └── database.py     # SQLite cache layer
│   ├── features/           # Feature engineering pipeline
│   │   ├── momentum.py     # Momentum indicators
│   │   ├── mean_reversion.py # Mean reversion features
│   │   ├── volatility.py   # Volatility measures
│   │   ├── volume.py       # Volume-based features
│   │   └── sentiment.py    # Sentiment scoring
│   ├── models/             # ML model training and inference
│   │   ├── xgboost_model.py    # XGBoost classifier/regressor
│   │   ├── lightgbm_model.py   # LightGBM classifier/regressor
│   │   ├── neural_net.py       # PyTorch neural network
│   │   └── walk_forward.py     # Walk-forward validation framework
│   ├── strategy/           # Strategy signal generation
│   │   ├── momentum.py     # Momentum strategy
│   │   ├── mean_reversion.py   # Mean reversion strategy
│   │   ├── stat_arb.py     # Statistical arbitrage
│   │   ├── regime.py       # HMM regime detection
│   │   └── portfolio.py    # Portfolio construction
│   ├── backtest/           # Backtesting engine
│   │   ├── engine.py       # Event-driven backtest engine
│   │   ├── costs.py        # Transaction cost modeling
│   │   └── metrics.py      # Performance metrics
│   └── visualization/      # Dashboards and charts
│       ├── charts.py       # Plotly chart functions
│       └── dashboard.py    # Streamlit multi-page dashboard
├── tests/                  # Pytest test suite
├── docs/                   # Documentation
├── requirements.txt
├── pyproject.toml
└── README.md
```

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
| statsmodels | Statistical tests |

## Dashboard Pages

1. **Overview** — KPIs, equity curve, drawdown chart
2. **Strategy Comparison** — Side-by-side performance metrics
3. **Feature Analysis** — Feature importance, correlations
4. **Trade Analysis** — Individual trade breakdown, win/loss
5. **Regime Analysis** — Regime timeline, performance by regime

## Learning Resources

- [Advances in Financial Machine Learning](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086) — Marcos López de Prado
- [Machine Learning for Asset Managers](https://www.cambridge.org/core/books/machine-learning-for-asset-managers/6A6B4B2B4B4B4B4B4B4B4B4B4B4B4B4B) — Marcos López de Prado
- [Quantitative Trading](https://www.wiley.com/en-us/Quantitative+Trading%3A+How+to+Build+Your+Own+Algorithmic+Trading+Business-p-9781119800064) — Ernest Chan
- [yfinance Documentation](https://pypi.org/project/yfinance/)
- [ccxt Documentation](https://docs.ccxt.com/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)

## License

MIT
