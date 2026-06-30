# ML Trading Strategy

ML-based trading strategy for US Equities and Crypto using daily timeframe.

## Strategies

- **Momentum Factor** — Trend-following signals based on price momentum
- **Mean Reversion** — Counter-trend signals targeting price normalization
- **Statistical Arbitrage** — Pairs/basket trading exploiting relative mispricings
- **Regime Detection** — Hidden Markov Model regime classification for adaptive allocation

## Project Structure

```
src/
├── data/           # Data ingestion (yfinance, ccxt)
├── features/       # Feature engineering pipeline
├── models/         # ML model training and inference
├── strategy/       # Strategy signal generation
├── backtest/       # Backtesting engine
└── visualization/  # Plotly/Streamlit dashboards
tests/              # Pytest test suite
```

## Setup

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Usage

```bash
pytest
```
