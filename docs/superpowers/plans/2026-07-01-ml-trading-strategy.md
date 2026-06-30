# ML Trading Strategy — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a production-grade ML trading strategy with walk-forward validation, alternative data, and proper backtesting.

**Architecture:** Python-based system with data pipeline, feature engineering, ML models, event-driven backtester, and Streamlit dashboard.

**Tech Stack:** Python (pandas, numpy, scikit-learn, XGBoost, LightGBM, hmmlearn, plotly, Streamlit)

## Global Constraints

- All numerical computations use f64 precision
- Walk-forward validation: train 2 years, test 6 months, roll forward
- Transaction costs must be modeled
- Test coverage target: >80%
- Every feature must have financial justification

---

## File Structure

```
ml-trading-strategy/
├── README.md
├── docs/
│   ├── alpha-thesis.md
│   └── research-report.md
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

## Phase 1: Data Pipeline (Week 1-2)

### Task 1: Project Setup

**Files:**
- Create: `README.md`
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `pyproject.toml`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`

**Steps:**
1. Initialize git repo
2. Create project structure
3. Install dependencies
4. Commit

**Dependencies:**
```
pandas>=2.0.0
numpy>=1.24.0
yfinance>=0.2.28
ccxt>=4.0.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
hmmlearn>=0.3.0
plotly>=5.15.0
streamlit>=1.28.0
vaderSentiment>=3.3.2
matplotlib>=3.7.0
pytest>=7.3.0
```

---

### Task 2: Stock Data Fetcher

**Files:**
- Create: `src/data/stock_data.py`
- Create: `tests/test_data.py`

**Interfaces:**
```python
def fetch_ohlcv(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance.
    
    Returns DataFrame with columns: [date, symbol, open, high, low, close, volume]
    """

def fetch_fundamentals(symbols: list[str]) -> pd.DataFrame:
    """Fetch fundamental data (P/E, market cap, etc.).
    
    Returns DataFrame with columns: [symbol, pe_ratio, market_cap, ...]
    """
```

**Tests:**
- Test fetch_ohlcv returns correct structure
- Test fetch_ohlcv handles missing symbols
- Test fetch_fundamentals returns valid data

---

### Task 3: Crypto Data Fetcher

**Files:**
- Create: `src/data/crypto_data.py`
- Create: `tests/test_data.py` (add tests)

**Interfaces:**
```python
def fetch_ohlcv(exchange: str, pairs: list[str], timeframe: str = '1d') -> pd.DataFrame:
    """Fetch OHLCV data from crypto exchange via ccxt.
    
    Returns DataFrame with columns: [date, pair, open, high, low, close, volume]
    """

def fetch_onchain_metrics(pair: str) -> dict:
    """Fetch on-chain metrics (active addresses, tx volume, NVT).
    
    Returns dict with on-chain data.
    """
```

**Tests:**
- Test fetch_ohlcv returns correct structure
- Test fetch_ohlcv handles invalid pairs
- Test fetch_onchain_metrics returns valid data

---

### Task 4: Sentiment Data Fetcher

**Files:**
- Create: `src/data/sentiment.py`
- Create: `tests/test_data.py` (add tests)

**Interfaces:**
```python
def fetch_twitter_sentiment(symbol: str, days: int = 30) -> pd.DataFrame:
    """Fetch Twitter sentiment for symbol.
    
    Returns DataFrame with columns: [date, symbol, sentiment_score, tweet_count]
    """

def fetch_reddit_sentiment(symbol: str, days: int = 30) -> pd.DataFrame:
    """Fetch Reddit sentiment for symbol.
    
    Returns DataFrame with columns: [date, symbol, sentiment_score, post_count]
    """

def compute_sentiment_score(texts: list[str]) -> float:
    """Compute sentiment score using VADER.
    
    Returns float between -1 (bearish) and +1 (bullish).
    """
```

**Tests:**
- Test compute_sentiment_score returns correct range
- Test sentiment score for positive/negative text

---

### Task 5: Database Layer

**Files:**
- Create: `src/data/database.py`
- Create: `tests/test_data.py` (add tests)

**Interfaces:**
```python
def init_db(db_path: str = "trading_data.db") -> sqlite3.Connection:
    """Initialize database with tables for OHLCV, features, signals."""

def save_ohlcv(data: pd.DataFrame, asset_type: str) -> None:
    """Save OHLCV data to database."""

def load_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Load OHLCV data from database."""

def save_features(features: pd.DataFrame, symbol: str) -> None:
    """Save computed features to database."""

def save_backtest_results(results: dict) -> None:
    """Save backtest results to database."""
```

**Schema:**
```sql
CREATE TABLE ohlcv (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    date DATE NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume INTEGER,
    asset_type TEXT,  -- 'stock' or 'crypto'
    UNIQUE(symbol, date)
);

CREATE TABLE features (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    date DATE NOT NULL,
    feature_name TEXT NOT NULL,
    value REAL,
    UNIQUE(symbol, date, feature_name)
);

CREATE TABLE backtest_results (
    id INTEGER PRIMARY KEY,
    strategy TEXT NOT NULL,
    run_date DATETIME,
    sharpe REAL, sortino REAL, max_dd REAL,
    win_rate REAL, profit_factor REAL,
    parameters TEXT  -- JSON
);
```

---

## Phase 2: Feature Engineering (Week 2)

### Task 6: Momentum Features

**Files:**
- Create: `src/features/momentum.py`
- Create: `tests/test_features.py`

**Interfaces:**
```python
def compute_returns(prices: pd.Series, periods: list[int]) -> pd.DataFrame:
    """Compute returns for multiple periods.
    
    Returns DataFrame with columns: [return_1d, return_5d, return_20d, ...]
    """

def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI (Relative Strength Index)."""

def compute_macd(prices: pd.Series) -> pd.DataFrame:
    """Compute MACD (Moving Average Convergence Divergence).
    
    Returns DataFrame with columns: [macd, signal, histogram]
    """

def compute_roc(prices: pd.Series, period: int = 12) -> pd.Series:
    """Compute Rate of Change."""
```

**Financial Justification:**
- Returns: Price persistence, trend continuation (Jegadeesh & Titman, 1993)
- RSI: Momentum oscillator, overbought/oversold
- MACD: Trend-following momentum indicator
- ROC: Speed of price change

---

### Task 7: Mean Reversion Features

**Files:**
- Create: `src/features/mean_reversion.py`
- Create: `tests/test_features.py` (add tests)

**Interfaces:**
```python
def compute_zscore(prices: pd.Series, window: int = 20) -> pd.Series:
    """Compute Z-score (distance from mean in standard deviations)."""

def compute_bollinger_bands(prices: pd.Series, window: int = 20) -> pd.DataFrame:
    """Compute Bollinger Bands.
    
    Returns DataFrame with columns: [upper, middle, lower, percent_b]
    """

def compute_distance_from_ma(prices: pd.Series, window: int = 50) -> pd.Series:
    """Compute distance from moving average as percentage."""
```

**Financial Justification:**
- Z-score: Mean reversion, prices revert to historical mean
- Bollinger %B: Position within bands, mean reversion signal
- Distance from MA: Deviation from trend, reversion opportunity

---

### Task 8: Volatility Features

**Files:**
- Create: `src/features/volatility.py`
- Create: `tests/test_features.py` (add tests)

**Interfaces:**
```python
def compute_historical_volatility(prices: pd.Series, window: int = 20) -> pd.Series:
    """Compute historical volatility (annualized standard deviation)."""

def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Average True Range."""

def compute_garch_volatility(returns: pd.Series) -> pd.Series:
    """Compute GARCH(1,1) volatility forecast."""
```

**Financial Justification:**
- Historical vol: Volatility clustering, risk measure
- ATR: Volatility range, position sizing
- GARCH: Conditional volatility, vol forecasting

---

### Task 9: Volume Features

**Files:**
- Create: `src/features/volume.py`
- Create: `tests/test_features.py` (add tests)

**Interfaces:**
```python
def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute On-Balance Volume."""

def compute_vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute Volume-Weighted Average Price."""

def compute_volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Compute volume ratio (current / average)."""
```

**Financial Justification:**
- OBV: Volume precedes price, accumulation/distribution
- VWAP: Institutional benchmark, fair value
- Volume ratio: Unusual volume signals institutional activity

---

### Task 10: Sentiment Features

**Files:**
- Create: `src/features/sentiment.py`
- Create: `tests/test_features.py` (add tests)

**Interfaces:**
```python
def compute_sentiment_moving_average(sentiment: pd.Series, window: int = 7) -> pd.Series:
    """Compute sentiment moving average."""

def compute_sentiment_momentum(sentiment: pd.Series, window: int = 5) -> pd.Series:
    """Compute sentiment momentum (change in sentiment)."""

def compute_fear_greed_index(sentiment: pd.Series, volatility: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute custom fear/greed index."""
```

**Financial Justification:**
- Sentiment MA: Smoothed sentiment signal
- Sentiment momentum: Sentiment shifts precede price moves
- Fear/greed: Contrarian indicator (extreme fear = buy, extreme greed = sell)

---

## Phase 3: ML Models (Week 3-4)

### Task 11: Walk-Forward Validation Framework

**Files:**
- Create: `src/models/walk_forward.py`
- Create: `tests/test_models.py`

**Interfaces:**
```python
def create_walk_forward_splits(data: pd.DataFrame, train_years: int = 2, test_months: int = 6) -> list[tuple]:
    """Create walk-forward validation splits.
    
    Returns list of (train_start, train_end, test_start, test_end) tuples.
    """

def walk_forward_validate(model, X: pd.DataFrame, y: pd.Series, splits: list) -> dict:
    """Run walk-forward validation.
    
    Returns dict with predictions and metrics per fold.
    """
```

**Implementation:**
- Train on 2 years of data
- Test on next 6 months
- Roll forward by 6 months
- Collect predictions from all folds

---

### Task 12: XGBoost Model

**Files:**
- Create: `src/models/xgboost_model.py`
- Create: `tests/test_models.py` (add tests)

**Interfaces:**
```python
class XGBoostModel:
    def __init__(self, params: dict = None):
        """Initialize XGBoost model with default params."""
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train model on features and target."""
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate predictions."""
    
    def get_feature_importance(self) -> pd.Series:
        """Get feature importance scores."""
```

**Default Params:**
```python
{
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0
}
```

---

### Task 13: LightGBM Model

**Files:**
- Create: `src/models/lightgbm_model.py`
- Create: `tests/test_models.py` (add tests)

**Interfaces:**
```python
class LightGBMModel:
    def __init__(self, params: dict = None):
        """Initialize LightGBM model with default params."""
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train model on features and target."""
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate predictions."""
    
    def get_feature_importance(self) -> pd.Series:
        """Get feature importance scores."""
```

---

### Task 14: Neural Network Model

**Files:**
- Create: `src/models/neural_net.py`
- Create: `tests/test_models.py` (add tests)

**Interfaces:**
```python
class NeuralNetModel:
    def __init__(self, input_dim: int, hidden_dims: list[int] = [64, 32]):
        """Initialize neural network."""
    
    def train(self, X: pd.DataFrame, y: pd.Series, epochs: int = 100) -> None:
        """Train model on features and target."""
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate predictions."""
```

**Architecture:**
```
Input (50+ features) → Dense(64) → ReLU → Dropout(0.3)
                   → Dense(32) → ReLU → Dropout(0.2)
                   → Dense(1) → Sigmoid
```

---

## Phase 4: Strategies (Week 5)

### Task 15: Momentum Strategy

**Files:**
- Create: `src/strategy/momentum.py`
- Create: `tests/test_strategy.py`

**Interfaces:**
```python
class MomentumStrategy:
    def __init__(self, lookback_months: int = 12, skip_months: int = 1):
        """Initialize momentum strategy."""
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate momentum signals.
        
        Returns Series with signal strength for each asset.
        Positive = long, negative = short, 0 = no position.
        """
    
    def get_positions(self, signals: pd.Series, capital: float) -> dict:
        """Convert signals to positions with position sizing."""
```

**Logic:**
- Compute 12-month returns minus most recent month
- Rank assets by momentum
- Long top 20%, short bottom 20%
- Equal weight within each group

---

### Task 16: Mean Reversion Strategy

**Files:**
- Create: `src/strategy/mean_reversion.py`
- Create: `tests/test_strategy.py` (add tests)

**Interfaces:**
```python
class MeanReversionStrategy:
    def __init__(self, z_threshold: float = 2.0, exit_threshold: float = 0.5):
        """Initialize mean reversion strategy."""
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate mean reversion signals.
        
        Buy when z-score < -threshold, sell when z-score > threshold.
        Exit when z-score crosses exit_threshold.
        """
```

**Logic:**
- Compute Z-score (20-day)
- Buy when Z < -2.0 (oversold)
- Sell when Z > 2.0 (overbought)
- Exit when Z crosses ±0.5

---

### Task 17: Statistical Arbitrage Strategy

**Files:**
- Create: `src/strategy/stat_arb.py`
- Create: `tests/test_strategy.py` (add tests)

**Interfaces:**
```python
class StatArbStrategy:
    def __init__(self, z_threshold: float = 2.0, half_life_threshold: float = 30):
        """Initialize statistical arbitrage strategy."""
    
    def find_cointegrated_pairs(self, data: pd.DataFrame) -> list[tuple]:
        """Find cointegrated pairs using Engle-Granger test."""
    
    def compute_spread(self, pair: tuple, data: pd.DataFrame) -> pd.Series:
        """Compute spread between cointegrated pair."""
    
    def generate_signals(self, spread: pd.Series) -> pd.Series:
        """Generate trading signals based on spread."""
```

**Logic:**
- Test all pairs for cointegration (Engle-Granger)
- Compute spread (residual from regression)
- Trade when spread > 2σ
- Exit when spread reverts to mean

---

### Task 18: Regime Detection

**Files:**
- Create: `src/strategy/regime.py`
- Create: `tests/test_strategy.py` (add tests)

**Interfaces:**
```python
class RegimeDetector:
    def __init__(self, n_regimes: int = 3):
        """Initialize regime detector with HMM."""
    
    def fit(self, data: pd.DataFrame) -> None:
        """Fit HMM on market data."""
    
    def detect_regime(self, data: pd.DataFrame) -> str:
        """Detect current market regime.
        
        Returns: "bull", "bear", or "sideways"
        """
    
    def get_regime_probabilities(self, data: pd.DataFrame) -> dict:
        """Get probability of each regime."""
```

**Logic:**
- Features: returns, volatility, correlation
- HMM with 3 states: bull, bear, sideways
- Switch strategy allocation based on regime

---

### Task 19: Portfolio Manager

**Files:**
- Create: `src/strategy/portfolio.py`
- Create: `tests/test_strategy.py` (add tests)

**Interfaces:**
```python
class PortfolioManager:
    def __init__(self, strategies: list, allocation: dict):
        """Initialize portfolio manager with strategies."""
    
    def allocate_capital(self, regime: str) -> dict:
        """Allocate capital to strategies based on regime."""
    
    def compute_positions(self, signals: dict, capital: float) -> dict:
        """Compute final positions with position sizing."""
    
    def apply_kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Compute optimal position size using Kelly criterion."""
```

**Logic:**
- Allocate capital based on regime
- Apply Kelly criterion for position sizing
- Diversify across strategies and assets

---

## Phase 5: Backtesting (Week 5-6)

### Task 20: Backtesting Engine

**Files:**
- Create: `src/backtest/engine.py`
- Create: `tests/test_backtest.py`

**Interfaces:**
```python
class BacktestEngine:
    def __init__(self, data: pd.DataFrame, strategy, initial_capital: float = 100000):
        """Initialize backtesting engine."""
    
    def run(self) -> dict:
        """Run backtest.
        
        Returns dict with:
        - equity_curve: pd.Series
        - trades: list of trade dicts
        - metrics: dict of performance metrics
        """
    
    def process_market_event(self, date: str) -> None:
        """Process market data event."""
    
    def generate_orders(self, signals: pd.Series) -> list:
        """Generate orders from signals."""
    
    def execute_orders(self, orders: list) -> list:
        """Execute orders with transaction costs."""
```

**Architecture:**
- Event-driven: Market → Signal → Order → Fill
- Process events chronologically
- Track portfolio state at each step

---

### Task 21: Transaction Cost Model

**Files:**
- Create: `src/backtest/costs.py`
- Create: `tests/test_backtest.py` (add tests)

**Interfaces:**
```python
def calculate_commission(trade_value: float, asset_type: str) -> float:
    """Calculate commission cost."""

def calculate_slippage(trade_value: float, volume: float, asset_type: str) -> float:
    """Calculate slippage cost."""

def calculate_market_impact(trade_value: float, volume: float, volatility: float) -> float:
    """Calculate market impact cost."""

def calculate_total_costs(trade_value: float, volume: float, asset_type: str, volatility: float) -> float:
    """Calculate total transaction costs."""
```

**Cost Model:**
```
Stocks:  commission (0.1%) + slippage (0.05%) + market impact
Crypto:  commission (0.1%) + slippage (0.2%) + market impact
Market impact = f(trade_size / ADV, volatility)
```

---

### Task 22: Performance Metrics

**Files:**
- Create: `src/backtest/metrics.py`
- Create: `tests/test_backtest.py` (add tests)

**Interfaces:**
```python
def compute_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Compute annualized Sharpe ratio."""

def compute_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Compute Sortino ratio (downside risk only)."""

def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """Compute maximum drawdown."""

def compute_calmar_ratio(returns: pd.Series, max_dd: float) -> float:
    """Compute Calmar ratio (return / max drawdown)."""

def compute_win_rate(trades: list) -> float:
    """Compute win rate from trade list."""

def compute_profit_factor(trades: list) -> float:
    """Compute profit factor (gross profit / gross loss)."""

def compute_all_metrics(equity_curve: pd.Series, trades: list) -> dict:
    """Compute all performance metrics."""
```

---

## Phase 6: Visualization (Week 6)

### Task 23: Static Charts

**Files:**
- Create: `src/visualization/charts.py`
- Create: `tests/test_visualization.py`

**Interfaces:**
```python
def plot_equity_curve(equity_curve: pd.Series, benchmark: pd.Series = None) -> None:
    """Plot equity curve with optional benchmark."""

def plot_drawdown(equity_curve: pd.Series) -> None:
    """Plot drawdown chart."""

def plot_monthly_returns(returns: pd.DataFrame) -> None:
    """Plot monthly returns heatmap."""

def plot_feature_importance(importance: pd.Series) -> None:
    """Plot feature importance bar chart."""

def plot_regime_timeline(regimes: pd.Series, prices: pd.Series) -> None:
    """Plot regime detection timeline overlaid on price."""
```

---

### Task 24: Streamlit Dashboard

**Files:**
- Create: `src/visualization/dashboard.py`
- Create: `tests/test_visualization.py` (add tests)

**Interfaces:**
```python
def create_dashboard(backtest_results: dict) -> None:
    """Create interactive Streamlit dashboard.
    
    Pages:
    1. Overview: KPIs, equity curve, drawdown
    2. Strategy Comparison: side-by-side metrics
    3. Feature Analysis: importance, correlations
    4. Trade Analysis: individual trades, win/loss
    5. Regime Analysis: regime timeline, performance by regime
    """
```

---

## Phase 7: Documentation (Week 6-7)

### Task 25: Alpha Thesis

**Files:**
- Create: `docs/alpha-thesis.md`

**Content:**
- Market inefficiency being exploited
- Why the strategy should work (economic rationale)
- Historical evidence
- Risk factors
- Expected performance

---

### Task 26: Research Report

**Files:**
- Create: `docs/research-report.md`

**Content:**
1. Executive Summary
2. Methodology
3. Data Description
4. Feature Engineering
5. Model Selection
6. Backtest Results
7. Risk Analysis
8. Limitations
9. Conclusion

---

## Phase 8: Polish & Deploy (Week 7-8)

### Task 27: Tests & CI

**Files:**
- Create: `.github/workflows/ci.yml`
- Update: all test files

**Steps:**
1. Run all tests
2. Fix any failures
3. Add CI pipeline
4. Commit

---

### Task 28: Final Documentation

**Files:**
- Update: `README.md`
- Create: `docs/architecture.md`

**Steps:**
1. Update README with complete documentation
2. Add architecture diagram
3. Add setup instructions
4. Commit

---

## Summary

**Total Tasks:** 28
**Estimated Time:** 6-8 weeks
**Key Milestones:**
- Week 2: Data pipeline complete
- Week 4: ML models trained
- Week 5: Strategies implemented
- Week 6: Dashboard and report
- Week 8: Portfolio-ready

**What You'll Learn:**
- Financial data pipeline (stocks, crypto, sentiment)
- Feature engineering for trading
- Machine learning for finance
- Event-driven backtesting
- Portfolio management

**Portfolio Impact:**
- Deep understanding of quantitative trading
- Production-grade backtesting system
- Alternative data integration
- Professional research report
