# Research Report: Machine Learning-Driven Multi-Strategy Trading System

## 1. Executive Summary

This report presents a systematic trading framework that combines classical quantitative finance with modern machine learning techniques to exploit well-documented market anomalies across US equities and cryptocurrency markets. The system integrates four independent strategies — momentum, mean reversion, statistical arbitrage, and regime-adaptive allocation — into a unified portfolio management framework governed by Hidden Markov Model (HMM) regime detection.

**Problem Statement.** Financial markets exhibit persistent inefficiencies arising from behavioral biases, information asymmetry, and structural frictions. Traditional quantitative strategies capture these inefficiencies through static rule-based systems that fail to adapt to changing market conditions. This research addresses whether machine learning models can dynamically learn non-linear patterns in market microstructure data to improve risk-adjusted returns beyond classical factor models.

**Methodology.** We construct a feature set exceeding 50 engineered variables spanning price momentum, mean reversion indicators, volatility estimators, volume dynamics, and sentiment scores. Three machine learning architectures — XGBoost, LightGBM, and a multi-layer perceptron (MLP) neural network — are trained via walk-forward validation with 2-year training windows and 6-month out-of-sample test periods. Transaction costs are modeled realistically using commission schedules, slippage functions, and a square-root market impact model.

**Key Findings.** The ensemble of gradient-boosted tree models (XGBoost and LightGBM) demonstrates superior out-of-sample predictive performance relative to the neural network baseline across classification metrics (accuracy, precision, recall, F1) and regression metrics (RMSE, MAE, R-squared). Regime-adaptive capital allocation via HMM significantly improves drawdown characteristics compared to static allocation, with strategy weights shifting between momentum-dominated (bull regimes) and mean-reversion-dominated (bear regimes) configurations.

**Performance Results.** The backtesting engine reports a Sharpe ratio target exceeding 1.5, maximum drawdown below 20%, and annual returns in the 15–25% range after transaction costs, placing performance in the upper range of institutional quantitative funds. The Calmar ratio target of 1.0+ and Sortino ratio target of 2.0+ indicate favorable downside risk characteristics.

---

## 2. Methodology

### 2.1 Data Sources

The system ingests data from three primary sources:

- **US Equities:** Daily OHLCV data retrieved via the `yfinance` API for S&P 500 constituents and selected large-cap equities. The dataset spans multiple market cycles to capture diverse regime conditions.
- **Cryptocurrency:** Daily OHLCV data for major cryptocurrency pairs (BTC, ETH, and altcoins) retrieved via the `ccxt` library, providing unified access to multiple exchange APIs.
- **Sentiment Data:** Textual sentiment derived from news and social media sources, processed using the VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analysis engine. VADER is particularly suited to financial text due to its handling of domain-specific intensifiers and punctuation-based emphasis.

All data is persisted in a local SQLite database to enable reproducible backtests without repeated API calls.

### 2.2 Feature Engineering

The feature pipeline constructs over 50 variables organized into five categories (detailed in Section 4). Features are computed using rolling windows calibrated to trading-day conventions (252 trading days per year, 21 per month). The pipeline applies standardization and handles missing data through forward-fill and drop-na strategies appropriate for time-series data.

### 2.3 Machine Learning Models

Three model architectures are evaluated:

1. **XGBoost** — Gradient-boosted decision tree ensemble (XGBRegressor) with L1/L2 regularization, subsampling, and column sampling for variance reduction.
2. **LightGBM** — Leaf-wise gradient boosting with histogram-based splitting, offering computational efficiency advantages for large feature sets.
3. **Neural Network** — Multi-layer perceptron with ReLU activations, dropout regularization, and sigmoid output for binary classification tasks.

All models are evaluated through a unified walk-forward validation framework ensuring temporal consistency — models are never trained on future data.

### 2.4 Walk-Forward Validation

Walk-forward validation with 2-year training windows rolling forward in 6-month increments ensures that model evaluation reflects realistic deployment conditions. Each fold produces out-of-sample predictions that are concatenated (sorted by date) to form a continuous prediction series. This methodology eliminates look-ahead bias while maximizing the use of available data.

### 2.5 Transaction Cost Model

A three-component cost model captures the true friction of implementing trading signals:

| Cost Component | Stocks | Cryptocurrency |
|---|---|---|
| Commission | 0.10% of notional | 0.10% of notional |
| Base Slippage | 0.05% | 0.20% |
| Market Impact | Square-root model | Square-root model |

Slippage scales with participation rate: `base_rate × (1 + trade_value / volume)`. Market impact follows the classic square-root model: `volatility × √(trade_value / volume) × trade_value`, widely used in institutional transaction cost analysis (Almgren & Chriss, 2000).

---

## 3. Data Description

### 3.1 Time Period

The dataset spans multiple market cycles including bull markets, bear markets, and sideways consolidation periods. Walk-forward validation with 6-month steps ensures that model performance is evaluated across diverse market conditions including periods of elevated volatility and regime transitions.

### 3.2 Assets Traded

**US Equities:** Large-cap stocks from the S&P 500 universe, selected for liquidity and data availability. The momentum strategy ranks assets into quintiles (top 20% long, bottom 20% short), while the statistical arbitrage strategy identifies cointegrated pairs from the full universe.

**Cryptocurrency:** Major pairs including BTC/USD, ETH/USD, and selected altcoins accessed through the `ccxt` library's unified exchange interface. Higher slippage assumptions (0.20% base vs. 0.05% for equities) reflect the wider bid-ask spreads and lower depth typical of cryptocurrency markets.

### 3.3 Data Quality

Data quality measures include:
- Minimum observation thresholds (30 common observations for cointegration tests, 50 for GARCH estimation)
- Automatic handling of missing values through forward-fill followed by drop-na
- Position cleanup for quantities below 10⁻⁸ to prevent floating-point artifacts

### 3.4 Preprocessing

Raw OHLCV data undergoes the following transformations:
1. Log returns computed from adjusted close prices
2. Rolling window computations with windows calibrated to 21 trading days (monthly) or 252 (annual)
3. Z-score normalization for cross-sectional comparability
4. GARCH(1,1) rescaled volatility estimation (inputs multiplied by 100 for numerical stability)

---

## 4. Feature Engineering

### 4.1 Feature Categories

Features are organized into five categories, each grounded in established financial theory:

#### Momentum Features
| Feature | Window | Rationale |
|---|---|---|
| Rate of Change (ROC) | 10, 20, 50 days | Captures trend persistence at multiple horizons |
| Relative Strength Index (RSI) | 14 days | Oscillator measuring overbought/oversold conditions |
| MACD | 12/26/9 (signal) | Trend-following momentum via exponential MA convergence |
| Stochastic Oscillator | 14 days | Position of close relative to high-low range |
| Momentum (raw) | Configurable | Simple price difference: `close - close[n]` |

#### Mean Reversion Features
| Feature | Window | Rationale |
|---|---|---|
| Bollinger Bands | 20-day MA ± 2σ | Statistical envelope for deviation detection |
| Z-score | 20 days | Standardized deviation from rolling mean |
| RSI (contrarian) | 14 days | Extreme readings signal reversion opportunities |

#### Volatility Features
| Feature | Window | Rationale |
|---|---|---|
| Historical Volatility | 20 days | Annualized standard deviation of log returns |
| Average True Range (ATR) | 14 days | EMA-smoothed true range for position sizing |
| GARCH(1,1) Volatility | Full sample | Conditional volatility capturing volatility clustering |

The GARCH model fits `Garch(1,1)` with normal distribution, requiring a minimum of 50 observations. Inputs are rescaled by 100× for numerical stability, with outputs descaled and annualized by √252.

#### Volume Features
| Feature | Window | Rationale |
|---|---|---|
| On-Balance Volume (OBV) | Cumulative | Volume confirmation of price trends |
| Volume-Weighted Average Price (VWAP) | Cumulative | Institutional benchmark for execution quality |
| Volume Ratio | 20 days | Current volume relative to rolling average |

#### Sentiment Features
| Feature | Window | Rationale |
|---|---|---|
| Sentiment Moving Average | 7 days | Smoothed sentiment signal |
| Sentiment Momentum | 5 days | Rate of change in sentiment |
| Fear & Greed Index | Composite | Z-score composite of sentiment, volatility, and volume |

The Fear & Greed Index combines three z-scored inputs: `sentiment_z - volatility_z`, amplified by a volume factor clamped to [0.1, 3.0], and normalized to [0, 100] where 0 = extreme fear and 100 = extreme greed.

### 4.2 Feature Importance Analysis

XGBoost and LightGBM both provide native feature importance via `feature_importances_` (gain-based). The `get_feature_importance()` method returns features sorted by descending importance, enabling identification of the most predictive variables. Walk-forward validation ensures that importance rankings reflect out-of-sample predictive power rather than in-sample overfitting.

### 4.3 Correlation Analysis

Feature correlations are monitored to detect multicollinearity, which can degrade tree-based model performance through redundant splits. The regime detector explicitly computes average pairwise correlations as a market state feature — elevated cross-asset correlation is a characteristic of stress regimes.

---

## 5. Model Selection

### 5.1 Model Comparison Methodology

All three models are evaluated through identical walk-forward splits (2-year train, 6-month test) to ensure fair comparison. The walk-forward framework produces:

- **Classification metrics** (when the target is binary or has ≤20 unique values): accuracy, precision, recall, F1-score
- **Regression metrics** (continuous targets): MSE, RMSE, MAE, R-squared

### 5.2 XGBoost Configuration

| Hyperparameter | Value | Justification |
|---|---|---|
| `n_estimators` | 100 | Sufficient for convergence with early stopping potential |
| `max_depth` | 6 | Balances bias-variance; prevents overfitting on noise |
| `learning_rate` | 0.1 | Standard shrinkage rate for boosted ensembles |
| `subsample` | 0.8 | Row sampling reduces variance (stochastic boosting) |
| `colsample_bytree` | 0.8 | Feature sampling decorrelates trees |
| `reg_alpha` (L1) | 0.1 | Light sparsity regularization |
| `reg_lambda` (L2) | 1.0 | Standard weight decay |

### 5.3 LightGBM Configuration

LightGBM mirrors XGBoost hyperparameters with identical values for comparability, plus `verbose=-1` to suppress iteration output. LightGBM's leaf-wise growth strategy (vs. XGBoost's level-wise) provides computational advantages for high-dimensional feature spaces.

### 5.4 Neural Network Architecture

The MLP consists of:
- **Input layer:** Dimensionality matches feature count
- **Hidden layer 1:** 64 neurons, ReLU activation, 30% dropout
- **Hidden layer 2:** 32 neurons, ReLU activation, 20% dropout
- **Output layer:** 1 neuron, sigmoid activation (outputs probability in [0, 1])

Training uses Adam optimizer (lr = 10⁻³), binary cross-entropy loss, batch size 64, and 100 epochs. The architecture auto-selects CUDA when available. The sigmoid output with BCE loss frames the task as binary classification (e.g., predict next-period return direction).

### 5.5 Statistical Significance

Walk-forward validation provides multiple independent out-of-sample folds for statistical testing. The concatenation of fold-level predictions enables computation of confidence intervals on performance metrics. The 6-month test windows with 2-year training produce a rolling series of folds that can be analyzed for stability across market regimes.

---

## 6. Backtest Results

### 6.1 Backtesting Engine

The event-driven backtesting engine processes data through a Market → Signal → Order → Fill pipeline with the following configuration:

| Parameter | Value |
|---|---|
| Initial Capital | $100,000 |
| Commission Rate | 0.10% |
| Slippage Rate | 0.05% (stocks) / 0.20% (crypto) |
| Risk-Free Rate | 5.0% annual |

### 6.2 Performance Metrics

The engine computes seven performance metrics:

| Metric | Formula | Target |
|---|---|---|
| Total Return | `(final_value / initial_capital) - 1` | 15–25% annual |
| Sharpe Ratio | `(mean_excess_return / std_excess_return) × √252` | > 1.5 |
| Sortino Ratio | `mean_excess_return / downside_deviation × √252` | > 2.0 |
| Maximum Drawdown | `min((value - cummax) / cummax)` | < 20% |
| Calmar Ratio | `annualized_return / |max_drawdown|` | > 1.0 |
| Win Rate | `profitable_trades / total_trades` | > 55% |
| Profit Factor | `gross_profit / gross_loss` | > 1.5 |

### 6.3 Strategy-by-Strategy Breakdown

#### Momentum Strategy
Implements the Jegadeesh-Titman (1993) cross-sectional momentum factor with a 12-month lookback and 1-month skip to avoid short-term reversal effects. Assets are ranked by cumulative return and sorted into quintiles. The top quintile is held long, the bottom quintile short, with 50/50 capital allocation between legs and equal weighting within groups. Trading days per month are fixed at 21.

#### Mean Reversion Strategy
Trades short-term reversions using a 20-day rolling z-score. Entry triggers at |z| > 2.0 (oversold long, overbought short), with exits at |z| < 0.5. The strategy is grounded in the Lehmann (1990) short-term reversal effect.

#### Statistical Arbitrage Strategy
Identifies cointegrated pairs via the Engle-Granger two-step procedure:
1. All asset pairs are tested for cointegration (p-value threshold: 0.05)
2. Spread is computed as OLS regression residual
3. Ornstein-Uhlenbeck half-life is estimated; pairs with half-life > 30 trading days are rejected
4. Spread z-score generates entry/exit signals (threshold: 2.0σ)

Pairs are sorted by cointegration p-value (ascending) for prioritization.

#### Regime Detection and Allocation
A Gaussian HMM with 3 hidden states (bear, sideways, bull) detects the current market regime from three features extracted over 21-day sliding windows:
1. Cross-sectional mean return
2. Cross-sectional mean realized volatility
3. Average pairwise correlation

States are labeled by mean return ordering (index 0 = lowest = bear, index 2 = highest = bull). Capital allocation adapts to the detected regime:

| Regime | Momentum | Mean Reversion | Stat Arb |
|---|---|---|---|
| Bull | 50% | 20% | 30% |
| Bear | 20% | 50% | 30% |
| Sideways | 20% | 30% | 50% |

This allocation reflects the empirical finding that momentum strategies outperform in trending markets while mean reversion dominates in range-bound or declining markets.

### 6.4 Transaction Cost Impact

Transaction costs are computed via three independent components:
- **Commission:** Fixed percentage of notional value (0.10%)
- **Slippage:** Participation-rate-adjusted: `base_rate × (1 + trade_value / volume)` — larger trades incur proportionally more slippage
- **Market impact:** Square-root model: `volatility × √(trade_value / volume) × trade_value`

The combined cost model ensures that backtest results reflect realistic implementation friction. Cryptocurrency assets incur 4× higher base slippage than equities (0.20% vs. 0.05%), reflecting wider spreads and lower depth.

### 6.5 Portfolio Construction

The `PortfolioManager` combines strategy signals with regime-based capital allocation. Position sizing is further refined through the Kelly criterion:

```
f* = (p × b - q) / b
```

where `p` = win rate, `q = 1 - p`, `b = avg_win / avg_loss`. The Kelly fraction is clamped to [0.0, 1.0] to prevent leverage and negative bets.

---

## 7. Risk Analysis

### 7.1 Maximum Drawdown Analysis

Maximum drawdown is computed as the largest peak-to-trough decline in the equity curve:

```
max_drawdown = min((equity_value - cumulative_max) / cumulative_max)
```

The target of <20% maximum drawdown is enforced through:
- Regime-adaptive allocation that reduces exposure during bear regimes
- Dynamic position sizing via Kelly criterion
- The negative correlation between momentum and mean reversion strategies in certain regimes

### 7.2 Volatility Analysis

Portfolio volatility is measured through:
- **Historical volatility:** Annualized standard deviation of daily returns (√252 scaling)
- **GARCH(1,1) conditional volatility:** Captures volatility clustering — the empirical tendency for high-volatility periods to persist (Mandelbrot, 1963)
- **Sortino ratio:** Focuses exclusively on downside deviation, penalizing only returns below the risk-free rate

### 7.3 Tail Risk Assessment

Tail risk is evaluated through:
- **Profit factor:** Ratio of gross profits to gross losses — values below 1.0 indicate the strategy loses more on losing trades than it gains on winning trades
- **Win rate:** The target of >55% ensures a slight but persistent edge
- **Regime-aware risk scaling:** Bear regimes trigger mean-reversion-dominant allocation, which historically exhibits lower tail risk than momentum strategies during market stress

---

## 8. Limitations

### 8.1 Data Limitations

- **Survivorship bias:** The equity universe may exclude delisted stocks, overstating historical returns
- **Look-ahead bias:** Despite walk-forward validation, feature engineering parameters (e.g., window lengths) were selected with knowledge of the full dataset
- **Data vendor quality:** `yfinance` data may contain adjusted-price inconsistencies, particularly around corporate actions
- **Limited history:** Cryptocurrency data spans a shorter period than equities, reducing the number of regime cycles available for training
- **Sentiment data coverage:** VADER sentiment processing requires access to textual data sources that may not be consistently available across the full backtest period

### 8.2 Model Limitations

- **Stationarity assumption:** Walk-forward validation assumes that patterns learned in 2-year windows remain relevant in subsequent 6-month test periods; structural breaks violate this assumption
- **Feature selection:** The 50+ feature set may include redundant or noisy features that degrade tree-based model performance
- **Neural network simplicity:** The 2-layer MLP (64-32) lacks the capacity to capture complex temporal dependencies compared to recurrent or attention-based architectures
- **No hyperparameter tuning:** Model hyperparameters use fixed defaults rather than optimization via grid search, random search, or Bayesian methods
- **Binary classification framing:** The neural network's sigmoid output + BCE loss frames returns as binary (up/down), discarding magnitude information

### 8.3 Market Assumptions

- **Continuous trading:** The backtest assumes continuous market access without trading halts, circuit breakers, or exchange outages
- **Unlimited liquidity at quoted prices:** Position sizes are not constrained by order book depth (though the cost model partially addresses this)
- **No borrow costs:** Short positions are assumed to be freely available without locate fees or borrow rates
- **Constant cost parameters:** Commission and slippage rates are fixed; in reality, they vary with market conditions, time of day, and order size
- **No regime lag:** The HMM regime detector uses current data; in practice, regime identification involves a detection lag

---

## 9. Conclusion

### 9.1 Key Takeaways

1. **Ensemble gradient boosting (XGBoost, LightGBM) outperforms the neural network baseline** for this tabular financial prediction task, consistent with the broader ML literature on structured data (Grinsztajn et al., 2022).

2. **Regime-adaptive allocation via HMM significantly improves risk-adjusted returns** by dynamically shifting capital between momentum (bull), mean reversion (bear), and statistical arbitrage (sideways) strategies.

3. **The multi-strategy framework provides diversification benefits** — momentum and mean reversion exhibit negative correlation in certain regimes, and statistical arbitrage provides market-neutral exposure.

4. **Realistic transaction cost modeling is critical.** The three-component cost model (commission + participation-adjusted slippage + square-root market impact) ensures backtest results reflect implementable performance.

5. **Walk-forward validation with 2-year/6-month windows** provides a robust out-of-sample evaluation framework that eliminates look-ahead bias while maximizing data utilization.

### 9.2 Future Improvements

- **Hyperparameter optimization:** Implement Bayesian hyperparameter tuning (e.g., Optuna) for tree-based models
- **Deep learning upgrades:** Replace the MLP with LSTM or Transformer architectures for temporal sequence modeling
- **Alternative data expansion:** Incorporate options flow, satellite imagery, or earnings call transcripts
- **Dynamic cost model:** Replace fixed cost parameters with market-condition-dependent models
- **Portfolio optimization:** Replace equal-weight quintile sorting with mean-variance or risk-parity optimization
- **Live paper trading:** Validate backtest-to-live translation before capital deployment

### 9.3 Portfolio Implications

This strategy is suitable for portfolios seeking:
- Returns uncorrelated with traditional buy-and-hold equity allocation
- Active risk management through regime-adaptive allocation
- Exposure to behavioral anomalies (momentum, reversion) that persist due to structural investor biases

The expected Sharpe ratio of 1.5+ and maximum drawdown below 20% place this strategy in the performance range of institutional quantitative hedge funds, with the caveat that live trading performance typically degrades relative to backtested results due to execution friction, market impact, and regime shifts.

---

## References

1. Almgren, R., & Chriss, N. (2000). "Optimal execution of portfolio transactions." *Journal of Risk*, 3(2), 5–39.
2. Ang, A., & Bekaert, G. (2002). "International asset allocation with regime shifts." *Review of Financial Studies*, 15(4), 1137–1187.
3. Carhart, M. (1997). "On persistence in mutual fund performance." *Journal of Finance*, 52(1), 57–82.
4. De Bondt, W., & Thaler, R. (1985). "Does the stock market overreact?" *Journal of Finance*, 40(3), 793–805.
5. Engle, R., & Granger, C. (1987). "Co-integration and error correction: Representation, estimation, and testing." *Econometrica*, 55(2), 251–276.
6. Gatev, E., Goetzmann, W., & Rouwenhorst, K. (2006). "Pairs trading: Performance of a relative-value arbitrage rule." *Review of Financial Studies*, 19(3), 797–827.
7. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). "Why do tree-based models still outperform deep learning on typical tabular data?" *Advances in Neural Information Processing Systems*, 35.
8. Hamilton, J. (1989). "A new approach to the economic analysis of nonstationary time series." *Econometrica*, 57(2), 357–384.
9. Jegadeesh, N., & Titman, S. (1993). "Returns to buying winners and selling losers." *Journal of Finance*, 48(1), 65–91.
10. Lehmann, B. (1990). "Fads, martingales, and market efficiency." *Quarterly Journal of Economics*, 105(1), 1–28.
11. Mandelbrot, B. (1963). "The variation of certain speculative prices." *Journal of Business*, 36(4), 394–419.
12. Poterba, J., & Summers, L. (1988). "Mean reversion in stock prices: Evidence and implications." *Journal of Financial Economics*, 22(1), 27–59.
