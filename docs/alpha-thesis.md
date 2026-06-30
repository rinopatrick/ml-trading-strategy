# Alpha Thesis

This document explains the economic rationale behind the ML trading strategy — why we believe it can generate consistent risk-adjusted returns.

## Market Inefficiencies Exploited

### 1. Momentum Anomaly

Stocks that have performed well over the past 3–12 months tend to continue outperforming over the next 1–12 months.

**Academic basis:**
- Jegadeesh & Titman (1993) documented that momentum strategies yield ~1% per month over 3–12 month horizons
- Carhart (1997) added momentum as a fourth factor in asset pricing
- The anomaly persists across asset classes, geographies, and time periods

**Economic rationale:**
- **Investor underreaction:** Information diffuses slowly through the market; prices adjust gradually rather than instantly
- **Herding behavior:** Investors follow trends, amplifying initial price moves
- **Disposition effect:** Investors sell winners too early and hold losers too long, creating predictable drift

**How we exploit it:**
- Rank stocks by 12-month return (skipping the most recent month to avoid reversal)
- Go long top decile, short bottom decile
- Machine learning models capture non-linear momentum patterns that simple ranking misses

### 2. Mean Reversion

Prices that deviate significantly from their historical mean tend to revert, especially over short time horizons.

**Academic basis:**
- De Bondt & Thaler (1985): long-term reversals over 3–5 years
- Lehmann (1990): short-term reversals over 1–4 weeks
- Poterba & Summers (1988): mean reversion in aggregate market indices

**Economic rationale:**
- **Overreaction:** Investors overreact to news, pushing prices beyond fundamental value
- **Market microstructure:** Order flow imbalances create temporary dislocations
- **Liquidity provision:** Market makers provide liquidity at prices that revert

**How we exploit it:**
- Identify stocks that have deviated >2 standard deviations from rolling mean
- Use RSI, Bollinger Bands, and z-scores as entry signals
- ML models learn the optimal reversion speed and entry/exit timing

### 3. Statistical Arbitrage (Pairs Trading)

Cointegrated asset pairs maintain a long-term equilibrium relationship; temporary divergences create market-neutral trading opportunities.

**Academic basis:**
- Gatev, Goetzmann & Rouwenhorst (2006): pairs trading yields ~11% annually
- Vidyamurthy (2004): cointegration framework for pairs selection
- Engle & Granger (1987): cointegration methodology

**Economic rationale:**
- **Common economic factors:** Firms in the same industry respond similarly to macro shocks
- **Temporary supply/demand imbalances:** One asset in a pair may be temporarily mispriced
- **Market neutral:** Profits are independent of market direction

**How we exploit it:**
- Identify cointegrated pairs using Engle-Granger and Johansen tests
- Trade the spread when it deviates from equilibrium
- ML models dynamically adjust the hedge ratio and entry/exit thresholds

### 4. Regime Switching

Markets cycle between distinct regimes (bull, bear, sideways) with different risk/return profiles.

**Academic basis:**
- Hamilton (1989): regime-switching models for GDP and asset returns
- Ang & Bekaert (2002): international regime-switching models
- Guidolin & Timmermann (2007): asset allocation under regime switching

**Economic rationale:**
- **Business cycles:** Economic expansions and contractions create distinct market environments
- **Monetary policy:** Interest rate regimes affect equity valuations
- **Volatility clustering:** High-volatility periods tend to persist (Mandelbrot, 1963)

**How we exploit it:**
- Hidden Markov Models detect the current market regime from observed data
- Strategy allocation adapts: momentum in trending markets, mean reversion in range-bound markets
- Risk exposure scales with regime confidence

## Why This Strategy Should Work

### 1. Robust Academic Foundation

Every component is grounded in peer-reviewed research. The anomalies we exploit have been documented across:
- Multiple decades of data
- Different geographies (US, Europe, Asia)
- Multiple asset classes (equities, futures, currencies)

### 2. Behavioral Finance Edge

Investor biases are structural, not cyclical. As long as humans (or human-designed algorithms) exhibit:
- Anchoring to past prices
- Loss aversion and the disposition effect
- Herding and social proof
- Overconfidence in predictions

...the patterns we exploit will persist. These biases are hardwired into human psychology.

### 3. Alternative Data Integration

Sentiment analysis from news and social media provides signal beyond price and volume:
- **News sentiment:** Market reactions to earnings, M&A, macro events
- **Social media:** Retail investor sentiment and momentum
- **Analyst revisions:** Professional opinion changes lead price moves

### 4. Strategy Diversification

Running four independent strategies reduces single-strategy risk:
- Momentum and mean reversion are negatively correlated in some regimes
- Pairs trading is market-neutral, hedging directional exposure
- Regime switching dynamically allocates based on conditions

### 5. Adaptive Regime Detection

Unlike static strategies, this system adapts to changing market conditions:
- HMM detects regime transitions from observable data (returns, volatility, volume)
- Strategy weights shift based on regime probabilities
- Risk exposure scales dynamically

## Risk Factors

### 1. Overfitting

**Risk:** Models may learn noise in training data rather than genuine patterns.

**Mitigation:**
- Walk-forward validation with out-of-sample testing
- Regularization (L1/L2) to prevent over-parameterization
- Ensemble methods to reduce variance
- Performance monitoring in paper trading before live deployment

### 2. Regime Change

**Risk:** Historical relationships may break down if market dynamics shift structurally.

**Mitigation:**
- Regime detection adapts strategy allocation
- Maximum drawdown limits trigger de-risking
- Regular model retraining on recent data
- Circuit breakers for extreme market events

### 3. Transaction Costs

**Risk:** High-frequency rebalancing erodes theoretical profits.

**Mitigation:**
- Signal decay analysis to optimize holding periods
- Transaction cost modeling in backtests
- Minimum signal threshold before trading
- Position sizing accounts for expected costs

### 4. Liquidity Constraints

**Risk:** Some assets may have limited liquidity, especially during stress.

**Mitigation:**
- Universe filtering by average daily volume
- Position size limits based on ADV percentage
- Liquidity scoring in the stock selection model
- Gradual position building to reduce market impact

### 5. Black Swan Events

**Risk:** Extreme events (crashes, pandemics, geopolitical shocks) are not captured in historical training data.

**Mitigation:**
- Tail risk hedging via options or VIX exposure
- Maximum portfolio leverage limits
- Stop-loss orders at position and portfolio level
- Crisis alpha allocation (trend-following overlay)

## Expected Performance Targets

| Metric | Target | Rationale |
|--------|--------|-----------|
| Sharpe Ratio | > 1.5 | Comparable to top-tier quantitative hedge funds |
| Maximum Drawdown | < 20% | Active risk management and regime adaptation |
| Win Rate | > 55% | Slight but persistent statistical edge |
| Annual Return | 15–25% | After transaction costs and slippage |
| Calmar Ratio | > 1.0 | Return exceeds max drawdown |
| Sortino Ratio | > 2.0 | Downside risk is well-controlled |

**Benchmark comparison:**
- S&P 500 long-term average: ~10% annual return, Sharpe ~0.4
- Typical quant fund: Sharpe 1.0–2.0
- This strategy targets the upper range of quant fund performance

## Academic References

1. Jegadeesh, N., & Titman, S. (1993). "Returns to Buying Winners and Selling Losers." *Journal of Finance*, 48(1), 65–91.
2. Carhart, M. (1997). "On Persistence in Mutual Fund Performance." *Journal of Finance*, 52(1), 57–82.
3. De Bondt, W., & Thaler, R. (1985). "Does the Stock Market Overreact?" *Journal of Finance*, 40(3), 793–805.
4. Lehmann, B. (1990). "Fads, Martingales, and Market Efficiency." *Quarterly Journal of Economics*, 105(1), 1–28.
5. Gatev, E., Goetzmann, W., & Rouwenhorst, K. (2006). "Pairs Trading: Performance of a Relative-Value Arbitrage Rule." *Review of Financial Studies*, 19(3), 797–827.
6. Engle, R., & Granger, C. (1987). "Co-Integration and Error Correction." *Econometrica*, 55(2), 251–276.
7. Hamilton, J. (1989). "A New Approach to the Economic Analysis of Nonstationary Time Series." *Econometrica*, 57(2), 357–384.
8. Ang, A., & Bekaert, G. (2002). "International Asset Allocation with Regime Shifts." *Review of Financial Studies*, 15(4), 1137–1187.
9. Mandelbrot, B. (1963). "The Variation of Certain Speculative Prices." *Journal of Business*, 36(4), 394–419.
10. Poterba, J., & Summers, L. (1988). "Mean Reversion in Stock Prices." *Journal of Financial Economics*, 22(1), 27–59.

## Conclusion

This strategy combines multiple, well-documented market inefficiencies with modern machine learning techniques. The economic rationale is sound: behavioral biases create persistent patterns, regime switching enables adaptive allocation, and strategy diversification reduces single-source risk.

The key risks — overfitting, regime change, and transaction costs — are addressed through rigorous validation, adaptive models, and realistic cost modeling. If the backtested performance translates to live trading (a significant "if"), this strategy can deliver risk-adjusted returns comparable to institutional quantitative funds.

**Next steps:** Validate these claims through walk-forward backtesting, paper trading, and continuous performance monitoring.
