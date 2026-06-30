import pandas as pd
import numpy as np


def compute_historical_volatility(prices: pd.Series, window: int = 20) -> pd.Series:
    """Compute historical volatility (annualized standard deviation of log returns).

    Volatility = rolling_std(log_returns) * sqrt(252)

    Args:
        prices: Close prices (ordered chronologically).
        window: Look-back window for rolling std (default 20).

    Returns:
        Series of annualized volatility values, same index as *prices*.
    """
    log_returns = np.log(prices / prices.shift(1))
    rolling_std = log_returns.rolling(window=window).std()
    return rolling_std * np.sqrt(252)


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Average True Range (ATR).

    True Range = max of:
      - high - low
      - abs(high - previous close)
      - abs(low - previous close)

    ATR = EMA of True Range with span = period.

    Args:
        high: High prices (ordered chronologically).
        low: Low prices (ordered chronologically).
        close: Close prices (ordered chronologically).
        period: ATR period (default 14).

    Returns:
        Series of ATR values, same index as *close*.
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(span=period, adjust=False).mean()


def compute_garch_volatility(returns: pd.Series) -> pd.Series:
    """Compute GARCH(1,1) volatility forecast.

    Fits a GARCH(1,1) model to the return series and returns conditional
    volatility (annualized by sqrt(252)).

    Args:
        returns: Simple returns (not log returns), ordered chronologically.

    Returns:
        Series of annualized conditional volatility, same index as *returns*.

    Raises:
        ImportError: If the ``arch`` package is not installed.
        ValueError: If *returns* has fewer than 50 observations.
    """
    from arch import arch_model

    clean = returns.dropna()
    if len(clean) < 50:
        raise ValueError(
            f"GARCH requires at least 50 observations, got {len(clean)}"
        )

    model = arch_model(clean * 100, vol="Garch", p=1, q=1, dist="normal", rescale=False)
    result = model.fit(disp="off")
    conditional_vol = result.conditional_volatility / 100 * np.sqrt(252)

    return conditional_vol.reindex(returns.index)
