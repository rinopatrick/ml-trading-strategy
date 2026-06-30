import pandas as pd
import numpy as np


def compute_returns(prices: pd.Series, periods: list[int]) -> pd.DataFrame:
    """Compute returns for multiple periods.

    Each column is named ``return_{period}`` and contains the percentage
    change over *period* bars.

    Args:
        prices: Close prices (ordered chronologically).
        periods: List of look-back periods in bars.

    Returns:
        DataFrame with one column per period, same index as *prices*.
    """
    result = pd.DataFrame(index=prices.index)
    for p in periods:
        result[f"return_{p}"] = prices.pct_change(periods=p)
    return result


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI (Relative Strength Index) using Wilder's smoothing.

    Args:
        prices: Close prices (ordered chronologically).
        period: Look-back window (default 14).

    Returns:
        Series of RSI values (0–100), same index as *prices*.
    """
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Compute MACD (Moving Average Convergence Divergence).

    Args:
        prices: Close prices (ordered chronologically).
        fast: Fast EMA period (default 12).
        slow: Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        DataFrame with columns ``macd``, ``signal``, ``histogram``.
    """
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram},
        index=prices.index,
    )


def compute_roc(prices: pd.Series, period: int = 12) -> pd.Series:
    """Compute Rate of Change (ROC).

    ROC = ((price - price_n_periods_ago) / price_n_periods_ago) * 100

    Args:
        prices: Close prices (ordered chronologically).
        period: Look-back window (default 12).

    Returns:
        Series of ROC values (percentage), same index as *prices*.
    """
    shifted = prices.shift(period)
    return ((prices - shifted) / shifted) * 100.0
