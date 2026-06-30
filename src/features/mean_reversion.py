import pandas as pd
import numpy as np


def compute_zscore(prices: pd.Series, window: int = 20) -> pd.Series:
    """Compute Z-score (distance from mean in standard deviations).

    Z-score = (price - rolling_mean) / rolling_std

    Args:
        prices: Close prices (ordered chronologically).
        window: Look-back window (default 20).

    Returns:
        Series of Z-score values, same index as *prices*.
    """
    rolling_mean = prices.rolling(window=window).mean()
    rolling_std = prices.rolling(window=window).std()
    return (prices - rolling_mean) / rolling_std


def compute_bollinger_bands(prices: pd.Series, window: int = 20) -> pd.DataFrame:
    """Compute Bollinger Bands.

    Middle band = rolling mean, upper/lower = mean ± 2 standard deviations.

    Args:
        prices: Close prices (ordered chronologically).
        window: Look-back window (default 20).

    Returns:
        DataFrame with columns ``upper``, ``middle``, ``lower``,
        same index as *prices*.
    """
    middle = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper = middle + 2 * std
    lower = middle - 2 * std
    return pd.DataFrame(
        {"upper": upper, "middle": middle, "lower": lower},
        index=prices.index,
    )


def compute_distance_from_ma(prices: pd.Series, window: int = 50) -> pd.Series:
    """Compute distance from moving average as percentage.

    Distance % = (price - MA) / MA * 100

    Args:
        prices: Close prices (ordered chronologically).
        window: Look-back window for the moving average (default 50).

    Returns:
        Series of percentage distance values, same index as *prices*.
    """
    ma = prices.rolling(window=window).mean()
    return ((prices - ma) / ma) * 100.0
