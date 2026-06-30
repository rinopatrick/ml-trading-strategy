import pandas as pd
import numpy as np


def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute On-Balance Volume (OBV).

    OBV accumulates volume on up-closes and subtracts volume on down-closes.

    Args:
        close: Close prices (ordered chronologically).
        volume: Corresponding volume series.

    Returns:
        Series of OBV values, same index as *close*.
    """
    direction = np.sign(close.diff())
    direction.iloc[0] = 0
    return (volume * direction).cumsum()


def compute_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Compute Volume-Weighted Average Price (VWAP).

    VWAP = cumulative(typical_price * volume) / cumulative(volume),
    where typical_price = (high + low + close) / 3.

    Args:
        high: High prices.
        low: Low prices.
        close: Close prices.
        volume: Corresponding volume series.

    Returns:
        Series of VWAP values, same index as *close*.
    """
    typical_price = (high + low + close) / 3.0
    cumulative_tp_vol = (typical_price * volume).cumsum()
    cumulative_vol = volume.cumsum()
    return cumulative_tp_vol / cumulative_vol


def compute_volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Compute volume ratio (current / rolling average).

    A ratio > 1 means above-average volume; < 1 means below-average.

    Args:
        volume: Volume series (ordered chronologically).
        window: Rolling average look-back window (default 20).

    Returns:
        Series of volume ratios, same index as *volume*.
    """
    avg = volume.rolling(window=window).mean()
    return volume / avg
