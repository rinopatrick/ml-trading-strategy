import pandas as pd
import numpy as np


def compute_sentiment_moving_average(sentiment: pd.Series, window: int = 7) -> pd.Series:
    """Compute sentiment moving average.

    Args:
        sentiment: Sentiment scores (ordered chronologically).
        window: Look-back window for rolling mean (default 7).

    Returns:
        Series of moving-average sentiment values, same index as *sentiment*.
    """
    return sentiment.rolling(window=window).mean()


def compute_sentiment_momentum(sentiment: pd.Series, window: int = 5) -> pd.Series:
    """Compute sentiment momentum (change in sentiment).

    Momentum = current sentiment - sentiment *window* periods ago.

    Args:
        sentiment: Sentiment scores (ordered chronologically).
        window: Look-back period for momentum calculation (default 5).

    Returns:
        Series of momentum values, same index as *sentiment*.
    """
    return sentiment - sentiment.shift(window)


def compute_fear_greed_index(
    sentiment: pd.Series,
    volatility: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Compute custom fear/greed index.

    Combines three normalised inputs into a single index:
      - Sentiment: higher sentiment → greed (positive contribution).
      - Volatility: higher volatility → fear (negative contribution).
      - Volume: higher volume amplifies the current signal direction.

    Each component is z-score normalised over the full series.  The final
    index is ``sentiment_z - volatility_z``, scaled by a volume factor
    ``1 + 0.5 * volume_z`` (clamped to avoid extreme multipliers), then
    rescaled to [0, 100] via min-max normalisation.

    Args:
        sentiment: Sentiment scores.
        volatility: Realised or implied volatility values.
        volume: Trading volume.

    Returns:
        Series of fear/greed values in [0, 100], same index as inputs.
        0 = extreme fear, 100 = extreme greed.
    """
    def _zscore(s: pd.Series) -> pd.Series:
        mean = s.mean()
        std = s.std()
        if std == 0 or pd.isna(std):
            return pd.Series(0.0, index=s.index)
        return (s - mean) / std

    sentiment_z = _zscore(sentiment)
    volatility_z = _zscore(volatility)
    volume_z = _zscore(volume)

    raw = sentiment_z - volatility_z
    volume_factor = (1 + 0.5 * volume_z).clip(lower=0.1, upper=3.0)
    raw = raw * volume_factor

    raw_min = raw.min()
    raw_max = raw.max()
    if raw_max == raw_min:
        return pd.Series(50.0, index=sentiment.index)

    return (raw - raw_min) / (raw_max - raw_min) * 100
