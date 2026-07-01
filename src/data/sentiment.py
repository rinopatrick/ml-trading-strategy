from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


_analyzer = SentimentIntensityAnalyzer()


def compute_sentiment_score(texts: list[str]) -> float:
    """Compute sentiment score using VADER.

    Returns float between -1 (bearish) and +1 (bullish).
    """
    if not texts:
        return 0.0
    scores = [_analyzer.polarity_scores(text)["compound"] for text in texts]
    return sum(scores) / len(scores)


def fetch_twitter_sentiment(symbol: str, days: int = 30) -> pd.DataFrame:
    """Fetch Twitter sentiment for symbol.

    Returns DataFrame with columns: [date, symbol, sentiment_score, tweet_count]

    NOTE: Placeholder implementation returning synthetic data.
    Replace with real Twitter API integration when credentials available.
    """
    dates = pd.date_range(end=datetime.now(timezone.utc).date(), periods=days, freq="D")
    rng = np.random.default_rng(hash(symbol) % 2**31)
    scores = rng.uniform(-0.3, 0.5, size=days)
    counts = rng.integers(50, 500, size=days)

    return pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "sentiment_score": scores,
        "tweet_count": counts,
    })


def fetch_reddit_sentiment(symbol: str, days: int = 30) -> pd.DataFrame:
    """Fetch Reddit sentiment for symbol.

    Returns DataFrame with columns: [date, symbol, sentiment_score, post_count]

    NOTE: Placeholder implementation returning synthetic data.
    Replace with real Reddit API integration when credentials available.
    """
    dates = pd.date_range(end=datetime.now(timezone.utc).date(), periods=days, freq="D")
    rng = np.random.default_rng(hash(symbol) % 2**31)
    scores = rng.uniform(-0.3, 0.5, size=days)
    counts = rng.integers(20, 300, size=days)

    return pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "sentiment_score": scores,
        "post_count": counts,
    })
