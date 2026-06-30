import ccxt
import pandas as pd


def fetch_ohlcv(exchange: str, pairs: list[str], timeframe: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV data from crypto exchange via ccxt.

    Returns DataFrame with columns: [date, pair, open, high, low, close, volume]
    """
    ex_class = getattr(ccxt, exchange, None)
    if ex_class is None:
        raise ValueError(f"Unknown exchange: {exchange}")

    ex = ex_class()
    frames = []

    for pair in pairs:
        try:
            raw = ex.fetch_ohlcv(pair, timeframe=timeframe)
        except ccxt.BadSymbol:
            continue
        except ccxt.NetworkError as exc:
            raise ConnectionError(f"Network error fetching {pair}: {exc}") from exc

        if not raw:
            continue

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.tz_localize(None)
        df["pair"] = pair
        frames.append(df[["date", "pair", "open", "high", "low", "close", "volume"]])

    if not frames:
        return pd.DataFrame(columns=["date", "pair", "open", "high", "low", "close", "volume"])

    return pd.concat(frames, ignore_index=True)


def fetch_onchain_metrics(pair: str) -> dict:
    """Fetch on-chain metrics (active addresses, tx volume, NVT).

    Returns dict with on-chain data. Placeholder implementation —
    real data would come from Glassnode / CoinMetrics / etc.
    """
    # On-chain metrics require a paid API (Glassnode, CoinMetrics, etc.).
    # This returns a skeleton dict so downstream code can be built and tested.
    base = pair.split("/")[0] if "/" in pair else pair
    return {
        "pair": pair,
        "asset": base,
        "active_addresses": None,
        "tx_volume_usd": None,
        "nvt_ratio": None,
    }
