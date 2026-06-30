import pandas as pd
import yfinance as yf


def fetch_ohlcv(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance.

    Returns DataFrame with columns: [date, symbol, open, high, low, close, volume]
    """
    frames = []
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, auto_adjust=False)
        if df.empty:
            continue
        df.index.name = df.index.name or "Date"
        df = df.reset_index()
        df = df.rename(columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        })
        df["symbol"] = symbol
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        frames.append(df[["date", "symbol", "open", "high", "low", "close", "volume"]])

    if not frames:
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])

    return pd.concat(frames, ignore_index=True)


def fetch_fundamentals(symbols: list[str]) -> pd.DataFrame:
    """Fetch fundamental data (P/E, market cap, etc.).

    Returns DataFrame with columns: [symbol, pe_ratio, market_cap, ...]
    """
    rows = []
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        rows.append({
            "symbol": symbol,
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "price_to_book": info.get("priceToBook"),
            "profit_margin": info.get("profitMargins"),
            "revenue": info.get("totalRevenue"),
            "beta": info.get("beta"),
        })

    return pd.DataFrame(rows)
