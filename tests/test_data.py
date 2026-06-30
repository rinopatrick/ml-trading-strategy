import os
import sqlite3
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.stock_data import fetch_ohlcv, fetch_fundamentals
from src.data.crypto_data import fetch_ohlcv as crypto_fetch_ohlcv
from src.data.crypto_data import fetch_onchain_metrics
from src.data.database import init_db, save_ohlcv, load_ohlcv, save_features, save_backtest_results
from src.data.sentiment import (
    compute_sentiment_score,
    fetch_twitter_sentiment,
    fetch_reddit_sentiment,
)


def _make_history_df():
    """Create a realistic yfinance history DataFrame."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame(
        {
            "Open": [150.0, 151.0, 152.0],
            "High": [155.0, 156.0, 157.0],
            "Low": [149.0, 150.0, 151.0],
            "Close": [153.0, 154.0, 155.0],
            "Volume": [1_000_000, 1_100_000, 1_200_000],
        },
        index=dates,
    )


def _make_info_dict():
    """Create a realistic yfinance info dict."""
    return {
        "trailingPE": 25.5,
        "forwardPE": 22.0,
        "marketCap": 2_500_000_000_000,
        "dividendYield": 0.005,
        "priceToBook": 35.0,
        "profitMargins": 0.25,
        "totalRevenue": 380_000_000_000,
        "beta": 1.2,
    }


class TestFetchOhlcv:
    @patch("src.data.stock_data.yf.Ticker")
    def test_returns_correct_structure(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_history_df()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_ohlcv(["AAPL"], "2024-01-01", "2024-01-05")

        expected_cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
        assert list(result.columns) == expected_cols
        assert len(result) == 3
        assert (result["symbol"] == "AAPL").all()

    @patch("src.data.stock_data.yf.Ticker")
    def test_handles_multiple_symbols(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_history_df()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_ohlcv(["AAPL", "MSFT"], "2024-01-01", "2024-01-05")

        assert len(result) == 6
        assert set(result["symbol"].unique()) == {"AAPL", "MSFT"}

    @patch("src.data.stock_data.yf.Ticker")
    def test_handles_missing_symbols(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_ohlcv(["INVALID"], "2024-01-01", "2024-01-05")

        assert result.empty
        assert list(result.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]

    @patch("src.data.stock_data.yf.Ticker")
    def test_one_valid_one_missing(self, mock_ticker_cls):
        def side_effect(symbol):
            m = MagicMock()
            if symbol == "AAPL":
                m.history.return_value = _make_history_df()
            else:
                m.history.return_value = pd.DataFrame()
            return m

        mock_ticker_cls.side_effect = side_effect

        result = fetch_ohlcv(["AAPL", "INVALID"], "2024-01-01", "2024-01-05")

        assert len(result) == 3
        assert (result["symbol"] == "AAPL").all()

    @patch("src.data.stock_data.yf.Ticker")
    def test_date_column_is_tz_naive(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_history_df()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_ohlcv(["AAPL"], "2024-01-01", "2024-01-05")

        assert result["date"].dt.tz is None


class TestFetchFundamentals:
    @patch("src.data.stock_data.yf.Ticker")
    def test_returns_valid_data(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.info = _make_info_dict()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_fundamentals(["AAPL"])

        assert len(result) == 1
        assert result.iloc[0]["symbol"] == "AAPL"
        assert result.iloc[0]["pe_ratio"] == 25.5
        assert result.iloc[0]["market_cap"] == 2_500_000_000_000

    @patch("src.data.stock_data.yf.Ticker")
    def test_expected_columns(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.info = _make_info_dict()
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_fundamentals(["AAPL"])

        expected = {"symbol", "pe_ratio", "forward_pe", "market_cap",
                    "dividend_yield", "price_to_book", "profit_margin",
                    "revenue", "beta"}
        assert expected == set(result.columns)

    @patch("src.data.stock_data.yf.Ticker")
    def test_handles_missing_info_fields(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.info = {"trailingPE": 10.0}
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_fundamentals(["AAPL"])

        assert result.iloc[0]["pe_ratio"] == 10.0
        assert result.iloc[0]["market_cap"] is None

    @patch("src.data.stock_data.yf.Ticker")
    def test_multiple_symbols(self, mock_ticker_cls):
        def side_effect(symbol):
            m = MagicMock()
            info = _make_info_dict()
            info["trailingPE"] = 25.5 if symbol == "AAPL" else 30.0
            m.info = info
            return m

        mock_ticker_cls.side_effect = side_effect

        result = fetch_fundamentals(["AAPL", "MSFT"])

        assert len(result) == 2
        assert set(result["symbol"]) == {"AAPL", "MSFT"}


# ── Crypto data tests ──────────────────────────────────────────────


def _make_ohlcv_raw():
    """Sample ccxt fetch_ohlcv return value."""
    return [
        [1704067200000, 42000.0, 42500.0, 41800.0, 42300.0, 1500.0],
        [1704153600000, 42300.0, 43000.0, 42100.0, 42800.0, 1800.0],
        [1704240000000, 42800.0, 43200.0, 42500.0, 43000.0, 1600.0],
    ]


class TestCryptoFetchOhlcv:
    @patch("src.data.crypto_data.ccxt.binance")
    def test_returns_correct_structure(self, mock_exchange_cls):
        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.return_value = _make_ohlcv_raw()
        mock_exchange_cls.return_value = mock_exchange

        result = crypto_fetch_ohlcv("binance", ["BTC/USDT"])

        expected_cols = ["date", "pair", "open", "high", "low", "close", "volume"]
        assert list(result.columns) == expected_cols
        assert len(result) == 3
        assert (result["pair"] == "BTC/USDT").all()
        assert result["date"].dt.tz is None

    @patch("src.data.crypto_data.ccxt.binance")
    def test_handles_multiple_pairs(self, mock_exchange_cls):
        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.return_value = _make_ohlcv_raw()
        mock_exchange_cls.return_value = mock_exchange

        result = crypto_fetch_ohlcv("binance", ["BTC/USDT", "ETH/USDT"])

        assert len(result) == 6
        assert set(result["pair"].unique()) == {"BTC/USDT", "ETH/USDT"}

    def test_raises_on_unknown_exchange(self):
        with pytest.raises(ValueError, match="Unknown exchange"):
            crypto_fetch_ohlcv("not_a_real_exchange", ["BTC/USDT"])

    @patch("src.data.crypto_data.ccxt.binance")
    def test_skips_invalid_pair(self, mock_exchange_cls):
        import ccxt as _ccxt

        mock_exchange = MagicMock()

        def side_effect(pair, **kw):
            if pair == "INVALID/USDT":
                raise _ccxt.BadSymbol(pair)
            return _make_ohlcv_raw()

        mock_exchange.fetch_ohlcv.side_effect = side_effect
        mock_exchange_cls.return_value = mock_exchange

        result = crypto_fetch_ohlcv("binance", ["BTC/USDT", "INVALID/USDT"])

        assert len(result) == 3
        assert (result["pair"] == "BTC/USDT").all()

    @patch("src.data.crypto_data.ccxt.binance")
    def test_empty_when_all_pairs_fail(self, mock_exchange_cls):
        import ccxt as _ccxt

        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.side_effect = _ccxt.BadSymbol("X")
        mock_exchange_cls.return_value = mock_exchange

        result = crypto_fetch_ohlcv("binance", ["FAKE/USDT"])

        assert result.empty
        assert list(result.columns) == ["date", "pair", "open", "high", "low", "close", "volume"]


class TestFetchOnchainMetrics:
    def test_returns_valid_data(self):
        result = fetch_onchain_metrics("BTC/USDT")

        assert isinstance(result, dict)
        assert result["pair"] == "BTC/USDT"
        assert result["asset"] == "BTC"

    def test_expected_keys(self):
        result = fetch_onchain_metrics("ETH/BTC")

        expected = {"pair", "asset", "active_addresses", "tx_volume_usd", "nvt_ratio"}
        assert set(result.keys()) == expected

    def test_asset_extraction_no_slash(self):
        result = fetch_onchain_metrics("SOL")

        assert result["asset"] == "SOL"


# ── Sentiment data tests ──────────────────────────────────────────


class TestComputeSentimentScore:
    def test_returns_float_in_range(self):
        score = compute_sentiment_score(["I love this stock!"])
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0

    def test_positive_text(self):
        score = compute_sentiment_score(["amazing earnings, bullish breakout"])
        assert score > 0

    def test_negative_text(self):
        score = compute_sentiment_score(["terrible crash, massive losses, bearish"])
        assert score < 0

    def test_empty_list_returns_zero(self):
        assert compute_sentiment_score([]) == 0.0

    def test_multiple_texts_averaged(self):
        texts = ["great stock", "awful decline"]
        score = compute_sentiment_score(texts)
        assert -1.0 <= score <= 1.0

    def test_neutral_text(self):
        score = compute_sentiment_score(["the stock traded today"])
        assert -0.2 <= score <= 0.2


class TestFetchTwitterSentiment:
    def test_returns_correct_structure(self):
        result = fetch_twitter_sentiment("AAPL", days=7)

        assert list(result.columns) == ["date", "symbol", "sentiment_score", "tweet_count"]
        assert len(result) == 7
        assert (result["symbol"] == "AAPL").all()

    def test_sentiment_score_range(self):
        result = fetch_twitter_sentiment("TSLA", days=30)

        assert (result["sentiment_score"] >= -1.0).all()
        assert (result["sentiment_score"] <= 1.0).all()

    def test_tweet_count_positive(self):
        result = fetch_twitter_sentiment("MSFT")

        assert (result["tweet_count"] > 0).all()


class TestFetchRedditSentiment:
    def test_returns_correct_structure(self):
        result = fetch_reddit_sentiment("BTC", days=14)

        assert list(result.columns) == ["date", "symbol", "sentiment_score", "post_count"]
        assert len(result) == 14
        assert (result["symbol"] == "BTC").all()

    def test_sentiment_score_range(self):
        result = fetch_reddit_sentiment("ETH", days=30)

        assert (result["sentiment_score"] >= -1.0).all()
        assert (result["sentiment_score"] <= 1.0).all()

    def test_post_count_positive(self):
        result = fetch_reddit_sentiment("SOL")

        assert (result["post_count"] > 0).all()


# ── Database layer tests ────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path):
    """Give every test its own trading_data.db in a temp directory."""
    db_path = str(tmp_path / "trading_data.db")
    init_db(db_path)
    yield db_path


def _make_ohlcv_df():
    """Return a small OHLCV DataFrame for database tests."""
    return pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "open": [150.0, 151.0, 152.0],
            "high": [155.0, 156.0, 157.0],
            "low": [149.0, 150.0, 151.0],
            "close": [153.0, 154.0, 155.0],
            "volume": [1_000_000, 1_100_000, 1_200_000],
        }
    )


class TestInitDb:
    def test_creates_tables(self, _isolated_db):
        init_db(_isolated_db)
        conn = sqlite3.connect(_isolated_db)
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        conn.close()
        assert {"ohlcv", "features", "backtest_results"}.issubset(tables)

    def test_idempotent(self, _isolated_db):
        init_db(_isolated_db)
        init_db(_isolated_db)
        conn = sqlite3.connect(_isolated_db)
        count = conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='ohlcv'"
        ).fetchone()[0]
        conn.close()
        assert count == 1


class TestSaveAndLoadOhlcv:
    def test_round_trip(self, _isolated_db):
        init_db(_isolated_db)
        df = _make_ohlcv_df()
        save_ohlcv(df, asset_type="stock")

        loaded = load_ohlcv("AAPL", "2024-01-02", "2024-01-04")
        assert len(loaded) == 3
        assert set(loaded.columns) == {
            "symbol", "date", "open", "high", "low", "close", "volume", "asset_type"
        }
        assert (loaded["symbol"] == "AAPL").all()
        assert loaded["asset_type"].unique().tolist() == ["stock"]

    def test_date_filter(self, _isolated_db):
        init_db(_isolated_db)
        save_ohlcv(_make_ohlcv_df(), asset_type="stock")

        loaded = load_ohlcv("AAPL", "2024-01-03", "2024-01-03")
        assert len(loaded) == 1
        assert loaded.iloc[0]["date"] == pd.Timestamp("2024-01-03")

    def test_empty_input(self, _isolated_db):
        init_db(_isolated_db)
        save_ohlcv(pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"]), asset_type="stock")
        loaded = load_ohlcv("AAPL", "2024-01-01", "2024-01-31")
        assert loaded.empty

    def test_no_match_returns_empty(self, _isolated_db):
        init_db(_isolated_db)
        save_ohlcv(_make_ohlcv_df(), asset_type="stock")
        loaded = load_ohlcv("MSFT", "2024-01-01", "2024-01-31")
        assert loaded.empty

    def test_upsert_replaces_duplicate(self, _isolated_db):
        init_db(_isolated_db)
        df = _make_ohlcv_df()
        save_ohlcv(df, asset_type="stock")
        # Save again with different close price
        df2 = df.copy()
        df2.loc[0, "close"] = 999.0
        save_ohlcv(df2, asset_type="stock")

        loaded = load_ohlcv("AAPL", "2024-01-02", "2024-01-02")
        assert len(loaded) == 1
        assert loaded.iloc[0]["close"] == 999.0


class TestSaveFeatures:
    def test_saves_and_retrieves(self, _isolated_db):
        init_db(_isolated_db)
        features = pd.DataFrame(
            {"sma_20": [100.1, 100.5], "rsi_14": [65.0, 70.2]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        )
        save_features(features, symbol="AAPL")

        conn = sqlite3.connect(_isolated_db)
        rows = conn.execute("SELECT * FROM features WHERE symbol = 'AAPL'").fetchall()
        conn.close()
        assert len(rows) == 4  # 2 dates * 2 features

    def test_empty_input(self, _isolated_db):
        init_db(_isolated_db)
        save_features(pd.DataFrame(), symbol="AAPL")

        conn = sqlite3.connect(_isolated_db)
        count = conn.execute("SELECT count(*) FROM features").fetchone()[0]
        conn.close()
        assert count == 0

    def test_upsert_replaces(self, _isolated_db):
        init_db(_isolated_db)
        features = pd.DataFrame(
            {"sma_20": [100.1]}, index=pd.to_datetime(["2024-01-02"])
        )
        save_features(features, symbol="AAPL")
        features2 = pd.DataFrame(
            {"sma_20": [999.0]}, index=pd.to_datetime(["2024-01-02"])
        )
        save_features(features2, symbol="AAPL")

        conn = sqlite3.connect(_isolated_db)
        rows = conn.execute(
            "SELECT value FROM features WHERE symbol='AAPL' AND feature_name='sma_20'"
        ).fetchall()
        conn.close()
        assert len(rows) == 1
        assert rows[0][0] == 999.0


class TestSaveBacktestResults:
    def test_saves_full_result(self, _isolated_db):
        init_db(_isolated_db)
        result = {
            "strategy": "sma_crossover",
            "run_date": "2024-06-01",
            "sharpe": 1.5,
            "sortino": 2.0,
            "max_dd": -0.12,
            "win_rate": 0.6,
            "profit_factor": 1.8,
            "parameters": '{"fast": 20, "slow": 50}',
        }
        save_backtest_results(result)

        conn = sqlite3.connect(_isolated_db)
        row = conn.execute("SELECT * FROM backtest_results").fetchone()
        cols = [d[0] for d in conn.execute("SELECT * FROM backtest_results").description]
        conn.close()

        row_dict = dict(zip(cols, row))
        assert row_dict["strategy"] == "sma_crossover"
        assert row_dict["sharpe"] == 1.5
        assert row_dict["parameters"] == '{"fast": 20, "slow": 50}'

    def test_saves_minimal_result(self, _isolated_db):
        init_db(_isolated_db)
        save_backtest_results({"strategy": "buy_and_hold"})

        conn = sqlite3.connect(_isolated_db)
        row = conn.execute("SELECT strategy FROM backtest_results").fetchone()
        conn.close()
        assert row[0] == "buy_and_hold"

    def test_multiple_saves(self, _isolated_db):
        init_db(_isolated_db)
        save_backtest_results({"strategy": "a", "sharpe": 1.0})
        save_backtest_results({"strategy": "b", "sharpe": 2.0})

        conn = sqlite3.connect(_isolated_db)
        count = conn.execute("SELECT count(*) FROM backtest_results").fetchone()[0]
        conn.close()
        assert count == 2
