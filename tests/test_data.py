from unittest.mock import MagicMock, patch

import pandas as pd

from src.data.stock_data import fetch_ohlcv, fetch_fundamentals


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
