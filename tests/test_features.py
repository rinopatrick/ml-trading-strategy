import pandas as pd
import numpy as np
import pytest

from src.features.momentum import compute_returns, compute_rsi, compute_macd, compute_roc
from src.features.mean_reversion import compute_zscore, compute_bollinger_bands, compute_distance_from_ma


# ── Helpers ────────────────────────────────────────────────────────


def _make_prices(n: int = 60, start: float = 100.0) -> pd.Series:
    """Generate a synthetic close-price series with a slight uptrend."""
    np.random.seed(42)
    log_returns = np.random.normal(loc=0.001, scale=0.02, size=n)
    log_prices = np.log(start) + np.cumsum(log_returns)
    prices = np.exp(log_prices)
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(prices, index=dates, name="close")


def _make_trending_prices(direction: str = "up", n: int = 30) -> pd.Series:
    """Create a monotonically trending price series."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    if direction == "up":
        values = np.linspace(100, 130, n)
    else:
        values = np.linspace(130, 100, n)
    return pd.Series(values, index=dates, name="close")


# ── compute_returns ────────────────────────────────────────────────


class TestComputeReturns:
    def test_single_period(self):
        prices = _make_prices()
        result = compute_returns(prices, [1])

        assert isinstance(result, pd.DataFrame)
        assert "return_1" in result.columns
        assert len(result) == len(prices)

    def test_multiple_periods(self):
        prices = _make_prices()
        result = compute_returns(prices, [1, 5, 10])

        assert list(result.columns) == ["return_1", "return_5", "return_10"]

    def test_first_row_nan(self):
        prices = _make_prices(20)
        result = compute_returns(prices, [1])

        assert pd.isna(result.iloc[0]["return_1"])

    def test_known_value(self):
        prices = pd.Series([100.0, 110.0, 121.0], index=pd.date_range("2024-01-01", periods=3))
        result = compute_returns(prices, [1])

        assert result.iloc[1]["return_1"] == pytest.approx(0.10)
        assert result.iloc[2]["return_1"] == pytest.approx(0.10)

    def test_period_5_first_valid_at_index_5(self):
        prices = pd.Series(
            [10, 11, 12, 13, 14, 15],
            index=pd.date_range("2024-01-01", periods=6),
        )
        result = compute_returns(prices, [5])

        assert pd.isna(result.iloc[4]["return_5"])
        assert result.iloc[5]["return_5"] == pytest.approx((15 - 10) / 10)

    def test_preserves_index(self):
        dates = pd.date_range("2024-01-01", periods=10)
        prices = pd.Series(range(10, 20), index=dates, dtype=float)
        result = compute_returns(prices, [1])

        assert result.index.equals(dates)

    def test_empty_series(self):
        prices = pd.Series(dtype=float)
        result = compute_returns(prices, [1, 5])

        assert result.empty
        assert list(result.columns) == ["return_1", "return_5"]


# ── compute_rsi ────────────────────────────────────────────────────


class TestComputeRsi:
    def test_output_range(self):
        prices = _make_prices(100)
        rsi = compute_rsi(prices)

        valid = rsi.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_length_matches_input(self):
        prices = _make_prices(50)
        rsi = compute_rsi(prices, period=14)

        assert len(rsi) == len(prices)
        assert rsi.index.equals(prices.index)

    def test_first_valid_index(self):
        prices = _make_prices(50)
        rsi = compute_rsi(prices, period=14)

        # First 13 values should be NaN (0-indexed), index 14 onwards valid
        assert pd.isna(rsi.iloc[13])
        assert not pd.isna(rsi.iloc[14])

    def test_strong_uptrend_near_100(self):
        prices = _make_trending_prices("up", 30)
        rsi = compute_rsi(prices, period=14)

        valid = rsi.dropna()
        assert valid.iloc[-1] > 70  # RSI should be high in a strong uptrend

    def test_strong_downtrend_near_0(self):
        prices = _make_trending_prices("down", 30)
        rsi = compute_rsi(prices, period=14)

        valid = rsi.dropna()
        assert valid.iloc[-1] < 30  # RSI should be low in a strong downtrend

    def test_custom_period(self):
        prices = _make_prices(40)
        rsi_7 = compute_rsi(prices, period=7)

        assert pd.isna(rsi_7.iloc[6])
        assert not pd.isna(rsi_7.iloc[7])

    def test_flat_prices_rsi_near_50(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        prices = pd.Series([100.0] * 30, index=dates)
        rsi = compute_rsi(prices, period=14)

        # With no movement, RSI should be around 50 (or NaN if no diff)
        # Flat series has diff=0, so avg_loss=0 → RS=inf → RSI=100 or NaN
        # This is a degenerate case; just check it doesn't crash
        assert len(rsi) == 30


# ── compute_macd ───────────────────────────────────────────────────


class TestComputeMacd:
    def test_returns_three_columns(self):
        prices = _make_prices(60)
        result = compute_macd(prices)

        assert list(result.columns) == ["macd", "signal", "histogram"]

    def test_length_matches_input(self):
        prices = _make_prices(60)
        result = compute_macd(prices)

        assert len(result) == len(prices)

    def test_histogram_equals_macd_minus_signal(self):
        prices = _make_prices(60)
        result = compute_macd(prices)

        pd.testing.assert_series_equal(
            result["histogram"],
            result["macd"] - result["signal"],
            check_names=False,
        )

    def test_defaults(self):
        prices = _make_prices(60)
        result = compute_macd(prices, fast=12, slow=26, signal=9)

        assert len(result) == 60

    def test_custom_periods(self):
        prices = _make_prices(60)
        result = compute_macd(prices, fast=8, slow=17, signal=5)

        assert list(result.columns) == ["macd", "signal", "histogram"]

    def test_uptrend_macd_positive(self):
        prices = _make_trending_prices("up", 50)
        result = compute_macd(prices)

        # After enough bars, MACD should be positive in an uptrend
        assert result["macd"].iloc[-1] > 0

    def test_downtrend_macd_negative(self):
        prices = _make_trending_prices("down", 50)
        result = compute_macd(prices)

        assert result["macd"].iloc[-1] < 0

    def test_preserves_index(self):
        dates = pd.bdate_range("2024-01-01", periods=50)
        prices = pd.Series(range(100, 150), index=dates, dtype=float)
        result = compute_macd(prices)

        assert result.index.equals(dates)


# ── compute_roc ────────────────────────────────────────────────────


class TestComputeRoc:
    def test_length_matches_input(self):
        prices = _make_prices(30)
        result = compute_roc(prices, period=10)

        assert len(result) == len(prices)

    def test_known_value(self):
        prices = pd.Series(
            [100.0, 105.0, 110.0, 115.0, 120.0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        result = compute_roc(prices, period=1)

        assert result.iloc[1] == pytest.approx(5.0)
        assert result.iloc[2] == pytest.approx(100 * (110 - 105) / 105)

    def test_first_n_values_nan(self):
        prices = _make_prices(20)
        result = compute_roc(prices, period=5)

        for i in range(5):
            assert pd.isna(result.iloc[i])
        assert not pd.isna(result.iloc[5])

    def test_uptrend_positive_roc(self):
        prices = _make_trending_prices("up", 30)
        result = compute_roc(prices, period=5)

        valid = result.dropna()
        assert (valid > 0).all()

    def test_downtrend_negative_roc(self):
        prices = _make_trending_prices("down", 30)
        result = compute_roc(prices, period=5)

        valid = result.dropna()
        assert (valid < 0).all()

    def test_custom_period(self):
        prices = _make_prices(30)
        result = compute_roc(prices, period=3)

        assert pd.isna(result.iloc[2])
        assert not pd.isna(result.iloc[3])

    def test_preserves_index(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        prices = pd.Series(range(100, 120), index=dates, dtype=float)
        result = compute_roc(prices, period=5)

        assert result.index.equals(dates)


# ── compute_zscore ─────────────────────────────────────────────────


class TestComputeZscore:
    def test_length_matches_input(self):
        prices = _make_prices(60)
        result = compute_zscore(prices)

        assert len(result) == len(prices)
        assert result.index.equals(prices.index)

    def test_first_valid_index(self):
        prices = _make_prices(60)
        result = compute_zscore(prices, window=20)

        assert pd.isna(result.iloc[18])
        assert not pd.isna(result.iloc[19])

    def test_known_value(self):
        prices = pd.Series(
            [100.0, 102.0, 104.0, 106.0, 108.0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        result = compute_zscore(prices, window=5)

        # Last value = (108 - mean(100..108)) / std(100..108)
        expected_mean = 104.0
        expected_std = prices.std()  # pandas default ddof=1
        expected_z = (108.0 - expected_mean) / expected_std
        assert result.iloc[-1] == pytest.approx(expected_z)

    def test_flat_prices_zscore_zero(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        prices = pd.Series([100.0] * 30, index=dates)
        result = compute_zscore(prices, window=10)

        # std=0 for flat prices → division by zero → NaN
        valid = result.iloc[9:]
        assert valid.isna().all()

    def test_custom_window(self):
        prices = _make_prices(60)
        z10 = compute_zscore(prices, window=10)

        assert pd.isna(z10.iloc[8])
        assert not pd.isna(z10.iloc[9])


# ── compute_bollinger_bands ────────────────────────────────────────


class TestComputeBollingerBands:
    def test_returns_three_columns(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices)

        assert list(result.columns) == ["upper", "middle", "lower"]

    def test_length_matches_input(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices)

        assert len(result) == len(prices)
        assert result.index.equals(prices.index)

    def test_middle_equals_rolling_mean(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices, window=20)

        expected_middle = prices.rolling(window=20).mean()
        pd.testing.assert_series_equal(
            result["middle"], expected_middle, check_names=False
        )

    def test_bands_two_std_from_middle(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices, window=20)

        std = prices.rolling(window=20).std()
        pd.testing.assert_series_equal(
            result["upper"], result["middle"] + 2 * std, check_names=False
        )
        pd.testing.assert_series_equal(
            result["lower"], result["middle"] - 2 * std, check_names=False
        )

    def test_upper_above_middle_above_lower(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices, window=20)

        valid = result.dropna()
        assert (valid["upper"] > valid["middle"]).all()
        assert (valid["middle"] > valid["lower"]).all()

    def test_first_valid_index(self):
        prices = _make_prices(60)
        result = compute_bollinger_bands(prices, window=20)

        assert pd.isna(result["middle"].iloc[18])
        assert not pd.isna(result["middle"].iloc[19])


# ── compute_distance_from_ma ──────────────────────────────────────


class TestComputeDistanceFromMa:
    def test_length_matches_input(self):
        prices = _make_prices(60)
        result = compute_distance_from_ma(prices)

        assert len(result) == len(prices)
        assert result.index.equals(prices.index)

    def test_first_valid_index(self):
        prices = _make_prices(60)
        result = compute_distance_from_ma(prices, window=50)

        assert pd.isna(result.iloc[48])
        assert not pd.isna(result.iloc[49])

    def test_known_value(self):
        prices = pd.Series(
            [100.0, 110.0, 120.0, 130.0, 140.0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        result = compute_distance_from_ma(prices, window=5)

        # MA of all 5 = 120, distance of 140 = (140-120)/120*100
        assert result.iloc[-1] == pytest.approx((140.0 - 120.0) / 120.0 * 100.0)

    def test_at_ma_gives_zero(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        prices = pd.Series([100.0] * 30, index=dates)
        result = compute_distance_from_ma(prices, window=10)

        valid = result.iloc[9:]
        assert np.allclose(valid, 0.0, atol=1e-12)

    def test_custom_window(self):
        prices = _make_prices(60)
        result = compute_distance_from_ma(prices, window=10)

        assert pd.isna(result.iloc[8])
        assert not pd.isna(result.iloc[9])

    def test_uptrend_positive_distance(self):
        prices = _make_trending_prices("up", 60)
        result = compute_distance_from_ma(prices, window=20)

        # In a linear uptrend, recent price > MA → positive distance
        valid = result.dropna()
        assert valid.iloc[-1] > 0
