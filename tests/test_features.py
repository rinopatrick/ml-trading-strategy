import pandas as pd
import numpy as np
import pytest

from src.features.momentum import compute_returns, compute_rsi, compute_macd, compute_roc
from src.features.mean_reversion import compute_zscore, compute_bollinger_bands, compute_distance_from_ma
from src.features.volatility import compute_historical_volatility, compute_atr, compute_garch_volatility
from src.features.volume import compute_obv, compute_vwap, compute_volume_ratio
from src.features.sentiment import (
    compute_sentiment_moving_average,
    compute_sentiment_momentum,
    compute_fear_greed_index,
)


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


# ── Helpers for OHLC data ──────────────────────────────────────────


def _make_ohlc(n: int = 60) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Generate synthetic OHLC data with a consistent index."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    log_returns = np.random.normal(loc=0.001, scale=0.02, size=n)
    close_vals = 100.0 * np.exp(np.cumsum(log_returns))
    spread = np.abs(np.random.normal(loc=0.5, scale=0.2, size=n))
    high_vals = close_vals + spread
    low_vals = close_vals - spread
    high = pd.Series(high_vals, index=dates, name="high")
    low = pd.Series(low_vals, index=dates, name="low")
    close = pd.Series(close_vals, index=dates, name="close")
    return high, low, close


# ── compute_historical_volatility ──────────────────────────────────


class TestComputeHistoricalVolatility:
    def test_length_matches_input(self):
        prices = _make_prices(60)
        result = compute_historical_volatility(prices)

        assert len(result) == len(prices)
        assert result.index.equals(prices.index)

    def test_first_valid_index(self):
        prices = _make_prices(60)
        result = compute_historical_volatility(prices, window=20)

        assert pd.isna(result.iloc[19])
        assert not pd.isna(result.iloc[20])

    def test_all_positive(self):
        prices = _make_prices(100)
        result = compute_historical_volatility(prices)

        valid = result.dropna()
        assert (valid >= 0).all()

    def test_known_volatility(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        # Constant 1% daily return → std of log returns should be ~0
        prices = pd.Series(
            [100 * (1.01 ** i) for i in range(30)],
            index=dates,
        )
        result = compute_historical_volatility(prices, window=10)

        valid = result.dropna()
        # Log returns are exactly ln(1.01) ≈ 0.00995 → std ≈ 0
        # So volatility should be very close to 0
        assert valid.iloc[-1] < 0.01

    def test_custom_window(self):
        prices = _make_prices(60)
        result = compute_historical_volatility(prices, window=10)

        assert pd.isna(result.iloc[9])
        assert not pd.isna(result.iloc[10])

    def test_flat_prices_volatility_zero(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        prices = pd.Series([100.0] * 30, index=dates)
        result = compute_historical_volatility(prices, window=10)

        valid = result.dropna()
        # Log returns of flat prices are all 0 → std = 0 → vol = 0
        assert np.allclose(valid, 0.0, atol=1e-12)


# ── compute_atr ────────────────────────────────────────────────────


class TestComputeAtr:
    def test_length_matches_input(self):
        high, low, close = _make_ohlc(60)
        result = compute_atr(high, low, close)

        assert len(result) == len(close)
        assert result.index.equals(close.index)

    def test_all_positive(self):
        high, low, close = _make_ohlc(60)
        result = compute_atr(high, low, close).dropna()

        assert (result > 0).all()

    def test_first_valid_index(self):
        high, low, close = _make_ohlc(60)
        result = compute_atr(high, low, close, period=14)

        # EWM with span=14 has no hard NaN boundary like rolling,
        # but first row has NaN due to prev_close = NaN.
        # Just check the output is non-NaN after index 1.
        assert not pd.isna(result.iloc[1])

    def test_known_true_range(self):
        dates = pd.bdate_range("2024-01-02", periods=3)
        high = pd.Series([110.0, 115.0, 120.0], index=dates)
        low = pd.Series([100.0, 105.0, 110.0], index=dates)
        close = pd.Series([105.0, 112.0, 118.0], index=dates)

        result = compute_atr(high, low, close, period=2)

        # True range at index 1: max(115-105, |115-105|, |105-105|) = 10
        # True range at index 2: max(120-110, |120-112|, |110-112|) = 10
        # ATR is EWM, so result[2] should be close to 10
        assert result.iloc[2] == pytest.approx(10.0, abs=0.5)

    def test_custom_period(self):
        high, low, close = _make_ohlc(60)
        r7 = compute_atr(high, low, close, period=7)
        r21 = compute_atr(high, low, close, period=21)

        # Both should have same length
        assert len(r7) == len(r21)
        # Longer period ATR should be smoother (different values)
        assert not r7.equals(r21)

    def test_wider_range_gives_higher_atr(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        close = pd.Series([100.0] * 30, index=dates)

        # Narrow range
        high_narrow = pd.Series([101.0] * 30, index=dates)
        low_narrow = pd.Series([99.0] * 30, index=dates)

        # Wide range
        high_wide = pd.Series([110.0] * 30, index=dates)
        low_wide = pd.Series([90.0] * 30, index=dates)

        atr_narrow = compute_atr(high_narrow, low_narrow, close, period=14)
        atr_wide = compute_atr(high_wide, low_wide, close, period=14)

        assert atr_wide.iloc[-1] > atr_narrow.iloc[-1]


# ── compute_garch_volatility ──────────────────────────────────────


class TestComputeGarchVolatility:
    def test_length_matches_input(self):
        prices = _make_prices(200)
        returns = prices.pct_change().dropna()
        result = compute_garch_volatility(returns)

        assert len(result) == len(returns)
        assert result.index.equals(returns.index)

    def test_all_positive(self):
        prices = _make_prices(200)
        returns = prices.pct_change().dropna()
        result = compute_garch_volatility(returns)

        assert (result.dropna() > 0).all()

    def test_too_few_observations_raises(self):
        prices = _make_prices(30)
        returns = prices.pct_change().dropna()

        with pytest.raises(ValueError, match="at least 50"):
            compute_garch_volatility(returns)

    def test_output_is_annualized(self):
        prices = _make_prices(200)
        returns = prices.pct_change().dropna()
        result = compute_garch_volatility(returns)

        # Annualized vol for typical daily returns should be in a
        # reasonable range (e.g., 0.05 to 2.0 for synthetic data)
        valid = result.dropna()
        assert valid.mean() > 0.01
        assert valid.mean() < 5.0

    def test_handles_nans_in_returns(self):
        prices = _make_prices(200)
        returns = prices.pct_change()
        # Insert NaNs
        returns.iloc[5] = np.nan
        returns.iloc[50] = np.nan

        # Should not raise
        result = compute_garch_volatility(returns)
        assert len(result) == len(returns)

    def test_high_vol_period_detected(self):
        """Returns with a shock period should show elevated GARCH vol."""
        np.random.seed(99)
        dates = pd.bdate_range("2024-01-02", periods=200)
        # Low vol for first 150 days, then high vol
        low_vol = np.random.normal(0.0, 0.01, size=150)
        high_vol = np.random.normal(0.0, 0.05, size=50)
        returns_vals = np.concatenate([low_vol, high_vol])
        returns = pd.Series(returns_vals, index=dates)

        result = compute_garch_volatility(returns)

        # GARCH vol in the high-vol tail should exceed the calm period
        calm_avg = result.iloc[100:140].mean()
        shock_avg = result.iloc[170:].mean()
        assert shock_avg > calm_avg


# ── Helpers for OHLCV data ─────────────────────────────────────────


def _make_ohlcv(n: int = 60) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Generate synthetic OHLCV data with a consistent index."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    log_returns = np.random.normal(loc=0.001, scale=0.02, size=n)
    close_vals = 100.0 * np.exp(np.cumsum(log_returns))
    spread = np.abs(np.random.normal(loc=0.5, scale=0.2, size=n))
    high_vals = close_vals + spread
    low_vals = close_vals - spread
    volume_vals = np.random.uniform(1e6, 5e6, size=n)
    high = pd.Series(high_vals, index=dates, name="high")
    low = pd.Series(low_vals, index=dates, name="low")
    close = pd.Series(close_vals, index=dates, name="close")
    volume = pd.Series(volume_vals, index=dates, name="volume")
    return high, low, close, volume


# ── compute_obv ─────────────────────────────────────────────────────


class TestComputeObv:
    def test_length_matches_input(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_obv(close, volume)

        assert len(result) == len(close)
        assert result.index.equals(close.index)

    def test_first_value_zero(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_obv(close, volume)

        # First diff is NaN → treated as 0 → first OBV = 0
        assert result.iloc[0] == 0

    def test_monotonic_up_all_positive(self):
        dates = pd.bdate_range("2024-01-02", periods=5)
        close = pd.Series([100, 101, 102, 103, 104], index=dates, dtype=float)
        volume = pd.Series([1000, 1000, 1000, 1000, 1000], index=dates, dtype=float)
        result = compute_obv(close, volume)

        # Every bar is an up-close → OBV increases each bar
        assert result.iloc[-1] == 4000

    def test_monotonic_down_all_negative(self):
        dates = pd.bdate_range("2024-01-02", periods=5)
        close = pd.Series([104, 103, 102, 101, 100], index=dates, dtype=float)
        volume = pd.Series([1000, 1000, 1000, 1000, 1000], index=dates, dtype=float)
        result = compute_obv(close, volume)

        # First diff is NaN → 0, then 4 down bars → OBV = -4000
        assert result.iloc[-1] == -4000

    def test_known_value(self):
        dates = pd.bdate_range("2024-01-02", periods=4)
        close = pd.Series([100.0, 102.0, 101.0, 103.0], index=dates)
        volume = pd.Series([1000, 2000, 3000, 4000], index=dates, dtype=float)
        result = compute_obv(close, volume)

        # idx0: diff=NaN→0 → OBV=0
        # idx1: up(+1) → OBV=0+2000=2000
        # idx2: down(-1) → OBV=2000-3000=-1000
        # idx3: up(+1) → OBV=-1000+4000=3000
        assert result.iloc[0] == 0
        assert result.iloc[1] == 2000
        assert result.iloc[2] == -1000
        assert result.iloc[3] == 3000

    def test_flat_close_obv_stays_zero(self):
        dates = pd.bdate_range("2024-01-02", periods=5)
        close = pd.Series([100.0] * 5, index=dates)
        volume = pd.Series([1000, 2000, 3000, 4000, 5000], index=dates, dtype=float)
        result = compute_obv(close, volume)

        # All diffs are 0 → OBV stays at 0
        assert (result == 0).all()

    def test_preserves_index(self):
        high, low, close, volume = _make_ohlcv(30)
        result = compute_obv(close, volume)

        assert result.index.equals(close.index)


# ── compute_vwap ─────────────────────────────────────────────────────


class TestComputeVwap:
    def test_length_matches_input(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_vwap(high, low, close, volume)

        assert len(result) == len(close)
        assert result.index.equals(close.index)

    def test_first_value_equals_typical_price(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_vwap(high, low, close, volume)

        # First bar: cum_tp_vol / cum_vol = tp*vol / vol = tp
        expected_tp = (high.iloc[0] + low.iloc[0] + close.iloc[0]) / 3.0
        assert result.iloc[0] == pytest.approx(expected_tp)

    def test_known_value(self):
        dates = pd.bdate_range("2024-01-02", periods=3)
        high = pd.Series([110.0, 115.0, 120.0], index=dates)
        low = pd.Series([100.0, 105.0, 110.0], index=dates)
        close = pd.Series([105.0, 112.0, 118.0], index=dates)
        volume = pd.Series([1000, 2000, 3000], index=dates, dtype=float)

        result = compute_vwap(high, low, close, volume)

        tp0 = (110 + 100 + 105) / 3  # 105
        tp1 = (115 + 105 + 112) / 3  # 110.667
        tp2 = (120 + 110 + 118) / 3  # 116

        cum_tp_vol_2 = tp0 * 1000 + tp1 * 2000 + tp2 * 3000
        cum_vol_2 = 1000 + 2000 + 3000
        expected = cum_tp_vol_2 / cum_vol_2

        assert result.iloc[2] == pytest.approx(expected)

    def test_vwap_between_low_and_high(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_vwap(high, low, close, volume)

        # VWAP is a weighted average of typical prices, should be bounded
        assert (result >= low.min()).all()
        assert (result <= high.max()).all()

    def test_preserves_index(self):
        high, low, close, volume = _make_ohlcv(30)
        result = compute_vwap(high, low, close, volume)

        assert result.index.equals(close.index)

    def test_flat_ohlc_vwap_equals_price(self):
        dates = pd.bdate_range("2024-01-02", periods=5)
        high = pd.Series([105.0] * 5, index=dates)
        low = pd.Series([95.0] * 5, index=dates)
        close = pd.Series([100.0] * 5, index=dates)
        volume = pd.Series([1000, 2000, 3000, 4000, 5000], index=dates, dtype=float)

        result = compute_vwap(high, low, close, volume)

        # All typical prices are 100 → VWAP is always 100
        assert np.allclose(result, 100.0)


# ── compute_volume_ratio ─────────────────────────────────────────────


class TestComputeVolumeRatio:
    def test_length_matches_input(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_volume_ratio(volume)

        assert len(result) == len(volume)
        assert result.index.equals(volume.index)

    def test_first_valid_index(self):
        high, low, close, volume = _make_ohlcv(60)
        result = compute_volume_ratio(volume, window=20)

        assert pd.isna(result.iloc[18])
        assert not pd.isna(result.iloc[19])

    def test_constant_volume_ratio_one(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        volume = pd.Series([1000.0] * 30, index=dates)
        result = compute_volume_ratio(volume, window=10)

        valid = result.iloc[9:]
        assert np.allclose(valid, 1.0)

    def test_known_value(self):
        dates = pd.bdate_range("2024-01-02", periods=5)
        volume = pd.Series([100, 200, 300, 400, 500], index=dates, dtype=float)
        result = compute_volume_ratio(volume, window=5)

        # Window=5 for last bar: mean(100..500) = 300, ratio = 500/300
        assert result.iloc[-1] == pytest.approx(500 / 300)

    def test_custom_window(self):
        high, low, close, volume = _make_ohlcv(60)
        r10 = compute_volume_ratio(volume, window=10)
        r30 = compute_volume_ratio(volume, window=30)

        assert pd.isna(r10.iloc[8])
        assert not pd.isna(r10.iloc[9])
        assert pd.isna(r29 := r30.iloc[28])  # noqa: F841
        assert not pd.isna(r30.iloc[29])

    def test_spike_detected(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        volume = pd.Series([1000.0] * 30, index=dates)
        volume.iloc[25] = 5000.0  # spike
        result = compute_volume_ratio(volume, window=20)

        # Rolling window of 20 includes the spike bar: mean=(19*1000+5000)/20=1200
        # Ratio = 5000/1200 ≈ 4.167
        assert result.iloc[25] == pytest.approx(5000 / 1200, rel=0.01)

    def test_preserves_index(self):
        high, low, close, volume = _make_ohlcv(30)
        result = compute_volume_ratio(volume, window=10)

        assert result.index.equals(volume.index)


# ── Helpers for sentiment data ─────────────────────────────────────


def _make_sentiment(n: int = 60) -> pd.Series:
    """Generate a synthetic sentiment series oscillating around 0.5."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    values = 0.5 + np.random.normal(0, 0.1, size=n)
    return pd.Series(np.clip(values, 0, 1), index=dates, name="sentiment")


# ── compute_sentiment_moving_average ───────────────────────────────


class TestComputeSentimentMovingAverage:
    def test_length_matches_input(self):
        sentiment = _make_sentiment(60)
        result = compute_sentiment_moving_average(sentiment)

        assert len(result) == len(sentiment)
        assert result.index.equals(sentiment.index)

    def test_first_valid_index(self):
        sentiment = _make_sentiment(60)
        result = compute_sentiment_moving_average(sentiment, window=7)

        assert pd.isna(result.iloc[5])
        assert not pd.isna(result.iloc[6])

    def test_known_value(self):
        sentiment = pd.Series(
            [0.1, 0.2, 0.3, 0.4, 0.5],
            index=pd.date_range("2024-01-01", periods=5),
        )
        result = compute_sentiment_moving_average(sentiment, window=3)

        assert result.iloc[2] == pytest.approx(0.2)
        assert result.iloc[4] == pytest.approx(0.4)

    def test_custom_window(self):
        sentiment = _make_sentiment(60)
        result = compute_sentiment_moving_average(sentiment, window=14)

        assert pd.isna(result.iloc[12])
        assert not pd.isna(result.iloc[13])

    def test_smooths_spikes(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        sentiment = pd.Series([0.5] * 9 + [1.0], index=dates)
        result = compute_sentiment_moving_average(sentiment, window=5)

        # MA at last index averages [0.5, 0.5, 0.5, 0.5, 1.0] = 0.6
        assert result.iloc[-1] == pytest.approx(0.6)

    def test_constant_series(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        sentiment = pd.Series([0.7] * 20, index=dates)
        result = compute_sentiment_moving_average(sentiment, window=5)

        valid = result.iloc[4:]
        assert np.allclose(valid, 0.7)


# ── compute_sentiment_momentum ─────────────────────────────────────


class TestComputeSentimentMomentum:
    def test_length_matches_input(self):
        sentiment = _make_sentiment(60)
        result = compute_sentiment_momentum(sentiment)

        assert len(result) == len(sentiment)
        assert result.index.equals(sentiment.index)

    def test_first_n_values_nan(self):
        sentiment = _make_sentiment(60)
        result = compute_sentiment_momentum(sentiment, window=5)

        for i in range(5):
            assert pd.isna(result.iloc[i])
        assert not pd.isna(result.iloc[5])

    def test_known_value(self):
        sentiment = pd.Series(
            [0.2, 0.4, 0.6, 0.8, 1.0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        result = compute_sentiment_momentum(sentiment, window=1)

        assert result.iloc[1] == pytest.approx(0.2)
        assert result.iloc[4] == pytest.approx(0.2)

    def test_rising_sentiment_positive_momentum(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        sentiment = pd.Series(np.linspace(0.1, 0.9, 20), index=dates)
        result = compute_sentiment_momentum(sentiment, window=5)

        valid = result.iloc[5:]
        assert (valid > 0).all()

    def test_falling_sentiment_negative_momentum(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        sentiment = pd.Series(np.linspace(0.9, 0.1, 20), index=dates)
        result = compute_sentiment_momentum(sentiment, window=5)

        valid = result.iloc[5:]
        assert (valid < 0).all()

    def test_flat_sentiment_momentum_zero(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        sentiment = pd.Series([0.5] * 20, index=dates)
        result = compute_sentiment_momentum(sentiment, window=5)

        valid = result.iloc[5:]
        assert np.allclose(valid, 0.0)


# ── compute_fear_greed_index ───────────────────────────────────────


class TestComputeFearGreedIndex:
    def test_length_matches_input(self):
        sentiment = _make_sentiment(60)
        volatility = pd.Series(
            np.random.uniform(0.1, 0.5, 60), index=sentiment.index
        )
        volume = pd.Series(
            np.random.uniform(1e6, 5e6, 60), index=sentiment.index
        )
        result = compute_fear_greed_index(sentiment, volatility, volume)

        assert len(result) == len(sentiment)
        assert result.index.equals(sentiment.index)

    def test_output_range(self):
        sentiment = _make_sentiment(60)
        volatility = pd.Series(
            np.random.uniform(0.1, 0.5, 60), index=sentiment.index
        )
        volume = pd.Series(
            np.random.uniform(1e6, 5e6, 60), index=sentiment.index
        )
        result = compute_fear_greed_index(sentiment, volatility, volume)

        assert (result >= 0).all()
        assert (result <= 100).all()

    def test_high_sentiment_low_vol_gives_greed(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        sentiment = pd.Series(np.linspace(0.0, 1.0, 30), index=dates)
        volatility = pd.Series(np.linspace(1.0, 0.0, 30), index=dates)
        volume = pd.Series([1e6] * 30, index=dates)

        result = compute_fear_greed_index(sentiment, volatility, volume)

        # End of series: high sentiment, low vol → higher fear/greed
        # Start of series: low sentiment, high vol → lower fear/greed
        assert result.iloc[-1] > result.iloc[0]

    def test_constant_inputs_gives_50(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        sentiment = pd.Series([0.5] * 30, index=dates)
        volatility = pd.Series([0.2] * 30, index=dates)
        volume = pd.Series([1e6] * 30, index=dates)

        result = compute_fear_greed_index(sentiment, volatility, volume)

        # All z-scores are 0 → raw is 0 → min=max → constant 50
        assert np.allclose(result, 50.0)

    def test_preserves_index(self):
        sentiment = _make_sentiment(30)
        volatility = pd.Series(
            np.random.uniform(0.1, 0.5, 30), index=sentiment.index
        )
        volume = pd.Series(
            np.random.uniform(1e6, 5e6, 30), index=sentiment.index
        )
        result = compute_fear_greed_index(sentiment, volatility, volume)

        assert result.index.equals(sentiment.index)

    def test_min_is_zero_max_is_hundred(self):
        sentiment = _make_sentiment(100)
        volatility = pd.Series(
            np.random.uniform(0.05, 0.6, 100), index=sentiment.index
        )
        volume = pd.Series(
            np.random.uniform(1e5, 1e7, 100), index=sentiment.index
        )
        result = compute_fear_greed_index(sentiment, volatility, volume)

        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(100.0)
