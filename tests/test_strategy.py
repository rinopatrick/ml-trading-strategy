import pandas as pd
import numpy as np
import pytest

from src.strategy.momentum import MomentumStrategy


# ── Helpers ────────────────────────────────────────────────────────


def _make_price_data(
    n_assets: int = 20, n_days: int = 252, seed: int = 42
) -> pd.DataFrame:
    """Generate a synthetic multi-asset daily close price DataFrame."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    data = {}
    for i in range(n_assets):
        returns = np.random.normal(loc=0.0003, scale=0.015, size=n_days)
        prices = 100.0 * np.exp(np.cumsum(returns))
        data[f"ASSET_{i}"] = prices
    return pd.DataFrame(data, index=dates)


def _make_trending_data(
    n_long: int = 4, n_short: int = 4, n_days: int = 252
) -> pd.DataFrame:
    """Create data where some assets trend up and others trend down."""
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    data = {}
    # Strong uptrend assets
    for i in range(n_long):
        data[f"UP_{i}"] = np.linspace(100, 200, n_days)
    # Flat assets
    for i in range(n_long):
        data[f"FLAT_{i}"] = [100.0] * n_days
    # Strong downtrend assets
    for i in range(n_short):
        data[f"DOWN_{i}"] = np.linspace(200, 100, n_days)
    return pd.DataFrame(data, index=dates)


# ── MomentumStrategy.__init__ ─────────────────────────────────────


class TestMomentumStrategyInit:
    def test_defaults(self):
        strat = MomentumStrategy()
        assert strat.lookback_months == 12
        assert strat.skip_months == 1

    def test_custom_params(self):
        strat = MomentumStrategy(lookback_months=6, skip_months=0)
        assert strat.lookback_months == 6
        assert strat.skip_months == 0

    def test_lookback_too_small_raises(self):
        with pytest.raises(ValueError, match="lookback_months must be >= 2"):
            MomentumStrategy(lookback_months=1)

    def test_negative_skip_raises(self):
        with pytest.raises(ValueError, match="skip_months must be >= 0"):
            MomentumStrategy(skip_months=-1)

    def test_skip_ge_lookback_raises(self):
        with pytest.raises(ValueError, match="skip_months must be < lookback_months"):
            MomentumStrategy(lookback_months=12, skip_months=12)

    def test_skip_equals_lookback_minus_one(self):
        strat = MomentumStrategy(lookback_months=12, skip_months=11)
        assert strat.skip_months == 11


# ── MomentumStrategy.generate_signals ─────────────────────────────


class TestGenerateSignals:
    def test_returns_series(self):
        data = _make_price_data(10, 252)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        signals = strat.generate_signals(data)

        assert isinstance(signals, pd.Series)

    def test_one_signal_per_asset(self):
        n_assets = 10
        data = _make_price_data(n_assets, 252)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        signals = strat.generate_signals(data)

        assert len(signals) == n_assets
        assert set(signals.index) == set(data.columns)

    def test_empty_data_returns_empty(self):
        strat = MomentumStrategy()
        signals = strat.generate_signals(pd.DataFrame())

        assert signals.empty

    def test_uptrend_has_positive_momentum(self):
        n_days = 252
        data = _make_trending_data(n_long=4, n_short=4, n_days=n_days)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        signals = strat.generate_signals(data)

        for col in data.columns:
            if col.startswith("UP_"):
                assert signals[col] > 0, f"{col} should have positive momentum"

    def test_downtrend_has_negative_momentum(self):
        n_days = 252
        data = _make_trending_data(n_long=4, n_short=4, n_days=n_days)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        signals = strat.generate_signals(data)

        for col in data.columns:
            if col.startswith("DOWN_"):
                assert signals[col] < 0, f"{col} should have negative momentum"

    def test_skip_months_reduces_short_term(self):
        """With skip_months > 0, the short-term recent return is excluded."""
        n_days = 252
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        # Asset with a big recent spike that skip should filter out
        prices = [100.0] * (n_days - 20) + [100 + i * 5 for i in range(20)]
        data = pd.DataFrame({"A": prices}, index=dates)

        strat_with_skip = MomentumStrategy(lookback_months=12, skip_months=1)
        strat_no_skip = MomentumStrategy(lookback_months=12, skip_months=0)

        sig_with = strat_with_skip.generate_signals(data)
        sig_no = strat_no_skip.generate_signals(data)

        # With skip, the recent spike is excluded → lower momentum
        assert sig_with["A"] < sig_no["A"]

    def test_custom_lookback(self):
        data = _make_price_data(5, 150)
        strat = MomentumStrategy(lookback_months=6, skip_months=1)
        signals = strat.generate_signals(data)

        assert len(signals) == 5
        assert not signals.isna().any()


# ── MomentumStrategy.get_positions ─────────────────────────────────


class TestGetPositions:
    def test_returns_dict(self):
        data = _make_price_data(20, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        assert isinstance(positions, dict)

    def test_empty_signals_returns_empty(self):
        strat = MomentumStrategy()
        positions = strat.get_positions(pd.Series(dtype=float), capital=100_000)

        assert positions == {}

    def test_long_and_short_groups(self):
        data = _make_price_data(20, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        longs = [k for k, v in positions.items() if v > 0]
        shorts = [k for k, v in positions.items() if v < 0]

        assert len(longs) > 0
        assert len(shorts) > 0

    def test_quintile_split(self):
        """Top 20% long, bottom 20% short."""
        n = 20
        data = _make_price_data(n, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        quintile = n // 5  # 4
        longs = [k for k, v in positions.items() if v > 0]
        shorts = [k for k, v in positions.items() if v < 0]

        assert len(longs) == quintile
        assert len(shorts) == quintile

    def test_equal_weight_within_groups(self):
        data = _make_price_data(20, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        longs = {k: v for k, v in positions.items() if v > 0}
        shorts = {k: v for k, v in positions.items() if v < 0}

        long_weights = list(longs.values())
        short_weights = list(shorts.values())

        # All long weights should be equal
        assert all(w == pytest.approx(long_weights[0]) for w in long_weights)
        # All short weights should be equal
        assert all(w == pytest.approx(short_weights[0]) for w in short_weights)

    def test_long_short_half_capital_each(self):
        data = _make_price_data(20, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        long_exposure = sum(v for v in positions.values() if v > 0)
        short_exposure = sum(abs(v) for v in positions.values() if v < 0)

        assert long_exposure == pytest.approx(0.5)
        assert short_exposure == pytest.approx(0.5)

    def test_higher_momentum_long_than_short(self):
        """Long assets should have higher momentum scores than short assets."""
        data = _make_trending_data(n_long=4, n_short=4, n_days=252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=100_000)

        long_assets = [k for k, v in positions.items() if v > 0]
        short_assets = [k for k, v in positions.items() if v < 0]

        avg_long_mom = signals[long_assets].mean()
        avg_short_mom = signals[short_assets].mean()

        assert avg_long_mom > avg_short_mom

    def test_does_not_mutate_signals(self):
        data = _make_price_data(10, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        original = signals.copy()

        strat.get_positions(signals, capital=100_000)

        pd.testing.assert_series_equal(signals, original)

    def test_small_universe(self):
        """With 5 assets, quintile = 1 → 1 long, 1 short."""
        data = _make_price_data(5, 252)
        strat = MomentumStrategy()
        signals = strat.generate_signals(data)
        positions = strat.get_positions(signals, capital=50_000)

        longs = [k for k, v in positions.items() if v > 0]
        shorts = [k for k, v in positions.items() if v < 0]

        assert len(longs) == 1
        assert len(shorts) == 1
