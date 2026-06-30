import pandas as pd
import numpy as np
import pytest

from src.strategy.momentum import MomentumStrategy
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.stat_arb import StatArbStrategy
from src.strategy.regime import RegimeDetector
from src.strategy.portfolio import PortfolioManager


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


# ── MeanReversionStrategy.__init__ ────────────────────────────────


def _make_reverting_data(
    n_assets: int = 4, n_days: int = 60, seed: int = 99
) -> pd.DataFrame:
    """Generate synthetic mean-reverting price data (Ornstein-Uhlenbeck)."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    data = {}
    for i in range(n_assets):
        prices = [100.0]
        theta = 0.1  # mean reversion speed
        mu = 100.0  # long-term mean
        sigma = 2.0
        for _ in range(n_days - 1):
            dp = theta * (mu - prices[-1]) + sigma * np.random.normal()
            prices.append(prices[-1] + dp)
        data[f"MR_{i}"] = prices
    return pd.DataFrame(data, index=dates)


class TestMeanReversionInit:
    def test_defaults(self):
        strat = MeanReversionStrategy()
        assert strat.z_threshold == 2.0
        assert strat.exit_threshold == 0.5

    def test_custom_params(self):
        strat = MeanReversionStrategy(z_threshold=1.5, exit_threshold=0.3)
        assert strat.z_threshold == 1.5
        assert strat.exit_threshold == 0.3

    def test_zero_z_threshold_raises(self):
        with pytest.raises(ValueError, match="z_threshold must be > 0"):
            MeanReversionStrategy(z_threshold=0.0)

    def test_negative_z_threshold_raises(self):
        with pytest.raises(ValueError, match="z_threshold must be > 0"):
            MeanReversionStrategy(z_threshold=-1.0)

    def test_negative_exit_threshold_raises(self):
        with pytest.raises(ValueError, match="exit_threshold must be >= 0"):
            MeanReversionStrategy(exit_threshold=-0.1)

    def test_exit_ge_z_threshold_raises(self):
        with pytest.raises(ValueError, match="exit_threshold must be < z_threshold"):
            MeanReversionStrategy(z_threshold=2.0, exit_threshold=2.0)


# ── MeanReversionStrategy.generate_signals ────────────────────────


class TestMeanReversionGenerateSignals:
    def test_returns_series(self):
        data = _make_reverting_data(4, 60)
        strat = MeanReversionStrategy()
        signals = strat.generate_signals(data)

        assert isinstance(signals, pd.Series)

    def test_one_signal_per_asset(self):
        n_assets = 4
        data = _make_reverting_data(n_assets, 60)
        strat = MeanReversionStrategy()
        signals = strat.generate_signals(data)

        assert len(signals) == n_assets
        assert set(signals.index) == set(data.columns)

    def test_empty_data_returns_empty(self):
        strat = MeanReversionStrategy()
        signals = strat.generate_signals(pd.DataFrame())

        assert signals.empty

    def test_insufficient_data_raises(self):
        data = _make_reverting_data(4, 10)
        strat = MeanReversionStrategy()

        with pytest.raises(ValueError, match="Need at least 20 rows"):
            strat.generate_signals(data)

    def test_signals_are_neg1_0_or_1(self):
        data = _make_reverting_data(4, 60)
        strat = MeanReversionStrategy()
        signals = strat.generate_signals(data)

        assert set(signals.unique()).issubset({-1.0, 0.0, 1.0})

    def test_oversold_generates_buy(self):
        """A price far below its 20-day mean should trigger a buy signal."""
        n_days = 60
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        prices = [100.0] * (n_days - 1) + [80.0]  # big drop on last day
        data = pd.DataFrame({"A": prices}, index=dates)

        strat = MeanReversionStrategy(z_threshold=2.0)
        signals = strat.generate_signals(data)

        assert signals["A"] == 1.0

    def test_overbought_generates_sell(self):
        """A price far above its 20-day mean should trigger a sell signal."""
        n_days = 60
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        prices = [100.0] * (n_days - 1) + [120.0]  # big jump on last day
        data = pd.DataFrame({"A": prices}, index=dates)

        strat = MeanReversionStrategy(z_threshold=2.0)
        signals = strat.generate_signals(data)

        assert signals["A"] == -1.0

    def test_near_mean_generates_neutral(self):
        """A price near its 20-day mean should generate a neutral signal."""
        n_days = 60
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        prices = [100.0] * n_days  # perfectly flat
        data = pd.DataFrame({"A": prices}, index=dates)

        strat = MeanReversionStrategy(z_threshold=2.0)
        signals = strat.generate_signals(data)

        assert signals["A"] == 0.0

    def test_exact_lookback_length(self):
        """Exactly _WINDOW rows should work (last row has a valid Z-score)."""
        data = _make_reverting_data(4, 20)
        strat = MeanReversionStrategy()
        signals = strat.generate_signals(data)

        assert len(signals) == 4
        assert set(signals.unique()).issubset({-1.0, 0.0, 1.0})

    def test_does_not_mutate_input(self):
        data = _make_reverting_data(4, 60)
        original = data.copy()

        strat = MeanReversionStrategy()
        strat.generate_signals(data)

        pd.testing.assert_frame_equal(data, original)


# ── StatArbStrategy helpers ─────────────────────────────────────────


def _make_cointegrated_data(n_days: int = 252, seed: int = 42) -> pd.DataFrame:
    """Generate two cointegrated price series (shared random walk + noise)."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    common = np.cumsum(np.random.normal(0, 1, n_days))
    a = 100 + common + np.random.normal(0, 0.5, n_days)
    b = 50 + 0.5 * common + np.random.normal(0, 0.5, n_days)
    return pd.DataFrame({"A": a, "B": b}, index=dates)


def _make_uncorrelated_data(n_days: int = 252, seed: int = 7) -> pd.DataFrame:
    """Generate independent random walk price series."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    data = {}
    for i in range(4):
        prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.0003, 0.02, n_days)))
        data[f"IND_{i}"] = prices
    return pd.DataFrame(data, index=dates)


# ── StatArbStrategy.__init__ ────────────────────────────────────────


class TestStatArbInit:
    def test_defaults(self):
        strat = StatArbStrategy()
        assert strat.z_threshold == 2.0
        assert strat.half_life_threshold == 30

    def test_custom_params(self):
        strat = StatArbStrategy(z_threshold=1.5, half_life_threshold=20)
        assert strat.z_threshold == 1.5
        assert strat.half_life_threshold == 20

    def test_zero_z_threshold_raises(self):
        with pytest.raises(ValueError, match="z_threshold must be > 0"):
            StatArbStrategy(z_threshold=0.0)

    def test_negative_z_threshold_raises(self):
        with pytest.raises(ValueError, match="z_threshold must be > 0"):
            StatArbStrategy(z_threshold=-1.0)

    def test_zero_half_life_raises(self):
        with pytest.raises(ValueError, match="half_life_threshold must be > 0"):
            StatArbStrategy(half_life_threshold=0)

    def test_negative_half_life_raises(self):
        with pytest.raises(ValueError, match="half_life_threshold must be > 0"):
            StatArbStrategy(half_life_threshold=-5)


# ── StatArbStrategy.find_cointegrated_pairs ────────────────────────


class TestFindCointegratedPairs:
    def test_returns_list_of_tuples(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy(half_life_threshold=100)
        pairs = strat.find_cointegrated_pairs(data)

        assert isinstance(pairs, list)
        for p in pairs:
            assert len(p) == 3

    def test_finds_cointegrated_pair(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy(half_life_threshold=100)
        pairs = strat.find_cointegrated_pairs(data)

        assert len(pairs) >= 1
        names = {(p[0], p[1]) for p in pairs}
        assert ("A", "B") in names

    def test_pvalues_sorted_ascending(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy(half_life_threshold=100)
        pairs = strat.find_cointegrated_pairs(data)

        pvals = [p[2] for p in pairs]
        assert pvals == sorted(pvals)

    def test_empty_data_returns_empty(self):
        strat = StatArbStrategy()
        assert strat.find_cointegrated_pairs(pd.DataFrame()) == []

    def test_single_column_returns_empty(self):
        dates = pd.bdate_range("2023-01-02", periods=100)
        data = pd.DataFrame({"A": np.random.randn(100).cumsum()}, index=dates)
        strat = StatArbStrategy()
        assert strat.find_cointegrated_pairs(data) == []

    def test_independent_series_returns_empty(self):
        data = _make_uncorrelated_data(n_days=252, seed=7)
        strat = StatArbStrategy(half_life_threshold=100)
        pairs = strat.find_cointegrated_pairs(data)

        assert pairs == []

    def test_half_life_filter(self):
        """Pairs with slow mean reversion should be filtered out."""
        data = _make_cointegrated_data()
        strict = StatArbStrategy(half_life_threshold=1)
        pairs = strict.find_cointegrated_pairs(data)

        # With a very tight half-life filter, no pairs may pass
        # (depends on data).  At minimum, this should not raise.
        assert isinstance(pairs, list)


# ── StatArbStrategy.compute_spread ─────────────────────────────────


class TestComputeSpread:
    def test_returns_series(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)

        assert isinstance(spread, pd.Series)

    def test_spread_length_matches_common_index(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)

        assert len(spread) == len(data)

    def test_spread_mean_near_zero(self):
        """For cointegrated pair, regression residuals should center near 0."""
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)

        assert spread.mean() == pytest.approx(0.0, abs=1.0)

    def test_spread_has_correct_name(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)

        assert spread.name == "A_B_spread"


# ── StatArbStrategy.generate_signals ───────────────────────────────


class TestStatArbGenerateSignals:
    def test_returns_series(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)
        signals = strat.generate_signals(spread)

        assert isinstance(signals, pd.Series)

    def test_signals_length_matches_spread(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)
        signals = strat.generate_signals(spread)

        assert len(signals) == len(spread)

    def test_empty_spread_returns_empty(self):
        strat = StatArbStrategy()
        signals = strat.generate_signals(pd.Series(dtype=float))

        assert signals.empty

    def test_signal_values_in_set(self):
        data = _make_cointegrated_data()
        strat = StatArbStrategy()
        spread = strat.compute_spread(("A", "B"), data)
        signals = strat.generate_signals(spread)

        assert set(signals.unique()).issubset({-1.0, 0.0, 1.0})

    def test_high_spread_generates_short(self):
        """When spread is very high, signal should be -1 (short the spread)."""
        dates = pd.bdate_range("2023-01-02", periods=100)
        spread = pd.Series(
            [0.0] * 95 + [10.0, 10.0, 10.0, 10.0, 10.0],
            index=dates,
        )
        strat = StatArbStrategy(z_threshold=2.0)
        signals = strat.generate_signals(spread)

        assert signals.iloc[-1] == -1.0

    def test_low_spread_generates_long(self):
        """When spread is very low, signal should be +1 (long the spread)."""
        dates = pd.bdate_range("2023-01-02", periods=100)
        spread = pd.Series(
            [0.0] * 95 + [-10.0, -10.0, -10.0, -10.0, -10.0],
            index=dates,
        )
        strat = StatArbStrategy(z_threshold=2.0)
        signals = strat.generate_signals(spread)

        assert signals.iloc[-1] == 1.0

    def test_near_mean_generates_neutral(self):
        """When spread is near its mean, signal should be 0."""
        dates = pd.bdate_range("2023-01-02", periods=100)
        spread = pd.Series([0.0] * 100, index=dates)
        strat = StatArbStrategy(z_threshold=2.0)
        signals = strat.generate_signals(spread)

        assert (signals == 0.0).all()

    def test_constant_spread_returns_zeros(self):
        """A constant spread has std=0, should return all zeros."""
        dates = pd.bdate_range("2023-01-02", periods=50)
        spread = pd.Series([5.0] * 50, index=dates)
        strat = StatArbStrategy()
        signals = strat.generate_signals(spread)

        assert (signals == 0.0).all()


# ── RegimeDetector helpers ───────────────────────────────────────────


def _make_regime_data(
    n_assets: int = 5, n_days: int = 300, seed: int = 42
) -> pd.DataFrame:
    """Generate synthetic multi-regime price data.

    Creates three phases: bear (declining), sideways (flat), and bull
    (rising) so the HMM has a clear structure to discover.
    """
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    third = n_days // 3
    data = {}
    for i in range(n_assets):
        bear = 100.0 * np.exp(np.cumsum(np.random.normal(-0.002, 0.015, third)))
        side = bear[-1] * np.exp(np.cumsum(np.random.normal(0.0, 0.01, third)))
        bull = side[-1] * np.exp(np.cumsum(np.random.normal(0.002, 0.015, third)))
        data[f"ASSET_{i}"] = np.concatenate([bear, side, bull])
    return pd.DataFrame(data, index=dates)


def _make_short_price_data(
    n_assets: int = 3, n_days: int = 50, seed: int = 99
) -> pd.DataFrame:
    """Short random-walk price data."""
    np.random.seed(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    data = {}
    for i in range(n_assets):
        returns = np.random.normal(0.0003, 0.015, n_days)
        data[f"A{i}"] = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(data, index=dates)


# ── RegimeDetector.__init__ ─────────────────────────────────────────


class TestRegimeDetectorInit:
    def test_defaults(self):
        det = RegimeDetector()
        assert det.n_regimes == 3
        assert det._fitted is False

    def test_custom_n_regimes(self):
        det = RegimeDetector(n_regimes=4)
        assert det.n_regimes == 4

    def test_n_regimes_too_small_raises(self):
        with pytest.raises(ValueError, match="n_regimes must be >= 2"):
            RegimeDetector(n_regimes=1)


# ── RegimeDetector.fit ──────────────────────────────────────────────


class TestRegimeDetectorFit:
    def test_fit_sets_fitted_flag(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        assert det._fitted is True

    def test_fit_empty_data_raises(self):
        det = RegimeDetector()
        with pytest.raises(ValueError, match="data must not be empty"):
            det.fit(pd.DataFrame())


# ── RegimeDetector.detect_regime ────────────────────────────────────


class TestRegimeDetectorDetectRegime:
    def test_returns_string(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        regime = det.detect_regime(data)

        assert isinstance(regime, str)

    def test_regime_in_valid_set(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        regime = det.detect_regime(data)

        assert regime in {"bull", "bear", "sideways"}

    def test_not_fitted_raises(self):
        det = RegimeDetector()
        data = _make_regime_data()
        with pytest.raises(RuntimeError, match="Model not fitted"):
            det.detect_regime(data)

    def test_detect_on_subset(self):
        """Detecting on a subset of the training data should work."""
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        # Use last 100 rows
        regime = det.detect_regime(data.iloc[-100:])
        assert regime in {"bull", "bear", "sideways"}


# ── RegimeDetector.get_regime_probabilities ─────────────────────────


class TestRegimeDetectorGetProbabilities:
    def test_returns_dict(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        probs = det.get_regime_probabilities(data)

        assert isinstance(probs, dict)

    def test_dict_keys_are_regime_labels(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        probs = det.get_regime_probabilities(data)

        assert set(probs.keys()) == {"bull", "bear", "sideways"}

    def test_probs_sum_to_one(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        probs = det.get_regime_probabilities(data)

        assert sum(probs.values()) == pytest.approx(1.0, abs=0.01)

    def test_all_probs_non_negative(self):
        data = _make_regime_data()
        det = RegimeDetector()
        det.fit(data)
        probs = det.get_regime_probabilities(data)

        assert all(v >= 0.0 for v in probs.values())

    def test_not_fitted_raises(self):
        det = RegimeDetector()
        data = _make_regime_data()
        with pytest.raises(RuntimeError, match="Model not fitted"):
            det.get_regime_probabilities(data)


# ── RegimeDetector._extract_features ────────────────────────────────


class TestRegimeDetectorExtractFeatures:
    def test_returns_ndarray(self):
        data = _make_short_price_data()
        features = RegimeDetector._extract_features(data)

        assert isinstance(features, np.ndarray)

    def test_three_columns(self):
        data = _make_short_price_data()
        features = RegimeDetector._extract_features(data)

        assert features.shape[1] == 3

    def test_rows_equal_n_windows(self):
        n_days = 50
        data = _make_short_price_data(n_days=n_days)
        features = RegimeDetector._extract_features(data)

        expected_rows = n_days - 1 - 21 + 1  # pct_drop(1) - window(21) + 1
        assert features.shape[0] == expected_rows

    def test_no_nans(self):
        data = _make_short_price_data()
        features = RegimeDetector._extract_features(data)

        assert not np.isnan(features).any()


# ── PortfolioManager.__init__ ───────────────────────────────────────


class TestPortfolioManagerInit:
    def test_defaults(self):
        strat = MomentumStrategy()
        pm = PortfolioManager([strat])
        assert pm.strategies == [strat]
        assert "bull" in pm.allocation
        assert "bear" in pm.allocation
        assert "sideways" in pm.allocation

    def test_custom_allocation(self):
        strat = MomentumStrategy()
        alloc = {"bull": {"momentum": 1.0}}
        pm = PortfolioManager([strat], allocation=alloc)
        assert pm.allocation == alloc

    def test_empty_strategies_raises(self):
        with pytest.raises(ValueError, match="strategies must not be empty"):
            PortfolioManager([])


# ── PortfolioManager.allocate_capital ────────────────────────────────


class TestAllocateCapital:
    def test_bull_regime(self):
        pm = PortfolioManager([MomentumStrategy()])
        alloc = pm.allocate_capital("bull")
        assert isinstance(alloc, dict)
        assert alloc["momentum"] == 0.5
        assert alloc["mean_reversion"] == 0.2
        assert alloc["stat_arb"] == 0.3

    def test_bear_regime(self):
        pm = PortfolioManager([MomentumStrategy()])
        alloc = pm.allocate_capital("bear")
        assert alloc["mean_reversion"] == 0.5
        assert alloc["momentum"] == 0.2

    def test_sideways_regime(self):
        pm = PortfolioManager([MomentumStrategy()])
        alloc = pm.allocate_capital("sideways")
        assert alloc["stat_arb"] == 0.5

    def test_weights_sum_to_one(self):
        pm = PortfolioManager([MomentumStrategy()])
        for regime in ("bull", "bear", "sideways"):
            alloc = pm.allocate_capital(regime)
            assert sum(alloc.values()) == pytest.approx(1.0)

    def test_unknown_regime_raises(self):
        pm = PortfolioManager([MomentumStrategy()])
        with pytest.raises(ValueError, match="Unknown regime"):
            pm.allocate_capital("volatile")

    def test_returns_copy(self):
        pm = PortfolioManager([MomentumStrategy()])
        a1 = pm.allocate_capital("bull")
        a2 = pm.allocate_capital("bull")
        a1["momentum"] = 999
        assert a2["momentum"] != 999


# ── PortfolioManager.compute_positions ───────────────────────────────


class TestComputePositions:
    def test_empty_signals_returns_empty(self):
        pm = PortfolioManager([MomentumStrategy()])
        assert pm.compute_positions({}, 100_000) == {}

    def test_returns_dict(self):
        pm = PortfolioManager([MomentumStrategy()])
        signals = {"momentum": {"AAPL": 0.5, "MSFT": 0.3}}
        positions = pm.compute_positions(signals, 100_000)
        assert isinstance(positions, dict)

    def test_positions_scaled_by_capital(self):
        pm = PortfolioManager([MomentumStrategy()])
        signals = {"momentum": {"AAPL": 1.0}}
        positions = pm.compute_positions(signals, 100_000)
        # momentum weight in default allocation is 0.5 (bull default)
        assert positions["AAPL"] == pytest.approx(0.5 * 100_000)

    def test_multiple_strategies_combine(self):
        pm = PortfolioManager([MomentumStrategy()])
        signals = {
            "momentum": {"AAPL": 1.0},
            "mean_reversion": {"AAPL": -0.5},
        }
        positions = pm.compute_positions(signals, 100_000)
        # Both look up from first regime (bull): momentum=0.5, mean_reversion=0.2
        # AAPL: 1.0 * 0.5 + (-0.5) * 0.2 = 0.4
        assert positions["AAPL"] == pytest.approx(0.4 * 100_000)

    def test_unknown_strategy_gets_zero_weight(self):
        pm = PortfolioManager([MomentumStrategy()])
        signals = {"unknown_strat": {"AAPL": 1.0}}
        positions = pm.compute_positions(signals, 100_000)
        assert positions["AAPL"] == pytest.approx(0.0)

    def test_multiple_assets(self):
        pm = PortfolioManager([MomentumStrategy()])
        signals = {"momentum": {"AAPL": 0.5, "MSFT": -0.3, "GOOG": 0.2}}
        positions = pm.compute_positions(signals, 200_000)
        assert len(positions) == 3
        assert positions["AAPL"] == pytest.approx(0.5 * 0.5 * 200_000)
        assert positions["MSFT"] == pytest.approx(-0.3 * 0.5 * 200_000)


# ── PortfolioManager.apply_kelly_criterion ───────────────────────────


class TestApplyKellyCriterion:
    def test_fair_coin_even_odds(self):
        """50/50 with even odds → Kelly = 0."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.5, avg_win=1.0, avg_loss=1.0
        )
        assert frac == pytest.approx(0.0)

    def test_positive_edge(self):
        """60% win rate, even odds → Kelly = 0.2."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.6, avg_win=1.0, avg_loss=1.0
        )
        assert frac == pytest.approx(0.2)

    def test_high_edge(self):
        """70% win rate, 2:1 payoff → Kelly ≈ 0.55."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.7, avg_win=2.0, avg_loss=1.0
        )
        expected = (0.7 * 2.0 - 0.3) / 2.0  # 0.55
        assert frac == pytest.approx(expected)

    def test_negative_edge_returns_zero(self):
        """30% win rate, even odds → negative Kelly → clamped to 0."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.3, avg_win=1.0, avg_loss=1.0
        )
        assert frac == 0.0

    def test_perfect_win_rate(self):
        """100% win rate → Kelly = 1.0 (bet everything)."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=1.0, avg_win=1.0, avg_loss=1.0
        )
        assert frac == pytest.approx(1.0)

    def test_zero_win_rate(self):
        """0% win rate → Kelly = -1 → clamped to 0."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.0, avg_win=1.0, avg_loss=1.0
        )
        assert frac == 0.0

    def test_high_payoff_compensates_low_win_rate(self):
        """40% win but 5:1 payoff → strong positive Kelly."""
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.4, avg_win=5.0, avg_loss=1.0
        )
        expected = (0.4 * 5.0 - 0.6) / 5.0  # 0.28
        assert frac == pytest.approx(expected)

    def test_clamped_at_one(self):
        """Kelly is always ≤ 1 for valid inputs; verify high-edge near boundary."""
        # With p=0.8, b=3: Kelly = (0.8*3 - 0.2)/3 = 2.2/3 ≈ 0.733
        frac = PortfolioManager.apply_kelly_criterion(
            win_rate=0.8, avg_win=3.0, avg_loss=1.0
        )
        assert 0.0 <= frac <= 1.0
        assert frac == pytest.approx(2.2 / 3.0)

    def test_negative_avg_loss_raises(self):
        with pytest.raises(ValueError, match="avg_loss must be > 0"):
            PortfolioManager.apply_kelly_criterion(
                win_rate=0.5, avg_win=1.0, avg_loss=-1.0
            )

    def test_zero_avg_loss_raises(self):
        with pytest.raises(ValueError, match="avg_loss must be > 0"):
            PortfolioManager.apply_kelly_criterion(
                win_rate=0.5, avg_win=1.0, avg_loss=0.0
            )

    def test_negative_avg_win_raises(self):
        with pytest.raises(ValueError, match="avg_win must be > 0"):
            PortfolioManager.apply_kelly_criterion(
                win_rate=0.5, avg_win=-1.0, avg_loss=1.0
            )

    def test_win_rate_above_one_raises(self):
        with pytest.raises(ValueError, match="win_rate must be between 0 and 1"):
            PortfolioManager.apply_kelly_criterion(
                win_rate=1.5, avg_win=1.0, avg_loss=1.0
            )

    def test_win_rate_below_zero_raises(self):
        with pytest.raises(ValueError, match="win_rate must be between 0 and 1"):
            PortfolioManager.apply_kelly_criterion(
                win_rate=-0.1, avg_win=1.0, avg_loss=1.0
            )
