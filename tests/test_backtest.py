import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import (
    calculate_commission,
    calculate_market_impact,
    calculate_slippage,
    calculate_total_costs,
)
from src.backtest.engine import BacktestEngine, Fill, Order, PortfolioState
from src.backtest.metrics import (
    compute_all_metrics,
    compute_calmar_ratio,
    compute_max_drawdown,
    compute_profit_factor,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_win_rate,
)
from src.strategy.momentum import MomentumStrategy


# ── Helpers ────────────────────────────────────────────────────────


def _make_price_data(
    n_assets: int = 5, n_days: int = 252, seed: int = 42
) -> pd.DataFrame:
    """Generate synthetic multi-asset daily close prices."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    data = {}
    for i in range(n_assets):
        returns = np.random.normal(loc=0.0003, scale=0.015, size=n_days)
        prices = 100.0 * np.exp(np.cumsum(returns))
        data[f"ASSET_{i}"] = prices
    return pd.DataFrame(data, index=dates)


def _make_simple_data() -> pd.DataFrame:
    """Minimal 3-day, 2-asset DataFrame for deterministic tests."""
    dates = pd.bdate_range("2024-01-02", periods=3)
    return pd.DataFrame(
        {"A": [100.0, 105.0, 110.0], "B": [200.0, 190.0, 195.0]},
        index=dates,
    )


class _BuyAndHoldStrategy:
    """Test strategy: allocates equal weight to all assets every bar."""

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if data.empty:
            return pd.Series(dtype=float)
        n = len(data.columns)
        return pd.Series(1.0 / n, index=data.columns)


class _NoTradeStrategy:
    """Test strategy: generates zero-weight signals (no trades)."""

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if data.empty:
            return pd.Series(dtype=float)
        return pd.Series(0.0, index=data.columns)


# ── BacktestEngine.__init__ ────────────────────────────────────────


class TestBacktestEngineInit:
    def test_defaults(self):
        data = _make_price_data()
        strat = _BuyAndHoldStrategy()
        engine = BacktestEngine(data, strat)

        assert engine.initial_capital == 100_000
        assert engine.commission_rate == 0.001
        assert engine.slippage_rate == 0.0005
        assert engine.cash == 100_000
        assert engine.positions == {}

    def test_custom_capital(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy(), initial_capital=50_000)
        assert engine.initial_capital == 50_000
        assert engine.cash == 50_000

    def test_custom_rates(self):
        data = _make_price_data()
        engine = BacktestEngine(
            data, _BuyAndHoldStrategy(), commission_rate=0.01, slippage_rate=0.001
        )
        assert engine.commission_rate == 0.01
        assert engine.slippage_rate == 0.001

    def test_empty_data_raises(self):
        with pytest.raises(ValueError, match="data must not be empty"):
            BacktestEngine(pd.DataFrame(), _BuyAndHoldStrategy())

    def test_zero_capital_raises(self):
        data = _make_price_data()
        with pytest.raises(ValueError, match="initial_capital must be > 0"):
            BacktestEngine(data, _BuyAndHoldStrategy(), initial_capital=0)

    def test_negative_capital_raises(self):
        data = _make_price_data()
        with pytest.raises(ValueError, match="initial_capital must be > 0"):
            BacktestEngine(data, _BuyAndHoldStrategy(), initial_capital=-1)

    def test_negative_commission_raises(self):
        data = _make_price_data()
        with pytest.raises(ValueError, match="commission_rate must be >= 0"):
            BacktestEngine(data, _BuyAndHoldStrategy(), commission_rate=-0.01)

    def test_negative_slippage_raises(self):
        data = _make_price_data()
        with pytest.raises(ValueError, match="slippage_rate must be >= 0"):
            BacktestEngine(data, _BuyAndHoldStrategy(), slippage_rate=-0.01)


# ── BacktestEngine.run ─────────────────────────────────────────────


class TestBacktestEngineRun:
    def test_returns_dict_with_metrics(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine.run()

        assert isinstance(result, dict)
        assert "total_return" in result
        assert "sharpe_ratio" in result
        assert "max_drawdown" in result
        assert "num_trades" in result
        assert "equity_curve" in result

    def test_equity_curve_length_matches_data(self):
        data = _make_price_data(n_days=100)
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine.run()

        assert len(result["equity_curve"]) == len(data)

    def test_no_trade_strategy_preserves_capital(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _NoTradeStrategy())
        result = engine.run()

        # With no trades, total return should be ~0
        assert result["total_return"] == pytest.approx(0.0, abs=0.001)
        assert result["num_trades"] == 0

    def test_buy_and_hold_changes_equity(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine.run()

        # Should have trades
        assert result["num_trades"] > 0
        # Equity curve values should differ from initial capital
        values = [s.total_value for s in result["equity_curve"]]
        assert not all(v == 100_000 for v in values)

    def test_sharpe_ratio_is_finite(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine.run()

        assert np.isfinite(result["sharpe_ratio"])

    def test_max_drawdown_is_non_positive(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine.run()

        assert result["max_drawdown"] <= 0.0

    def test_total_return_zero_commission_slippage(self):
        data = _make_price_data()
        engine = BacktestEngine(
            data, _BuyAndHoldStrategy(), commission_rate=0.0, slippage_rate=0.0
        )
        result = engine.run()

        # Without costs, return should differ from with costs
        engine_with_costs = BacktestEngine(
            data, _BuyAndHoldStrategy(), commission_rate=0.01, slippage_rate=0.01
        )
        result_with_costs = engine_with_costs.run()

        # With costs should have lower return
        assert result["total_return"] >= result_with_costs["total_return"]


# ── BacktestEngine.process_market_event ────────────────────────────


class TestProcessMarketEvent:
    def test_updates_equity_curve(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())

        date_str = str(data.index[0])
        engine.process_market_event(date_str)

        assert len(engine.equity_curve) == 1
        assert engine.equity_curve[0].timestamp == date_str

    def test_portfolio_state_has_correct_fields(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.process_market_event(str(data.index[0]))

        state = engine.equity_curve[0]
        assert isinstance(state, PortfolioState)
        assert hasattr(state, "cash")
        assert hasattr(state, "positions")
        assert hasattr(state, "holdings_value")
        assert hasattr(state, "total_value")
        assert hasattr(state, "timestamp")

    def test_total_value_equals_cash_plus_holdings(self):
        data = _make_price_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())

        for date in data.index:
            engine.process_market_event(str(date))

        for state in engine.equity_curve:
            assert state.total_value == pytest.approx(
                state.cash + state.holdings_value, abs=0.01
            )


# ── BacktestEngine.generate_orders ─────────────────────────────────


class TestGenerateOrders:
    def test_returns_list_of_orders(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        prices = data.iloc[0]
        targets = {"A": 50.0, "B": 25.0}

        orders = engine.generate_orders(targets, prices)

        assert isinstance(orders, list)
        for order in orders:
            assert isinstance(order, Order)

    def test_buy_order_for_new_position(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        prices = data.iloc[0]
        targets = {"A": 50.0}

        orders = engine.generate_orders(targets, prices)

        assert len(orders) == 1
        assert orders[0].asset == "A"
        assert orders[0].side == "buy"
        assert orders[0].quantity == pytest.approx(50.0)

    def test_sell_order_to_close_position(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 50.0
        prices = data.iloc[0]

        orders = engine.generate_orders({}, prices)

        assert len(orders) == 1
        assert orders[0].asset == "A"
        assert orders[0].side == "sell"
        assert orders[0].quantity == pytest.approx(50.0)

    def test_no_order_when_position_matches_target(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 50.0
        prices = data.iloc[0]
        targets = {"A": 50.0}

        orders = engine.generate_orders(targets, prices)

        assert len(orders) == 0

    def test_partial_adjustment_order(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 30.0
        prices = data.iloc[0]
        targets = {"A": 50.0}

        orders = engine.generate_orders(targets, prices)

        assert len(orders) == 1
        assert orders[0].quantity == pytest.approx(20.0)
        assert orders[0].side == "buy"

    def test_order_accumulated_in_orders_list(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        prices = data.iloc[0]

        engine.generate_orders({"A": 10.0}, prices)
        engine.generate_orders({"B": 20.0}, prices)

        assert len(engine.orders) == 2


# ── BacktestEngine.execute_orders ──────────────────────────────────


class TestExecuteOrders:
    def test_returns_list_of_fills(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        fills = engine.execute_orders([order], prices)

        assert isinstance(fills, list)
        assert len(fills) == 1
        assert isinstance(fills[0], Fill)

    def test_buy_reduces_cash(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        initial_cash = engine.cash
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)

        assert engine.cash < initial_cash

    def test_sell_increases_cash(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 10.0
        initial_cash = engine.cash
        order = Order(asset="A", quantity=10.0, side="sell", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)

        assert engine.cash > initial_cash

    def test_buy_increases_position(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)

        assert engine.positions["A"] == pytest.approx(10.0)

    def test_sell_decreases_position(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 20.0
        order = Order(asset="A", quantity=10.0, side="sell", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)

        assert engine.positions["A"] == pytest.approx(10.0)

    def test_full_sell_removes_position(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.positions["A"] = 10.0
        order = Order(asset="A", quantity=10.0, side="sell", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)

        assert "A" not in engine.positions

    def test_slippage_buy_price_above_market(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy(), slippage_rate=0.01)
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        fills = engine.execute_orders([order], prices)

        assert fills[0].fill_price > 100.0
        assert fills[0].fill_price == pytest.approx(101.0)

    def test_slippage_sell_price_below_market(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy(), slippage_rate=0.01)
        order = Order(asset="A", quantity=10.0, side="sell", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        fills = engine.execute_orders([order], prices)

        assert fills[0].fill_price < 100.0
        assert fills[0].fill_price == pytest.approx(99.0)

    def test_commission_charged(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy(), commission_rate=0.01)
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        fills = engine.execute_orders([order], prices)

        assert fills[0].commission > 0

    def test_fills_accumulated(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        engine.execute_orders([order], prices)
        engine.execute_orders([order], prices)

        assert len(engine.fills) == 2

    def test_zero_commission_slippage(self):
        data = _make_simple_data()
        engine = BacktestEngine(
            data, _BuyAndHoldStrategy(), commission_rate=0.0, slippage_rate=0.0
        )
        order = Order(asset="A", quantity=10.0, side="buy", price=100.0, timestamp="t")
        prices = pd.Series({"A": 100.0})

        fills = engine.execute_orders([order], prices)

        assert fills[0].fill_price == pytest.approx(100.0)
        assert fills[0].commission == pytest.approx(0.0)
        assert fills[0].slippage == pytest.approx(0.0)


# ── BacktestEngine._compute_metrics ────────────────────────────────


class TestComputeMetrics:
    def test_empty_equity_curve(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        result = engine._compute_metrics()

        assert result["total_return"] == 0.0
        assert result["sharpe_ratio"] == 0.0
        assert result["max_drawdown"] == 0.0
        assert result["num_trades"] == 0
        assert result["equity_curve"] == []

    def test_total_return_calculation(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _NoTradeStrategy())
        engine.equity_curve = [
            PortfolioState(cash=100_000, positions={}, holdings_value=0, total_value=100_000, timestamp="t1"),
            PortfolioState(cash=105_000, positions={}, holdings_value=0, total_value=105_000, timestamp="t2"),
        ]
        result = engine._compute_metrics()

        assert result["total_return"] == pytest.approx(0.05)

    def test_max_drawdown_calculation(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _NoTradeStrategy())
        engine.equity_curve = [
            PortfolioState(cash=100, positions={}, holdings_value=0, total_value=100, timestamp="t1"),
            PortfolioState(cash=110, positions={}, holdings_value=0, total_value=110, timestamp="t2"),
            PortfolioState(cash=90, positions={}, holdings_value=0, total_value=90, timestamp="t3"),
        ]
        result = engine._compute_metrics()

        # Drawdown from 110 to 90 = (90-110)/110 ≈ -0.1818
        assert result["max_drawdown"] == pytest.approx(-20 / 110, abs=0.001)

    def test_num_trades_reflects_fills(self):
        data = _make_simple_data()
        engine = BacktestEngine(data, _BuyAndHoldStrategy())
        engine.fills = [
            Fill(
                order=Order("A", 10, "buy", 100, "t"),
                fill_price=100, commission=1, slippage=0, timestamp="t"
            ),
        ]
        result = engine._compute_metrics()

        assert result["num_trades"] == 1


# ── Order / Fill / PortfolioState dataclasses ──────────────────────


class TestDataclasses:
    def test_order_fields(self):
        o = Order(asset="AAPL", quantity=10, side="buy", price=150.0, timestamp="t")
        assert o.asset == "AAPL"
        assert o.quantity == 10
        assert o.side == "buy"

    def test_fill_fields(self):
        order = Order("AAPL", 10, "buy", 150.0, "t")
        f = Fill(order=order, fill_price=151.0, commission=1.5, slippage=1.0, timestamp="t")
        assert f.fill_price == 151.0
        assert f.commission == 1.5

    def test_portfolio_state_fields(self):
        ps = PortfolioState(
            cash=50_000, positions={"A": 100}, holdings_value=50_000,
            total_value=100_000, timestamp="t",
        )
        assert ps.total_value == 100_000
        assert ps.positions["A"] == 100


# ── Integration: full run with real strategy ───────────────────────


class TestIntegrationWithMomentumStrategy:
    def test_full_backtest_completes(self):
        data = _make_price_data(n_assets=20, n_days=252)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        engine = BacktestEngine(data, strat)
        result = engine.run()

        assert len(result["equity_curve"]) == len(data)
        assert np.isfinite(result["total_return"])
        assert np.isfinite(result["sharpe_ratio"])
        assert result["max_drawdown"] <= 0.0

    def test_equity_curve_starts_near_initial_capital(self):
        data = _make_price_data(n_assets=20, n_days=252)
        strat = MomentumStrategy(lookback_months=12, skip_months=1)
        engine = BacktestEngine(data, strat)
        result = engine.run()

        # First bar: strategy generates signal, trades happen, value should be close
        first_value = result["equity_curve"][0].total_value
        assert first_value == pytest.approx(100_000, rel=0.05)


# ── Transaction Cost Model ─────────────────────────────────────────


class TestCalculateCommission:
    def test_stock_commission(self):
        assert calculate_commission(10_000, "stock") == pytest.approx(10.0)

    def test_crypto_commission(self):
        assert calculate_commission(10_000, "crypto") == pytest.approx(10.0)

    def test_zero_trade_value(self):
        assert calculate_commission(0, "stock") == pytest.approx(0.0)

    def test_negative_trade_value_raises(self):
        with pytest.raises(ValueError, match="trade_value must be >= 0"):
            calculate_commission(-100, "stock")

    def test_unknown_asset_type_raises(self):
        with pytest.raises(ValueError, match="Unknown asset_type"):
            calculate_commission(100, "bond")


class TestCalculateSlippage:
    def test_stock_slippage_low_participation(self):
        # participation = 1000/1_000_000 = 0.001
        result = calculate_slippage(1_000, 1_000_000, "stock")
        expected = 1_000 * 0.0005 * (1 + 0.001)
        assert result == pytest.approx(expected)

    def test_crypto_slippage_higher_than_stock(self):
        stock = calculate_slippage(1_000, 1_000_000, "stock")
        crypto = calculate_slippage(1_000, 1_000_000, "crypto")
        assert crypto > stock

    def test_slippage_increases_with_participation(self):
        low = calculate_slippage(1_000, 1_000_000, "stock")
        high = calculate_slippage(100_000, 1_000_000, "stock")
        assert high > low

    def test_zero_trade_value(self):
        assert calculate_slippage(0, 1_000_000, "stock") == pytest.approx(0.0)

    def test_negative_trade_value_raises(self):
        with pytest.raises(ValueError, match="trade_value must be >= 0"):
            calculate_slippage(-100, 1_000_000, "stock")

    def test_zero_volume_raises(self):
        with pytest.raises(ValueError, match="volume must be > 0"):
            calculate_slippage(100, 0, "stock")

    def test_unknown_asset_type_raises(self):
        with pytest.raises(ValueError, match="Unknown asset_type"):
            calculate_slippage(100, 1_000_000, "etf")


class TestCalculateMarketImpact:
    def test_zero_trade_value(self):
        assert calculate_market_impact(0, 1_000_000, 0.2) == pytest.approx(0.0)

    def test_zero_volatility(self):
        assert calculate_market_impact(10_000, 1_000_000, 0.0) == pytest.approx(0.0)

    def test_increases_with_trade_size(self):
        small = calculate_market_impact(1_000, 1_000_000, 0.2)
        large = calculate_market_impact(100_000, 1_000_000, 0.2)
        assert large > small

    def test_increases_with_volatility(self):
        low_vol = calculate_market_impact(10_000, 1_000_000, 0.1)
        high_vol = calculate_market_impact(10_000, 1_000_000, 0.4)
        assert high_vol > low_vol

    def test_decreases_with_volume(self):
        low_vol = calculate_market_impact(10_000, 100_000, 0.2)
        high_vol = calculate_market_impact(10_000, 10_000_000, 0.2)
        assert low_vol > high_vol

    def test_negative_trade_value_raises(self):
        with pytest.raises(ValueError, match="trade_value must be >= 0"):
            calculate_market_impact(-100, 1_000_000, 0.2)

    def test_zero_volume_raises(self):
        with pytest.raises(ValueError, match="volume must be > 0"):
            calculate_market_impact(100, 0, 0.2)

    def test_negative_volatility_raises(self):
        with pytest.raises(ValueError, match="volatility must be >= 0"):
            calculate_market_impact(100, 1_000_000, -0.1)


class TestCalculateTotalCosts:
    def test_sums_all_components(self):
        trade_value = 50_000
        volume = 1_000_000
        asset_type = "stock"
        volatility = 0.25

        total = calculate_total_costs(trade_value, volume, asset_type, volatility)
        expected = (
            calculate_commission(trade_value, asset_type)
            + calculate_slippage(trade_value, volume, asset_type)
            + calculate_market_impact(trade_value, volume, volatility)
        )
        assert total == pytest.approx(expected)

    def test_crypto_costs_higher_than_stock(self):
        stock = calculate_total_costs(50_000, 1_000_000, "stock", 0.25)
        crypto = calculate_total_costs(50_000, 1_000_000, "crypto", 0.25)
        assert crypto > stock

    def test_costs_are_positive(self):
        result = calculate_total_costs(10_000, 500_000, "stock", 0.3)
        assert result > 0

    def test_zero_trade_value_gives_zero(self):
        result = calculate_total_costs(0, 1_000_000, "stock", 0.2)
        assert result == pytest.approx(0.0)


# ── Performance Metrics ─────────────────────────────────────────────


def _make_returns(n: int = 252, seed: int = 42) -> pd.Series:
    """Generate synthetic daily returns."""
    np.random.seed(seed)
    return pd.Series(np.random.normal(loc=0.0004, scale=0.015, size=n))


def _make_equity_curve(n: int = 252, seed: int = 42) -> pd.Series:
    """Generate synthetic equity curve from returns."""
    returns = _make_returns(n, seed)
    values = 100_000 * (1 + returns).cumprod()
    dates = pd.bdate_range("2023-01-02", periods=n)
    return pd.Series(values.values, index=dates)


def _make_trades() -> list:
    """Generate a sample trade list."""
    return [
        {"pnl": 500.0},
        {"pnl": -200.0},
        {"pnl": 300.0},
        {"pnl": -100.0},
        {"pnl": 150.0},
    ]


class TestComputeSharpeRatio:
    def test_positive_returns_give_positive_sharpe(self):
        returns = _make_returns()
        sharpe = compute_sharpe_ratio(returns)
        assert np.isfinite(sharpe)

    def test_empty_returns_gives_zero(self):
        assert compute_sharpe_ratio(pd.Series(dtype=float)) == 0.0

    def test_single_return_gives_zero(self):
        assert compute_sharpe_ratio(pd.Series([0.01])) == 0.0

    def test_constant_returns_gives_zero(self):
        returns = pd.Series([0.001] * 100)
        assert compute_sharpe_ratio(returns) == 0.0

    def test_custom_risk_free_rate(self):
        returns = _make_returns()
        sharpe_low = compute_sharpe_ratio(returns, risk_free_rate=0.01)
        sharpe_high = compute_sharpe_ratio(returns, risk_free_rate=0.10)
        # Higher risk-free rate should lower the Sharpe ratio
        assert sharpe_low >= sharpe_high


class TestComputeSortinoRatio:
    def test_returns_finite_value(self):
        returns = _make_returns()
        sortino = compute_sortino_ratio(returns)
        assert np.isfinite(sortino)

    def test_empty_returns_gives_zero(self):
        assert compute_sortino_ratio(pd.Series(dtype=float)) == 0.0

    def test_single_return_gives_zero(self):
        assert compute_sortino_ratio(pd.Series([0.01])) == 0.0

    def test_all_positive_returns_gives_zero(self):
        returns = pd.Series([0.01, 0.02, 0.005, 0.015])
        assert compute_sortino_ratio(returns) == 0.0

    def test_sortino_ge_sharpe_for_negative_skew(self):
        # When there are downside returns, Sortino >= Sharpe
        returns = _make_returns()
        sharpe = compute_sharpe_ratio(returns)
        sortino = compute_sortino_ratio(returns)
        # Sortino typically >= Sharpe since it only penalizes downside
        assert sortino >= sharpe


class TestComputeMaxDrawdown:
    def test_monotonic_curve_gives_zero(self):
        curve = pd.Series([100, 110, 120, 130, 140])
        assert compute_max_drawdown(curve) == pytest.approx(0.0)

    def test_known_drawdown(self):
        curve = pd.Series([100, 110, 90, 95, 80])
        # Max drawdown: from 110 to 80 = -30/110 ≈ -0.2727
        assert compute_max_drawdown(curve) == pytest.approx(-30 / 110, abs=0.001)

    def test_empty_curve_gives_zero(self):
        assert compute_max_drawdown(pd.Series(dtype=float)) == 0.0

    def test_result_is_non_positive(self):
        curve = _make_equity_curve()
        assert compute_max_drawdown(curve) <= 0.0


class TestComputeCalmarRatio:
    def test_positive_returns_positive_calmar(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        calmar = compute_calmar_ratio(returns, max_dd=-0.10)
        assert calmar > 0

    def test_zero_drawdown_gives_zero(self):
        returns = _make_returns()
        assert compute_calmar_ratio(returns, max_dd=0.0) == 0.0

    def test_larger_drawdown_gives_smaller_calmar(self):
        returns = _make_returns()
        calmar_shallow = compute_calmar_ratio(returns, max_dd=-0.05)
        calmar_deep = compute_calmar_ratio(returns, max_dd=-0.30)
        assert calmar_shallow > calmar_deep


class TestComputeWinRate:
    def test_known_win_rate(self):
        trades = _make_trades()
        # 3 wins out of 5 trades
        assert compute_win_rate(trades) == pytest.approx(0.6)

    def test_all_wins(self):
        trades = [{"pnl": 100}, {"pnl": 200}]
        assert compute_win_rate(trades) == pytest.approx(1.0)

    def test_all_losses(self):
        trades = [{"pnl": -100}, {"pnl": -200}]
        assert compute_win_rate(trades) == pytest.approx(0.0)

    def test_empty_trades_gives_zero(self):
        assert compute_win_rate([]) == 0.0

    def test_works_with_objects(self):
        from dataclasses import dataclass

        @dataclass
        class Trade:
            pnl: float

        trades = [Trade(100), Trade(-50), Trade(200)]
        assert compute_win_rate(trades) == pytest.approx(2 / 3)


class TestComputeProfitFactor:
    def test_known_profit_factor(self):
        trades = _make_trades()
        # Gross profit: 500 + 300 + 150 = 950
        # Gross loss: 200 + 100 = 300
        assert compute_profit_factor(trades) == pytest.approx(950 / 300)

    def test_no_losses_gives_zero(self):
        trades = [{"pnl": 100}, {"pnl": 200}]
        assert compute_profit_factor(trades) == 0.0

    def test_no_profits_gives_zero(self):
        trades = [{"pnl": -100}, {"pnl": -200}]
        assert compute_profit_factor(trades) == 0.0

    def test_empty_trades_gives_zero(self):
        assert compute_profit_factor([]) == 0.0


class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        equity_curve = _make_equity_curve()
        trades = _make_trades()
        metrics = compute_all_metrics(equity_curve, trades)

        expected_keys = {
            "total_return",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "calmar_ratio",
            "win_rate",
            "profit_factor",
        }
        assert set(metrics.keys()) == expected_keys

    def test_all_values_finite(self):
        equity_curve = _make_equity_curve()
        trades = _make_trades()
        metrics = compute_all_metrics(equity_curve, trades)

        for key, val in metrics.items():
            assert np.isfinite(val), f"{key} is not finite: {val}"

    def test_empty_equity_curve(self):
        metrics = compute_all_metrics(pd.Series(dtype=float), [])
        assert metrics["total_return"] == 0.0
        assert metrics["sharpe_ratio"] == 0.0
        assert metrics["max_drawdown"] == 0.0

    def test_total_return_matches_manual(self):
        equity_curve = pd.Series([100_000, 105_000, 110_000])
        metrics = compute_all_metrics(equity_curve, [{"pnl": 100}])
        assert metrics["total_return"] == pytest.approx(0.10)
