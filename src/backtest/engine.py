from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Order:
    """Represents a trade order."""

    asset: str
    quantity: float
    side: str  # "buy" or "sell"
    price: float
    timestamp: str


@dataclass
class Fill:
    """Represents a filled order with transaction costs."""

    order: Order
    fill_price: float
    commission: float
    slippage: float
    timestamp: str


@dataclass
class PortfolioState:
    """Snapshot of portfolio state at a point in time."""

    cash: float
    positions: dict[str, float]  # asset -> quantity held
    holdings_value: float
    total_value: float
    timestamp: str


class BacktestEngine:
    """Event-driven backtesting engine.

    Processes market data chronologically, generates trading signals via a
    strategy, creates orders, and executes them with realistic transaction
    costs (commission + slippage).

    Event flow: Market -> Signal -> Order -> Fill
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy: Any,
        initial_capital: float = 100_000,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
    ):
        if data.empty:
            raise ValueError("data must not be empty")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        if commission_rate < 0:
            raise ValueError("commission_rate must be >= 0")
        if slippage_rate < 0:
            raise ValueError("slippage_rate must be >= 0")

        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate

        self.cash: float = initial_capital
        self.positions: dict[str, float] = {}  # asset -> quantity
        self.equity_curve: list[PortfolioState] = []
        self.fills: list[Fill] = []
        self.orders: list[Order] = []

    def run(self) -> dict:
        """Run the full backtest over all dates in the data.

        Returns:
            Dict with summary metrics: total_return, sharpe_ratio,
            max_drawdown, num_trades, equity_curve (list of PortfolioState).
        """
        dates = self.data.index

        for date in dates:
            date_str = str(date) if not isinstance(date, str) else date
            self.process_market_event(date_str)

        return self._compute_metrics()

    def process_market_event(self, date: str) -> None:
        """Process a single market data event.

        Generates signals from the strategy using all data up to and
        including the given date, then converts signals to orders and
        executes them.

        Args:
            date: Date string matching an index entry in self.data.
        """
        # Build a lookback window ending at this date
        loc = self.data.index.get_loc(date)
        window = self.data.iloc[: loc + 1]

        # Generate signals from strategy; skip if insufficient data
        try:
            signals = self.strategy.generate_signals(window)
        except (ValueError, IndexError):
            signals = pd.Series(dtype=float)

        # Convert signals to target positions
        target_positions = self._signals_to_targets(signals, date)

        # Generate orders to reach target positions
        current_prices = self.data.loc[date]
        orders = self.generate_orders(target_positions, current_prices)

        # Execute orders
        self.execute_orders(orders, current_prices)

        # Record portfolio state
        holdings_value = sum(
            qty * current_prices[asset]
            for asset, qty in self.positions.items()
            if asset in current_prices.index
        )
        total_value = self.cash + holdings_value
        self.equity_curve.append(
            PortfolioState(
                cash=self.cash,
                positions=dict(self.positions),
                holdings_value=holdings_value,
                total_value=total_value,
                timestamp=str(date),
            )
        )

    def _signals_to_targets(
        self, signals: pd.Series, date: str
    ) -> dict[str, float]:
        """Convert strategy signals to target position quantities.

        Args:
            signals: Signal weights per asset from the strategy.
            date: Current date for price lookup.

        Returns:
            Dict mapping asset to target quantity of shares/units.
        """
        if signals.empty:
            return {}

        current_prices = self.data.loc[date]
        total_value = self.cash + sum(
            qty * current_prices.get(asset, 0.0)
            for asset, qty in self.positions.items()
        )

        targets: dict[str, float] = {}
        for asset, weight in signals.items():
            if asset not in current_prices.index:
                continue
            price = current_prices[asset]
            if price <= 0:
                continue
            dollar_amount = weight * total_value
            targets[asset] = dollar_amount / price

        return targets

    def generate_orders(
        self, targets: dict[str, float], prices: pd.Series
    ) -> list[Order]:
        """Generate orders to move from current positions to targets.

        Args:
            targets: Target position quantities per asset.
            prices: Current prices per asset.

        Returns:
            List of Order objects to reach target positions.
        """
        orders: list[Order] = []

        # Orders to adjust existing positions
        for asset, target_qty in targets.items():
            current_qty = self.positions.get(asset, 0.0)
            diff = target_qty - current_qty
            if abs(diff) < 1e-8:
                continue

            price = prices.get(asset, 0.0)
            if price <= 0:
                continue

            side = "buy" if diff > 0 else "sell"
            orders.append(
                Order(
                    asset=asset,
                    quantity=abs(diff),
                    side=side,
                    price=price,
                    timestamp=str(prices.name)
                    if hasattr(prices, "name")
                    else "",
                )
            )

        # Orders to close positions not in targets
        for asset in list(self.positions.keys()):
            if asset not in targets and self.positions[asset] != 0.0:
                price = prices.get(asset, 0.0)
                if price <= 0:
                    continue
                orders.append(
                    Order(
                        asset=asset,
                        quantity=abs(self.positions[asset]),
                        side="sell",
                        price=price,
                        timestamp=str(prices.name)
                        if hasattr(prices, "name")
                        else "",
                    )
                )

        self.orders.extend(orders)
        return orders

    def execute_orders(
        self, orders: list[Order], prices: pd.Series
    ) -> list[Fill]:
        """Execute orders with transaction costs (commission + slippage).

        Args:
            orders: Orders to execute.
            prices: Current prices for slippage calculation.

        Returns:
            List of Fill objects representing executed trades.
        """
        fills: list[Fill] = []

        for order in orders:
            # Apply slippage: buy at slightly higher, sell at slightly lower
            slippage = order.price * self.slippage_rate
            if order.side == "buy":
                fill_price = order.price + slippage
            else:
                fill_price = order.price - slippage

            # Commission
            notional = fill_price * order.quantity
            commission = notional * self.commission_rate

            # Update cash and positions
            if order.side == "buy":
                self.cash -= notional + commission
                self.positions[order.asset] = (
                    self.positions.get(order.asset, 0.0) + order.quantity
                )
            else:
                self.cash += notional - commission
                self.positions[order.asset] = (
                    self.positions.get(order.asset, 0.0) - order.quantity
                )

            # Clean up zero positions
            if abs(self.positions.get(order.asset, 0.0)) < 1e-8:
                self.positions.pop(order.asset, None)

            fill = Fill(
                order=order,
                fill_price=fill_price,
                commission=commission,
                slippage=slippage,
                timestamp=order.timestamp,
            )
            fills.append(fill)
            self.fills.append(fill)

        return fills

    def _compute_metrics(self) -> dict:
        """Compute backtest summary metrics from the equity curve.

        Returns:
            Dict with total_return, sharpe_ratio, max_drawdown,
            num_trades, and equity_curve.
        """
        if not self.equity_curve:
            return {
                "total_return": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "num_trades": len(self.fills),
                "equity_curve": [],
            }

        values = pd.Series(
            [s.total_value for s in self.equity_curve],
            index=[s.timestamp for s in self.equity_curve],
        )

        total_return = (values.iloc[-1] / self.initial_capital) - 1.0

        # Daily returns for Sharpe
        daily_returns = values.pct_change().dropna()
        if len(daily_returns) > 1 and daily_returns.std() > 0:
            sharpe = (
                daily_returns.mean() / daily_returns.std() * np.sqrt(252)
            )
        else:
            sharpe = 0.0

        # Max drawdown
        cummax = values.cummax()
        drawdown = (values - cummax) / cummax
        max_drawdown = float(drawdown.min())

        return {
            "total_return": total_return,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "num_trades": len(self.fills),
            "equity_curve": self.equity_curve,
        }
