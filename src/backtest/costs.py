"""Transaction cost model for backtesting.

Provides commission, slippage, and market impact calculations for
stocks and crypto assets.
"""

COMMISSION_RATES: dict[str, float] = {
    "stock": 0.001,
    "crypto": 0.001,
}

SLIPPAGE_RATES: dict[str, float] = {
    "stock": 0.0005,
    "crypto": 0.002,
}


def calculate_commission(trade_value: float, asset_type: str) -> float:
    """Calculate commission cost.

    Args:
        trade_value: Notional value of the trade.
        asset_type: ``"stock"`` or ``"crypto"``.

    Returns:
        Commission amount in currency units.

    Raises:
        ValueError: If trade_value is negative or asset_type is unknown.
    """
    if trade_value < 0:
        raise ValueError("trade_value must be >= 0")
    if asset_type not in COMMISSION_RATES:
        raise ValueError(f"Unknown asset_type: {asset_type!r}")
    return trade_value * COMMISSION_RATES[asset_type]


def calculate_slippage(
    trade_value: float, volume: float, asset_type: str
) -> float:
    """Calculate slippage cost.

    Slippage scales with the base rate for the asset type and increases
    when the trade is large relative to volume.

    Args:
        trade_value: Notional value of the trade.
        volume: Average daily volume in currency units.
        asset_type: ``"stock"`` or ``"crypto"``.

    Returns:
        Slippage amount in currency units.

    Raises:
        ValueError: If trade_value is negative, volume is non-positive,
            or asset_type is unknown.
    """
    if trade_value < 0:
        raise ValueError("trade_value must be >= 0")
    if volume <= 0:
        raise ValueError("volume must be > 0")
    if asset_type not in SLIPPAGE_RATES:
        raise ValueError(f"Unknown asset_type: {asset_type!r}")

    base_rate = SLIPPAGE_RATES[asset_type]
    participation = trade_value / volume
    return trade_value * base_rate * (1 + participation)


def calculate_market_impact(
    trade_value: float, volume: float, volatility: float
) -> float:
    """Calculate market impact cost using a square-root model.

    Market impact = volatility * sqrt(trade_value / volume) * trade_value

    Args:
        trade_value: Notional value of the trade.
        volume: Average daily volume in currency units.
        volatility: Annualized volatility (e.g. 0.20 for 20%).

    Returns:
        Market impact amount in currency units.

    Raises:
        ValueError: If trade_value is negative, volume is non-positive,
            or volatility is negative.
    """
    if trade_value < 0:
        raise ValueError("trade_value must be >= 0")
    if volume <= 0:
        raise ValueError("volume must be > 0")
    if volatility < 0:
        raise ValueError("volatility must be >= 0")

    participation_rate = trade_value / volume
    return volatility * participation_rate**0.5 * trade_value


def calculate_total_costs(
    trade_value: float,
    volume: float,
    asset_type: str,
    volatility: float,
) -> float:
    """Calculate total transaction costs.

    Sums commission, slippage, and market impact.

    Args:
        trade_value: Notional value of the trade.
        volume: Average daily volume in currency units.
        asset_type: ``"stock"`` or ``"crypto"``.
        volatility: Annualized volatility.

    Returns:
        Total cost in currency units.
    """
    commission = calculate_commission(trade_value, asset_type)
    slippage = calculate_slippage(trade_value, volume, asset_type)
    market_impact = calculate_market_impact(trade_value, volume, volatility)
    return commission + slippage + market_impact
