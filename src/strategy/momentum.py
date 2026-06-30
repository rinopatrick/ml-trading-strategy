import pandas as pd


class MomentumStrategy:
    """Jegadeesh-Titman style momentum strategy.

    Computes momentum as the return over ``lookback_months`` minus the
    most recent ``skip_months`` to avoid short-term reversal effects.
    Assets are ranked by momentum; the top quintile is held long and the
    bottom quintile is held short with equal weights within each group.
    """

    def __init__(self, lookback_months: int = 12, skip_months: int = 1):
        if lookback_months < 2:
            raise ValueError("lookback_months must be >= 2")
        if skip_months < 0:
            raise ValueError("skip_months must be >= 0")
        if skip_months >= lookback_months:
            raise ValueError("skip_months must be < lookback_months")
        self.lookback_months = lookback_months
        self.skip_months = skip_months

    _TRADING_DAYS_PER_MONTH: int = 21

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate momentum signals for each asset.

        Args:
            data: DataFrame where each column is an asset and each row is
                  a date, containing close prices.

        Returns:
            Series of momentum scores (one per asset column), computed as
            the cumulative return from ``lookback_months`` ago to
            ``skip_months`` ago.
        """
        if data.empty:
            return pd.Series(dtype=float)

        lookback_bars = self.lookback_months * self._TRADING_DAYS_PER_MONTH
        skip_bars = self.skip_months * self._TRADING_DAYS_PER_MONTH

        if len(data) < lookback_bars:
            raise ValueError(
                f"Need at least {lookback_bars} rows for "
                f"lookback_months={self.lookback_months}, got {len(data)}"
            )

        price_start = data.iloc[-lookback_bars]

        if skip_bars > 0:
            price_skip = data.iloc[-skip_bars]
            momentum = price_skip / price_start - 1
        else:
            momentum = data.iloc[-1] / price_start - 1

        return momentum

    def get_positions(self, signals: pd.Series, capital: float) -> dict:
        """Convert momentum signals into long/short positions.

        Args:
            signals: Series of momentum scores indexed by asset symbol.
            capital: Total capital to allocate.

        Returns:
            Dict mapping asset symbol to position weight (positive = long,
            negative = short).  Long and short groups each receive half
            the capital, distributed equally within each group.
        """
        if signals.empty:
            return {}

        n = len(signals)
        quintile = max(1, n // 5)

        ranked = signals.sort_values(ascending=False)

        long_assets = ranked.head(quintile).index.tolist()
        short_assets = ranked.tail(quintile).index.tolist()

        positions: dict[str, float] = {}

        long_weight = 0.5 / len(long_assets) if long_assets else 0.0
        for asset in long_assets:
            positions[asset] = long_weight

        short_weight = 0.5 / len(short_assets) if short_assets else 0.0
        for asset in short_assets:
            positions[asset] = -short_weight

        return positions
