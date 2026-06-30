import numpy as np
import pandas as pd
from itertools import combinations
from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


class StatArbStrategy:
    """Statistical arbitrage (pairs trading) strategy.

    Finds cointegrated pairs via the Engle-Granger test, computes the
    spread as the residual of a linear regression, and generates trading
    signals when the spread deviates beyond a z-score threshold.

    Parameters
    ----------
    z_threshold : float
        Number of standard deviations at which to enter a trade.
    half_life_threshold : float
        Maximum acceptable half-life (in trading days) for mean reversion
        of the spread.  Pairs with slower reversion are discarded.
    """

    def __init__(
        self,
        z_threshold: float = 2.0,
        half_life_threshold: float = 30,
    ):
        if z_threshold <= 0:
            raise ValueError("z_threshold must be > 0")
        if half_life_threshold <= 0:
            raise ValueError("half_life_threshold must be > 0")
        self.z_threshold = z_threshold
        self.half_life_threshold = half_life_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_cointegrated_pairs(self, data: pd.DataFrame) -> list[tuple]:
        """Find cointegrated pairs using the Engle-Granger test.

        Parameters
        ----------
        data : pd.DataFrame
            Price matrix with assets as columns and dates as rows.

        Returns
        -------
        list[tuple]
            Each element is ``(asset_a, asset_b, pvalue)`` for pairs
            that pass the cointegration test and half-life filter.
        """
        if data.empty or len(data.columns) < 2:
            return []

        pairs: list[tuple] = []
        columns = data.columns.tolist()

        for a, b in combinations(columns, 2):
            series_a = data[a].dropna()
            series_b = data[b].dropna()
            common_idx = series_a.index.intersection(series_b.index)
            if len(common_idx) < 30:
                continue
            sa = series_a.loc[common_idx]
            sb = series_b.loc[common_idx]

            _, pvalue, _ = coint(sa, sb)
            if pvalue >= 0.05:
                continue

            spread = self.compute_spread((a, b), data)
            hl = self._half_life(spread)
            if hl is None or hl > self.half_life_threshold:
                continue

            pairs.append((a, b, pvalue))

        return sorted(pairs, key=lambda x: x[2])

    def compute_spread(self, pair: tuple, data: pd.DataFrame) -> pd.Series:
        """Compute spread (regression residual) for a pair.

        Parameters
        ----------
        pair : tuple
            ``(asset_a, asset_b)`` column names.
        data : pd.DataFrame
            Price matrix.

        Returns
        -------
        pd.Series
            Residual series (spread).
        """
        a, b = pair
        sa = data[a].dropna()
        sb = data[b].dropna()
        common_idx = sa.index.intersection(sb.index)
        sa = sa.loc[common_idx]
        sb = sb.loc[common_idx]

        X = add_constant(sb.values)
        model = OLS(sa.values, X).fit()
        residuals = sa.values - model.predict(X)
        return pd.Series(residuals, index=common_idx, name=f"{a}_{b}_spread")

    def generate_signals(self, spread: pd.Series) -> pd.Series:
        """Generate trading signals from a spread series.

        Parameters
        ----------
        spread : pd.Series
            The spread (residual) between a cointegrated pair.

        Returns
        -------
        pd.Series
            Signal series: +1 (long spread), -1 (short spread), or 0.
        """
        if spread.empty:
            return pd.Series(dtype=float)

        mean = spread.mean()
        std = spread.std()

        if std == 0 or np.isnan(std):
            return pd.Series(0.0, index=spread.index)

        z = (spread - mean) / std

        signals = pd.Series(0.0, index=spread.index)
        signals[z > self.z_threshold] = -1.0   # spread is high  → short
        signals[z < -self.z_threshold] = 1.0    # spread is low   → long
        return signals

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _half_life(spread: pd.Series) -> float | None:
        """Estimate Ornstein-Uhlenbeck half-life of a spread series."""
        spread = spread.dropna()
        if len(spread) < 10:
            return None
        lag = spread.shift(1).dropna()
        delta = spread.diff().dropna()
        common = lag.index.intersection(delta.index)
        if len(common) < 10:
            return None
        lag = lag.loc[common]
        delta = delta.loc[common]

        X = add_constant(lag.values)
        model = OLS(delta.values, X).fit()
        lam = model.params[1]
        if lam >= 0:
            return None  # no mean reversion
        return -np.log(2) / lam
