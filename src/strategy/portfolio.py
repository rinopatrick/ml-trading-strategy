import pandas as pd


class PortfolioManager:
    """Multi-strategy portfolio manager with Kelly criterion position sizing.

    Combines signals from multiple strategies, allocates capital based on
    the current market regime, and applies Kelly criterion for optimal
    position sizing.
    """

    # Default regime-based capital allocation weights
    _DEFAULT_ALLOCATION: dict[str, dict[str, float]] = {
        "bull": {"momentum": 0.5, "mean_reversion": 0.2, "stat_arb": 0.3},
        "bear": {"momentum": 0.2, "mean_reversion": 0.5, "stat_arb": 0.3},
        "sideways": {"momentum": 0.2, "mean_reversion": 0.3, "stat_arb": 0.5},
    }

    def __init__(self, strategies: list, allocation: dict | None = None):
        if not strategies:
            raise ValueError("strategies must not be empty")
        self.strategies = strategies
        self.allocation = allocation or self._DEFAULT_ALLOCATION

    def allocate_capital(self, regime: str) -> dict:
        """Allocate capital weights to strategies based on regime.

        Args:
            regime: Current market regime ("bull", "bear", or "sideways").

        Returns:
            Dict mapping strategy name to capital weight (sums to 1.0).
        """
        if regime not in self.allocation:
            raise ValueError(
                f"Unknown regime '{regime}'. "
                f"Valid regimes: {list(self.allocation.keys())}"
            )
        return dict(self.allocation[regime])

    def compute_positions(self, signals: dict, capital: float) -> dict:
        """Compute final positions by combining strategy signals with sizing.

        Args:
            signals: Dict mapping strategy name to a dict of
                {asset: weight} from that strategy.
            capital: Total capital to allocate.

        Returns:
            Dict mapping asset to final dollar position (positive = long,
            negative = short).  Positions are scaled by capital and
            strategy allocation weights.
        """
        if not signals:
            return {}

        combined: dict[str, float] = {}
        for strat_name, strat_signals in signals.items():
            weight = 0.0
            for regime_weights in self.allocation.values():
                if strat_name in regime_weights:
                    weight = regime_weights[strat_name]
                    break
            for asset, sig_weight in strat_signals.items():
                combined[asset] = combined.get(asset, 0.0) + sig_weight * weight

        return {asset: w * capital for asset, w in combined.items()}

    @staticmethod
    def apply_kelly_criterion(
        win_rate: float, avg_win: float, avg_loss: float
    ) -> float:
        """Compute optimal fraction of capital using Kelly criterion.

        Kelly formula: f* = (p * b - q) / b
        where p = win_rate, q = 1 - p, b = avg_win / avg_loss.

        The result is clamped to [0.0, 1.0] — no leverage, no negative
        bets.

        Args:
            win_rate: Probability of a winning trade (0 to 1).
            avg_win: Average profit on winning trades (positive).
            avg_loss: Average loss on losing trades (positive magnitude).

        Returns:
            Optimal fraction of capital to risk (0.0 to 1.0).
        """
        if avg_loss <= 0:
            raise ValueError("avg_loss must be > 0")
        if avg_win <= 0:
            raise ValueError("avg_win must be > 0")
        if not (0.0 <= win_rate <= 1.0):
            raise ValueError("win_rate must be between 0 and 1")

        b = avg_win / avg_loss
        q = 1.0 - win_rate
        kelly = (win_rate * b - q) / b

        return max(0.0, min(1.0, kelly))
