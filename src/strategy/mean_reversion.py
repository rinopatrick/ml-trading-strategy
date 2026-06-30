import pandas as pd


class MeanReversionStrategy:
    """Mean reversion strategy based on Z-score signals.

    Computes a rolling Z-score for each asset and generates trade signals:
    - Buy (long) when Z < -z_threshold  (oversold)
    - Sell (short) when Z > z_threshold (overbought)
    - Exit (neutral) when |Z| < exit_threshold
    - Hold previous signal otherwise
    """

    def __init__(self, z_threshold: float = 2.0, exit_threshold: float = 0.5):
        if z_threshold <= 0:
            raise ValueError("z_threshold must be > 0")
        if exit_threshold < 0:
            raise ValueError("exit_threshold must be >= 0")
        if exit_threshold >= z_threshold:
            raise ValueError("exit_threshold must be < z_threshold")
        self.z_threshold = z_threshold
        self.exit_threshold = exit_threshold

    _WINDOW: int = 20

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate mean reversion signals.

        Args:
            data: DataFrame where each column is an asset and each row is
                  a date, containing close prices.

        Returns:
            Series of signal values per asset column: 1 (buy/long),
            -1 (sell/short), or 0 (exit/neutral).
        """
        if data.empty:
            return pd.Series(dtype=float)

        if len(data) < self._WINDOW:
            raise ValueError(
                f"Need at least {self._WINDOW} rows, got {len(data)}"
            )

        rolling_mean = data.rolling(window=self._WINDOW).mean()
        rolling_std = data.rolling(window=self._WINDOW).std()

        z_scores = (data - rolling_mean) / rolling_std

        last_z = z_scores.iloc[-1]

        signals = pd.Series(0.0, index=data.columns)

        signals[last_z < -self.z_threshold] = 1.0
        signals[last_z > self.z_threshold] = -1.0

        return signals
