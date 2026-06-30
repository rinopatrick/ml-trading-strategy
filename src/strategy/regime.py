import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


class RegimeDetector:
    """Detect market regimes using a Hidden Markov Model.

    Extracts three features from price data — aggregate returns,
    realised volatility, and average pairwise correlation — then fits a
    Gaussian HMM to identify latent regimes (bull / bear / sideways).

    Parameters
    ----------
    n_regimes : int
        Number of hidden states in the HMM (default 3).
    """

    _REGIME_LABELS = {0: "bear", 1: "sideways", 2: "bull"}

    def __init__(self, n_regimes: int = 3):
        if n_regimes < 2:
            raise ValueError("n_regimes must be >= 2")
        self.n_regimes = n_regimes
        self._model: GaussianHMM | None = None
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> None:
        """Fit HMM on market data.

        Parameters
        ----------
        data : pd.DataFrame
            Price matrix with assets as columns and dates as rows.
        """
        if data.empty:
            raise ValueError("data must not be empty")

        features = self._extract_features(data)
        model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=200,
            random_state=42,
        )
        model.fit(features)
        self._model = model
        self._fitted = True

        # Re-label states so that state 0 = lowest mean return (bear)
        # and state 2 = highest mean return (bull).
        self._relabel_states()

    def detect_regime(self, data: pd.DataFrame) -> str:
        """Detect current market regime.

        Parameters
        ----------
        data : pd.DataFrame
            Price matrix (same schema as ``fit``).

        Returns
        -------
        str
            One of "bull", "bear", "sideways".
        """
        self._check_fitted()
        features = self._extract_features(data)
        states = self._model.predict(features)
        current_state = states[-1]
        return self._REGIME_LABELS[current_state]

    def get_regime_probabilities(self, data: pd.DataFrame) -> dict:
        """Get probability of each regime.

        Parameters
        ----------
        data : pd.DataFrame
            Price matrix (same schema as ``fit``).

        Returns
        -------
        dict
            Mapping of regime label to probability, e.g.
            ``{"bear": 0.1, "sideways": 0.3, "bull": 0.6}``.
        """
        self._check_fitted()
        features = self._extract_features(data)
        log_prob = self._model.score_samples(features)
        # Use the last observation's posterior via predict_proba
        posteriors = self._model.predict_proba(features)
        last_probs = posteriors[-1]
        return {
            self._REGIME_LABELS[i]: float(last_probs[i])
            for i in range(self.n_regimes)
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_features(data: pd.DataFrame) -> np.ndarray:
        """Build feature matrix: returns, volatility, correlation.

        Returns an (n_windows, 3) array where each row is
        [mean_return, realised_vol, avg_pairwise_corr].
        """
        returns = data.pct_change().dropna()

        window = 21  # ~1 month of trading days
        features_list: list[list[float]] = []

        for end in range(window, len(returns) + 1):
            chunk = returns.iloc[end - window : end]
            mean_ret = chunk.mean().mean()
            vol = chunk.std().mean()

            # Average pairwise correlation (upper triangle)
            corr_matrix = chunk.corr()
            n = len(corr_matrix)
            if n < 2:
                avg_corr = 0.0
            else:
                mask = np.triu(np.ones((n, n), dtype=bool), k=1)
                upper = corr_matrix.values[mask]
                avg_corr = float(np.nanmean(upper)) if len(upper) > 0 else 0.0

            features_list.append([mean_ret, vol, avg_corr])

        return np.array(features_list)

    def _relabel_states(self) -> None:
        """Permute state labels so higher indices mean higher returns."""
        means = self._model.means_[:, 0]  # column 0 is mean return
        order = np.argsort(means)
        # Build permutation: order[i] is the original state that should
        # become the new state i.
        perm = np.empty_like(order)
        perm[order] = np.arange(self.n_regimes)
        self._model.transmat_ = self._model.transmat_[order][:, order]
        self._model.startprob_ = self._model.startprob_[order]
        self._model.means_ = self._model.means_[order]
        self._model.covars_ = self._model.covars_[order]

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
