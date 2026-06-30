"""Tests for static visualization charts."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pytest

from src.visualization.charts import (
    plot_equity_curve,
    plot_drawdown,
    plot_monthly_returns,
    plot_feature_importance,
    plot_regime_timeline,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def equity_curve():
    dates = pd.date_range("2023-01-01", periods=252, freq="B")
    values = 100_000 * (1 + np.random.normal(0.0004, 0.01, len(dates))).cumprod()
    return pd.Series(values, index=dates, name="portfolio")


@pytest.fixture
def daily_returns(equity_curve):
    return equity_curve.pct_change().dropna()


@pytest.fixture
def feature_importance():
    features = [f"feature_{i}" for i in range(10)]
    return pd.Series(np.random.dirichlet(np.ones(10)), index=features, name="importance")


@pytest.fixture
def regimes(equity_curve):
    r = pd.Series(
        np.random.choice([0, 1, 2], size=len(equity_curve)),
        index=equity_curve.index,
    )
    return r


class TestPlotEquityCurve:
    def test_basic(self, equity_curve):
        plot_equity_curve(equity_curve)
        assert plt.get_fignums()

    def test_with_benchmark(self, equity_curve):
        benchmark = equity_curve * 0.9 + np.random.normal(0, 100, len(equity_curve))
        plot_equity_curve(equity_curve, benchmark=benchmark)
        assert plt.get_fignums()


class TestPlotDrawdown:
    def test_basic(self, equity_curve):
        plot_drawdown(equity_curve)
        assert plt.get_fignums()


class TestPlotMonthlyReturns:
    def test_with_series(self, daily_returns):
        plot_monthly_returns(daily_returns)
        assert plt.get_fignums()

    def test_with_dataframe(self, daily_returns):
        df = daily_returns.to_frame("returns")
        plot_monthly_returns(df)
        assert plt.get_fignums()


class TestPlotFeatureImportance:
    def test_basic(self, feature_importance):
        plot_feature_importance(feature_importance)
        assert plt.get_fignums()


class TestPlotRegimeTimeline:
    def test_basic(self, regimes, equity_curve):
        plot_regime_timeline(regimes, equity_curve)
        assert plt.get_fignums()


# ==========================================================================
# Dashboard tests
# ==========================================================================

from unittest.mock import patch, MagicMock
from src.visualization.dashboard import (
    create_dashboard,
    _extract_equity_series,
    _compute_drawdown,
    _render_overview,
    _render_strategy_comparison,
    _render_feature_analysis,
    _render_trade_analysis,
    _render_regime_analysis,
)


@pytest.fixture
def backtest_results(equity_curve):
    """Minimal backtest_results dict matching BacktestEngine._compute_metrics output."""
    dates = equity_curve.index
    states = []
    for dt, val in zip(dates, equity_curve.values):
        state = MagicMock()
        state.total_value = val
        state.timestamp = str(dt)
        states.append(state)

    return {
        "total_return": 0.15,
        "sharpe_ratio": 1.2,
        "max_drawdown": -0.08,
        "num_trades": 42,
        "equity_curve": states,
    }


@pytest.fixture
def full_results(backtest_results, feature_importance, regimes):
    """Full results dict with all optional data."""
    backtest_results["feature_importance"] = feature_importance
    backtest_results["regimes"] = regimes
    backtest_results["trades"] = [
        {"pnl": 500, "asset": "AAPL", "side": "buy"},
        {"pnl": -200, "asset": "MSFT", "side": "sell"},
        {"pnl": 800, "asset": "AAPL", "side": "buy"},
        {"pnl": -100, "asset": "TSLA", "side": "buy"},
        {"pnl": 300, "asset": "NVDA", "side": "sell"},
    ]
    backtest_results["strategies"] = {
        "momentum": {"total_return": 0.12, "sharpe_ratio": 1.1, "max_drawdown": -0.06},
        "mean_reversion": {"total_return": 0.18, "sharpe_ratio": 1.4, "max_drawdown": -0.10},
    }
    return backtest_results


class TestExtractEquitySeries:
    def test_from_series(self, equity_curve):
        result = _extract_equity_series(equity_curve)
        assert isinstance(result, pd.Series)
        assert len(result) == len(equity_curve)

    def test_from_portfolio_states(self, backtest_results):
        result = _extract_equity_series(backtest_results["equity_curve"])
        assert isinstance(result, pd.Series)
        assert len(result) == 252

    def test_from_empty(self):
        result = _extract_equity_series([])
        assert result.empty

    def test_from_dicts(self):
        dicts = [
            {"total_value": 100, "timestamp": "2023-01-01"},
            {"total_value": 110, "timestamp": "2023-01-02"},
        ]
        result = _extract_equity_series(dicts)
        assert len(result) == 2
        assert result.iloc[0] == 100


class TestComputeDrawdown:
    def test_basic(self, equity_curve):
        dd = _compute_drawdown(equity_curve)
        assert isinstance(dd, pd.Series)
        assert (dd <= 0).all()
        assert len(dd) == len(equity_curve)

    def test_monotonic_rising(self):
        s = pd.Series([100, 110, 120, 130], index=pd.date_range("2023-01-01", periods=4))
        dd = _compute_drawdown(s)
        assert (dd == 0).all()


class TestCreateDashboard:
    def test_raises_without_streamlit(self):
        with patch("src.visualization.dashboard._STREAMLIT_AVAILABLE", False):
            with pytest.raises(ImportError, match="streamlit and plotly"):
                create_dashboard({})

    @patch("src.visualization.dashboard.st")
    def test_overview_page(self, mock_st, backtest_results):
        mock_st.sidebar.radio.return_value = "Overview"
        mock_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        create_dashboard(backtest_results)
        mock_st.header.assert_called_with("Overview")

    @patch("src.visualization.dashboard.st")
    def test_strategy_comparison_no_data(self, mock_st, backtest_results):
        mock_st.sidebar.radio.return_value = "Strategy Comparison"
        create_dashboard(backtest_results)
        mock_st.info.assert_called()

    @patch("src.visualization.dashboard.st")
    def test_strategy_comparison_with_data(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Strategy Comparison"
        mock_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Strategy Comparison")

    @patch("src.visualization.dashboard.st")
    def test_feature_analysis_no_data(self, mock_st, backtest_results):
        mock_st.sidebar.radio.return_value = "Feature Analysis"
        create_dashboard(backtest_results)
        mock_st.info.assert_called()

    @patch("src.visualization.dashboard.st")
    def test_feature_analysis_with_data(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Feature Analysis"
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Feature Analysis")

    @patch("src.visualization.dashboard.st")
    def test_trade_analysis_no_data(self, mock_st, backtest_results):
        mock_st.sidebar.radio.return_value = "Trade Analysis"
        create_dashboard(backtest_results)
        mock_st.info.assert_called()

    @patch("src.visualization.dashboard.st")
    def test_trade_analysis_with_data(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Trade Analysis"
        mock_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Trade Analysis")

    @patch("src.visualization.dashboard.st")
    def test_regime_analysis_no_data(self, mock_st, backtest_results):
        mock_st.sidebar.radio.return_value = "Regime Analysis"
        create_dashboard(backtest_results)
        mock_st.info.assert_called()

    @patch("src.visualization.dashboard.st")
    def test_regime_analysis_with_data(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Regime Analysis"
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Regime Analysis")

    @patch("src.visualization.dashboard.st")
    def test_feature_importance_as_dict(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Feature Analysis"
        full_results["feature_importance"] = full_results["feature_importance"].to_dict()
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Feature Analysis")

    @patch("src.visualization.dashboard.st")
    def test_regimes_as_dict(self, mock_st, full_results):
        mock_st.sidebar.radio.return_value = "Regime Analysis"
        full_results["regimes"] = full_results["regimes"].to_dict()
        create_dashboard(full_results)
        mock_st.header.assert_called_with("Regime Analysis")
