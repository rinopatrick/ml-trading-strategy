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
