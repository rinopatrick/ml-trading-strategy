"""Static visualization charts for trading strategy analysis."""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np


def plot_equity_curve(equity_curve: pd.Series, benchmark: pd.Series = None) -> None:
    """Plot equity curve with optional benchmark."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(equity_curve.index, equity_curve.values, label="Strategy", linewidth=1.5)
    if benchmark is not None:
        aligned = benchmark.reindex(equity_curve.index)
        ax.plot(aligned.index, aligned.values, label="Benchmark", linewidth=1.0, alpha=0.7)
    ax.set_title("Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()


def plot_drawdown(equity_curve: pd.Series) -> None:
    """Plot drawdown chart."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    ax.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax.set_title("Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()


def plot_monthly_returns(returns: pd.DataFrame) -> None:
    """Plot monthly returns heatmap."""
    if isinstance(returns, pd.Series):
        returns = returns.to_frame("returns")

    col = returns.columns[0]
    monthly = returns[col].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    pivot = monthly_df.pivot_table(index="year", columns="month", values="return")
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: len(pivot.columns)]

    fig, ax = plt.subplots(figsize=(12, max(4, len(pivot) * 0.5)))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1%}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, shrink=0.8, label="Return")
    ax.set_title("Monthly Returns")
    plt.tight_layout()
    plt.show()


def plot_feature_importance(importance: pd.Series) -> None:
    """Plot feature importance bar chart."""
    sorted_imp = importance.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(4, len(sorted_imp) * 0.35)))
    ax.barh(sorted_imp.index, sorted_imp.values, color="steelblue")
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def plot_regime_timeline(regimes: pd.Series, prices: pd.Series) -> None:
    """Plot regime detection timeline overlaid on price."""
    aligned_prices = prices.reindex(regimes.index)
    aligned_regimes = regimes.reindex(aligned_prices.index)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(aligned_prices.index, aligned_prices.values, color="black", linewidth=1.0, label="Price")

    unique_regimes = aligned_regimes.dropna().unique()
    cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(unique_regimes))
    regime_colors = {r: cmap(i) for i, r in enumerate(sorted(unique_regimes))}

    for regime, color in regime_colors.items():
        mask = aligned_regimes == regime
        ax.fill_between(
            aligned_prices.index,
            aligned_prices.min(),
            aligned_prices.max(),
            where=mask,
            alpha=0.15,
            color=color,
            label=f"Regime {int(regime)}",
        )

    ax.set_title("Regime Timeline")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()
