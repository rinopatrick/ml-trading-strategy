"""Interactive Streamlit dashboard for trading strategy analysis."""

from __future__ import annotations

import pandas as pd
import numpy as np

try:
    import streamlit as st
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots

    _STREAMLIT_AVAILABLE = True
except ImportError:
    _STREAMLIT_AVAILABLE = False


def create_dashboard(backtest_results: dict) -> None:
    """Create interactive Streamlit dashboard.

    Pages:
    1. Overview: KPIs, equity curve, drawdown
    2. Strategy Comparison: side-by-side metrics
    3. Feature Analysis: importance, correlations
    4. Trade Analysis: individual trades, win/loss
    5. Regime Analysis: regime timeline, performance by regime
    """
    if not _STREAMLIT_AVAILABLE:
        raise ImportError(
            "streamlit and plotly are required. "
            "Install with: pip install streamlit plotly"
        )

    st.set_page_config(page_title="ML Trading Dashboard", layout="wide")
    st.title("ML Trading Strategy Dashboard")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Strategy Comparison",
            "Feature Analysis",
            "Trade Analysis",
            "Regime Analysis",
        ],
    )

    if page == "Overview":
        _render_overview(backtest_results)
    elif page == "Strategy Comparison":
        _render_strategy_comparison(backtest_results)
    elif page == "Feature Analysis":
        _render_feature_analysis(backtest_results)
    elif page == "Trade Analysis":
        _render_trade_analysis(backtest_results)
    elif page == "Regime Analysis":
        _render_regime_analysis(backtest_results)


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------


def _render_overview(results: dict) -> None:
    """Render overview page with KPIs, equity curve, and drawdown."""
    st.header("Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Return", f"{results.get('total_return', 0):.2%}")
    col2.metric("Sharpe Ratio", f"{results.get('sharpe_ratio', 0):.2f}")
    col3.metric("Max Drawdown", f"{results.get('max_drawdown', 0):.2%}")
    col4.metric("Trades", f"{results.get('num_trades', 0)}")

    equity_curve = _extract_equity_series(results.get("equity_curve", []))
    if equity_curve.empty:
        st.info("No equity curve data available.")
        return

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity Curve", "Drawdown"),
    )

    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=equity_curve.values,
            mode="lines",
            name="Portfolio",
            line=dict(width=1.5),
        ),
        row=1,
        col=1,
    )

    drawdown = _compute_drawdown(equity_curve)
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            fill="tozeroy",
            fillcolor="rgba(255,0,0,0.2)",
            line=dict(color="red", width=0.8),
            name="Drawdown",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(height=700, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)


def _render_strategy_comparison(results: dict) -> None:
    """Render side-by-side strategy metrics comparison."""
    st.header("Strategy Comparison")

    strategies = results.get("strategies", {})
    if not strategies:
        st.info(
            "No strategy comparison data. Pass a 'strategies' dict mapping "
            "strategy names to their metrics dicts."
        )
        return

    rows = []
    for name, metrics in strategies.items():
        rows.append(
            {
                "Strategy": name,
                "Total Return": metrics.get("total_return", 0),
                "Sharpe": metrics.get("sharpe_ratio", 0),
                "Sortino": metrics.get("sortino_ratio", 0),
                "Max Drawdown": metrics.get("max_drawdown", 0),
                "Win Rate": metrics.get("win_rate", 0),
                "Profit Factor": metrics.get("profit_factor", 0),
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.format(
            {
                "Total Return": "{:.2%}",
                "Sharpe": "{:.2f}",
                "Sortino": "{:.2f}",
                "Max Drawdown": "{:.2%}",
                "Win Rate": "{:.1%}",
                "Profit Factor": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    # Equity overlay
    equity_curves = results.get("strategy_equity_curves", {})
    if equity_curves:
        fig = go.Figure()
        for name, curve in equity_curves.items():
            series = _extract_equity_series(curve)
            if not series.empty:
                normalized = series / series.iloc[0]
                fig.add_trace(
                    go.Scatter(
                        x=series.index,
                        y=normalized.values,
                        mode="lines",
                        name=name,
                    )
                )
        fig.update_layout(
            title="Normalized Equity Curves",
            yaxis_title="Growth (1.0 = start)",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_feature_analysis(results: dict) -> None:
    """Render feature importance and correlation analysis."""
    st.header("Feature Analysis")

    importance = results.get("feature_importance")
    if importance is None:
        st.info("No feature importance data. Pass 'feature_importance' as a Series or dict.")
    else:
        if isinstance(importance, dict):
            importance = pd.Series(importance)
        sorted_imp = importance.sort_values(ascending=True).tail(20)

        fig = px.bar(
            x=sorted_imp.values,
            y=sorted_imp.index,
            orientation="h",
            labels={"x": "Importance", "y": "Feature"},
            title="Top Feature Importance",
        )
        fig.update_layout(height=max(400, len(sorted_imp) * 25))
        st.plotly_chart(fig, use_container_width=True)

    correlations = results.get("feature_correlations")
    if correlations is not None:
        if isinstance(correlations, pd.DataFrame):
            corr_df = correlations
        else:
            corr_df = pd.DataFrame(correlations)

        fig = px.imshow(
            corr_df,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlations",
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)


def _render_trade_analysis(results: dict) -> None:
    """Render individual trade analysis and win/loss breakdown."""
    st.header("Trade Analysis")

    trades = results.get("trades", [])
    if not trades:
        st.info("No trade data. Pass 'trades' as a list of dicts with 'pnl' and optional keys.")
        return

    df = pd.DataFrame(trades)
    if "pnl" not in df.columns:
        st.error("Trade dicts must contain a 'pnl' key.")
        return

    df["is_win"] = df["pnl"] > 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Win Rate", f"{df['is_win'].mean():.1%}")
    col2.metric("Avg Win", f"${df.loc[df['is_win'], 'pnl'].mean():,.2f}" if df["is_win"].any() else "N/A")
    col3.metric("Avg Loss", f"${df.loc[~df['is_win'], 'pnl'].mean():,.2f}" if (~df["is_win"]).any() else "N/A")

    # PnL distribution
    fig = px.histogram(
        df,
        x="pnl",
        color="is_win",
        color_discrete_map={True: "green", False: "red"},
        title="PnL Distribution",
        labels={"pnl": "Profit/Loss", "is_win": "Profitable"},
        nbins=50,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cumulative PnL
    cum_pnl = df["pnl"].cumsum()
    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            y=cum_pnl.values,
            mode="lines",
            name="Cumulative PnL",
            line=dict(width=1.5),
        )
    )
    fig2.update_layout(title="Cumulative PnL", yaxis_title="PnL ($)", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    # Trade table
    with st.expander("Individual Trades"):
        st.dataframe(df, use_container_width=True)


def _render_regime_analysis(results: dict) -> None:
    """Render regime timeline and performance by regime."""
    st.header("Regime Analysis")

    regimes = results.get("regimes")
    equity_curve = _extract_equity_series(results.get("equity_curve", []))

    if regimes is None:
        st.info(
            "No regime data. Pass 'regimes' as a Series mapping dates to regime labels."
        )
        return

    if isinstance(regimes, dict):
        regimes = pd.Series(regimes)

    if equity_curve.empty:
        st.warning("Equity curve needed for regime overlay.")
        return

    # Regime timeline on price
    regime_labels = {0: "Bear", 1: "Sideways", 2: "Bull"}
    color_map = {0: "red", 1: "gray", 2: "green"}

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=equity_curve.values,
            mode="lines",
            name="Portfolio",
            line=dict(color="black", width=1),
        )
    )

    for regime_val in sorted(regimes.dropna().unique()):
        mask = regimes == regime_val
        regime_dates = regimes.index[mask]
        label = regime_labels.get(int(regime_val), f"Regime {int(regime_val)}")
        color = color_map.get(int(regime_val), "blue")

        fig.add_trace(
            go.Scatter(
                x=regime_dates,
                y=[equity_curve.min()] * len(regime_dates),
                mode="markers",
                marker=dict(color=color, size=3, opacity=0.3),
                name=label,
            )
        )

    fig.update_layout(title="Regime Timeline", height=500)
    st.plotly_chart(fig, use_container_width=True)

    # Performance by regime
    returns = equity_curve.pct_change().dropna()
    regime_returns = regimes.reindex(returns.index)
    perf_rows = []
    for regime_val in sorted(regime_returns.dropna().unique()):
        mask = regime_returns == regime_val
        regime_rets = returns[mask]
        label = regime_labels.get(int(regime_val), f"Regime {int(regime_val)}")
        perf_rows.append(
            {
                "Regime": label,
                "Mean Return": regime_rets.mean(),
                "Volatility": regime_rets.std(),
                "Sharpe": (
                    regime_rets.mean() / regime_rets.std() * np.sqrt(252)
                    if regime_rets.std() > 0
                    else 0.0
                ),
                "Days": len(regime_rets),
            }
        )

    if perf_rows:
        perf_df = pd.DataFrame(perf_rows)
        st.subheader("Performance by Regime")
        st.dataframe(
            perf_df.style.format(
                {
                    "Mean Return": "{:.4%}",
                    "Volatility": "{:.4%}",
                    "Sharpe": "{:.2f}",
                }
            ),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_equity_series(equity_curve) -> pd.Series:
    """Convert equity_curve (list of PortfolioState or Series) to a pd.Series."""
    if isinstance(equity_curve, pd.Series):
        return equity_curve
    if not equity_curve:
        return pd.Series(dtype=float)
    # List of PortfolioState objects
    if hasattr(equity_curve[0], "total_value"):
        values = [s.total_value for s in equity_curve]
        dates = [s.timestamp for s in equity_curve]
        return pd.Series(values, index=dates, name="equity")
    # List of dicts
    if isinstance(equity_curve[0], dict):
        values = [s.get("total_value", 0) for s in equity_curve]
        dates = [s.get("timestamp", "") for s in equity_curve]
        return pd.Series(values, index=dates, name="equity")
    return pd.Series(dtype=float)


def _compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Compute drawdown series from equity curve."""
    running_max = equity_curve.cummax()
    return (equity_curve - running_max) / running_max
