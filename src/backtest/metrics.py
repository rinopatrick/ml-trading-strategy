from __future__ import annotations

import numpy as np
import pandas as pd


def compute_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Compute annualized Sharpe ratio.

    Args:
        returns: Series of periodic (daily) returns.
        risk_free_rate: Annual risk-free rate.

    Returns:
        Annualized Sharpe ratio, or 0.0 if insufficient data.
    """
    if returns.empty or len(returns) < 2:
        return 0.0

    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf

    if excess.std() == 0:
        return 0.0

    return float(excess.mean() / excess.std() * np.sqrt(252))


def compute_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Compute Sortino ratio (downside risk only).

    Args:
        returns: Series of periodic (daily) returns.
        risk_free_rate: Annual risk-free rate.

    Returns:
        Annualized Sortino ratio, or 0.0 if insufficient data.
    """
    if returns.empty or len(returns) < 2:
        return 0.0

    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf
    downside = excess[excess < 0]

    if len(downside) == 0 or downside.std() == 0:
        return 0.0

    downside_std = np.sqrt((downside**2).mean())
    return float(excess.mean() / downside_std * np.sqrt(252))


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """Compute maximum drawdown.

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Maximum drawdown as a negative fraction (e.g. -0.20 for 20%),
        or 0.0 if the curve is empty.
    """
    if equity_curve.empty:
        return 0.0

    cummax = equity_curve.cummax()
    drawdown = (equity_curve - cummax) / cummax
    return float(drawdown.min())


def compute_calmar_ratio(returns: pd.Series, max_dd: float) -> float:
    """Compute Calmar ratio (return / max drawdown).

    Args:
        returns: Series of periodic (daily) returns.
        max_dd: Maximum drawdown (negative value).

    Returns:
        Calmar ratio, or 0.0 if max_dd is zero.
    """
    if max_dd == 0:
        return 0.0

    annualized_return = float(returns.mean() * 252)
    return annualized_return / abs(max_dd)


def compute_win_rate(trades: list) -> float:
    """Compute win rate from trade list.

    Args:
        trades: List of trade dicts or objects with a 'pnl' attribute/key.

    Returns:
        Fraction of profitable trades (0.0 to 1.0), or 0.0 if no trades.
    """
    if not trades:
        return 0.0

    wins = 0
    for trade in trades:
        pnl = trade["pnl"] if isinstance(trade, dict) else trade.pnl
        if pnl > 0:
            wins += 1

    return wins / len(trades)


def compute_profit_factor(trades: list) -> float:
    """Compute profit factor (gross profit / gross loss).

    Args:
        trades: List of trade dicts or objects with a 'pnl' attribute/key.

    Returns:
        Profit factor, or 0.0 if no trades or no losses.
    """
    if not trades:
        return 0.0

    gross_profit = 0.0
    gross_loss = 0.0

    for trade in trades:
        pnl = trade["pnl"] if isinstance(trade, dict) else trade.pnl
        if pnl > 0:
            gross_profit += pnl
        elif pnl < 0:
            gross_loss += abs(pnl)

    if gross_loss == 0:
        return 0.0

    return gross_profit / gross_loss


def compute_all_metrics(equity_curve: pd.Series, trades: list) -> dict:
    """Compute all performance metrics.

    Args:
        equity_curve: Series of portfolio values over time.
        trades: List of trade dicts or objects with a 'pnl' attribute/key.

    Returns:
        Dict with all metric values.
    """
    if equity_curve.empty:
        return {
            "total_return": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "calmar_ratio": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
        }

    returns = equity_curve.pct_change().dropna()
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)
    sharpe = compute_sharpe_ratio(returns)
    sortino = compute_sortino_ratio(returns)
    max_dd = compute_max_drawdown(equity_curve)
    calmar = compute_calmar_ratio(returns, max_dd)
    win_rate = compute_win_rate(trades)
    profit_factor = compute_profit_factor(trades)

    return {
        "total_return": total_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
    }
