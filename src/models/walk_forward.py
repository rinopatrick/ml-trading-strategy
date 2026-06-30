"""Walk-forward validation framework for ML trading models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def create_walk_forward_splits(
    data: pd.DataFrame,
    train_years: int = 2,
    test_months: int = 6,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Create walk-forward validation splits.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with a DatetimeIndex.
    train_years : int
        Number of years for each training window.
    test_months : int
        Number of months for each test window (also the step size).

    Returns
    -------
    list of (train_start, train_end, test_start, test_end) tuples.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("data must have a DatetimeIndex")

    idx = data.index.sort_values()
    min_date = idx.min()
    max_date = idx.max()

    train_start = min_date
    splits: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []

    while True:
        train_end = train_start + pd.DateOffset(years=train_years) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1)

        # Need at least one observation in both train and test windows
        train_mask = (idx >= train_start) & (idx <= train_end)
        test_mask = (idx >= test_start) & (idx <= test_end)

        if not train_mask.any() or not test_mask.any():
            break

        splits.append((train_start, train_end, test_start, test_end))

        # Roll forward by test_months
        train_start = train_start + pd.DateOffset(months=test_months)

        # Stop if test window extends beyond data
        if test_end > max_date:
            # Remove the last split if its test window has no data
            if not test_mask.any():
                splits.pop()
            break

    return splits


def walk_forward_validate(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]],
) -> dict[str, Any]:
    """Run walk-forward validation.

    Parameters
    ----------
    model : Any
        A scikit-learn-compatible model with fit() and predict() methods.
    X : pd.DataFrame
        Feature matrix with a DatetimeIndex.
    y : pd.Series
        Target series with a DatetimeIndex.
    splits : list of (train_start, train_end, test_start, test_end) tuples
        As returned by :func:`create_walk_forward_splits`.

    Returns
    -------
    dict with keys:
        - "folds": list of per-fold dicts with predictions and metrics
        - "predictions": pd.Series of all out-of-sample predictions
        - "metrics": aggregated metrics across all folds
    """
    if not isinstance(X.index, pd.DatetimeIndex):
        raise ValueError("X must have a DatetimeIndex")
    if not isinstance(y.index, pd.DatetimeIndex):
        raise ValueError("y must have a DatetimeIndex")

    all_predictions = []
    all_actuals = []
    folds: list[dict[str, Any]] = []

    is_classifier = hasattr(model, "predict_proba") or _looks_like_classifier(model, y)

    for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(splits):
        train_mask = (X.index >= train_start) & (X.index <= train_end)
        test_mask = (X.index >= test_start) & (X.index <= test_end)

        X_train, y_train = X.loc[train_mask], y.loc[train_mask]
        X_test, y_test = X.loc[test_mask], y.loc[test_mask]

        if len(X_train) == 0 or len(X_test) == 0:
            continue

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        pred_series = pd.Series(y_pred, index=X_test.index)
        all_predictions.append(pred_series)
        all_actuals.append(y_test)

        fold_metrics = _compute_metrics(y_test, y_pred, is_classifier)

        folds.append(
            {
                "fold": fold_idx,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "predictions": pred_series,
                "actuals": y_test,
                "metrics": fold_metrics,
            }
        )

    predictions = pd.concat(all_predictions).sort_index() if all_predictions else pd.Series(dtype=float)
    actuals = pd.concat(all_actuals).sort_index() if all_actuals else pd.Series(dtype=float)

    agg_metrics = _compute_metrics(actuals, predictions.values, is_classifier) if len(actuals) > 0 else {}

    return {
        "folds": folds,
        "predictions": predictions,
        "metrics": agg_metrics,
    }


def _looks_like_classifier(model: Any, y: pd.Series) -> bool:
    """Heuristic: if target has few unique values, treat as classification."""
    return hasattr(model, "classes_") or y.nunique() <= 20


def _compute_metrics(
    y_true: pd.Series, y_pred: np.ndarray, is_classifier: bool
) -> dict[str, float]:
    """Compute regression or classification metrics."""
    mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true_clean = np.asarray(y_true)[mask]
    y_pred_clean = np.asarray(y_pred)[mask]

    if len(y_true_clean) == 0:
        return {}

    if is_classifier:
        return {
            "accuracy": float(accuracy_score(y_true_clean, y_pred_clean)),
            "precision": float(precision_score(y_true_clean, y_pred_clean, zero_division=0)),
            "recall": float(recall_score(y_true_clean, y_pred_clean, zero_division=0)),
            "f1": float(f1_score(y_true_clean, y_pred_clean, zero_division=0)),
        }

    return {
        "mse": float(mean_squared_error(y_true_clean, y_pred_clean)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))),
        "mae": float(mean_absolute_error(y_true_clean, y_pred_clean)),
        "r2": float(r2_score(y_true_clean, y_pred_clean)),
    }
