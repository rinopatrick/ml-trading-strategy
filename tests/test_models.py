import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.models.walk_forward import create_walk_forward_splits, walk_forward_validate
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.neural_net import NeuralNetModel


# ── Helpers ────────────────────────────────────────────────────────


def _make_regression_data(
    n: int = 750, start: str = "2020-01-02"
) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic daily data (~3 years) for regression testing."""
    np.random.seed(42)
    dates = pd.bdate_range(start, periods=n)
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randn(n),
        },
        index=dates,
    )
    y = pd.Series(2.0 * X["f1"] - 1.0 * X["f2"] + np.random.randn(n) * 0.5, index=dates)
    return X, y


def _make_classification_data(
    n: int = 750, start: str = "2020-01-02"
) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic binary classification data."""
    np.random.seed(42)
    dates = pd.bdate_range(start, periods=n)
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
        },
        index=dates,
    )
    z = 0.5 * X["f1"] + 0.3 * X["f2"] + np.random.randn(n) * 0.5
    y = pd.Series((z > 0).astype(int), index=dates)
    return X, y


# ── create_walk_forward_splits ────────────────────────────────────


class TestCreateWalkForwardSplits:
    def test_returns_list_of_tuples(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)

        assert isinstance(splits, list)
        assert all(isinstance(s, tuple) and len(s) == 4 for s in splits)

    def test_default_train_2_years_test_6_months(self):
        X, y = _make_regression_data(750, start="2020-01-02")
        splits = create_walk_forward_splits(X, train_years=2, test_months=6)

        train_start, train_end, test_start, test_end = splits[0]
        assert train_start == pd.Timestamp("2020-01-02")
        # train_end = train_start + 2 years - 1 day
        assert train_end == pd.Timestamp("2022-01-01")
        assert test_start == pd.Timestamp("2022-01-02")
        # test_end = test_start + 6 months - 1 day
        assert test_end == pd.Timestamp("2022-07-01")

    def test_rolls_forward_by_test_months(self):
        X, y = _make_regression_data(750, start="2020-01-02")
        splits = create_walk_forward_splits(X, train_years=2, test_months=6)

        for i in range(1, len(splits)):
            prev_start = splits[i - 1][0]
            curr_start = splits[i][0]
            assert curr_start == prev_start + pd.DateOffset(months=6)

    def test_no_overlap_between_train_and_test(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)

        for train_start, train_end, test_start, test_end in splits:
            assert test_start > train_end

    def test_test_windows_are_contiguous(self):
        X, y = _make_regression_data(750, start="2020-01-02")
        splits = create_walk_forward_splits(X, train_years=2, test_months=6)

        for i in range(1, len(splits)):
            prev_test_end = splits[i - 1][3]
            curr_test_start = splits[i][2]
            # test_start[i] = previous test_end + 1 day
            assert curr_test_start == prev_test_end + pd.Timedelta(days=1)

    def test_custom_parameters(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X, train_years=1, test_months=3)

        assert len(splits) > 0
        train_start, train_end, test_start, test_end = splits[0]
        expected_train_end = train_start + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        assert train_end == expected_train_end

    def test_small_dataset_returns_empty(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        X = pd.DataFrame({"f1": range(10)}, index=dates)
        splits = create_walk_forward_splits(X, train_years=2, test_months=6)

        assert splits == []

    def test_no_datetimeindex_raises(self):
        X = pd.DataFrame({"f1": range(10)})
        with pytest.raises(ValueError, match="DatetimeIndex"):
            create_walk_forward_splits(X)

    def test_splits_cover_data_range(self):
        X, y = _make_regression_data(750, start="2020-01-02")
        splits = create_walk_forward_splits(X)

        last_test_end = splits[-1][3]
        data_max = X.index.max()
        # Last test_end should be close to or past data end
        assert last_test_end >= data_max - pd.DateOffset(months=6)

    def test_monotonically_increasing_windows(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)

        for i in range(len(splits)):
            s = splits[i]
            assert s[0] < s[1] < s[2] < s[3]
            if i > 0:
                assert s[0] > splits[i - 1][0]


# ── walk_forward_validate ─────────────────────────────────────────


class TestWalkForwardValidate:
    def test_returns_dict_with_expected_keys(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        assert "folds" in result
        assert "predictions" in result
        assert "metrics" in result

    def test_folds_match_splits(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        assert len(result["folds"]) == len(splits)

    def test_predictions_index_is_sorted(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        assert result["predictions"].index.is_monotonic_increasing

    def test_predictions_cover_all_test_periods(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        total_test_size = sum(f["test_size"] for f in result["folds"])
        assert len(result["predictions"]) == total_test_size

    def test_regression_metrics_present(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        for metric in ["mse", "rmse", "mae", "r2"]:
            assert metric in result["metrics"]

    def test_each_fold_has_metrics(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        for fold in result["folds"]:
            assert "metrics" in fold
            assert "mse" in fold["metrics"]
            assert "r2" in fold["metrics"]

    def test_each_fold_has_metadata(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        fold = result["folds"][0]
        assert "fold" in fold
        assert "train_start" in fold
        assert "train_end" in fold
        assert "test_start" in fold
        assert "test_end" in fold
        assert "train_size" in fold
        assert "test_size" in fold
        assert "predictions" in fold
        assert "actuals" in fold

    def test_rmse_is_sqrt_of_mse(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        for fold in result["folds"]:
            mse = fold["metrics"]["mse"]
            rmse = fold["metrics"]["rmse"]
            assert rmse == pytest.approx(np.sqrt(mse))

    def test_classification_metrics(self):
        X, y = _make_classification_data(750)
        splits = create_walk_forward_splits(X)
        model = LogisticRegression(max_iter=1000)

        result = walk_forward_validate(model, X, y, splits)

        for metric in ["accuracy", "precision", "recall", "f1"]:
            assert metric in result["metrics"]

    def test_linear_regression_positive_r2(self):
        """With a linear signal, R² should be meaningfully positive."""
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        assert result["metrics"]["r2"] > 0.3

    def test_no_datetimeindex_x_raises(self):
        X = pd.DataFrame({"f1": range(10)})
        y = pd.Series(range(10))
        with pytest.raises(ValueError, match="DatetimeIndex"):
            walk_forward_validate(LinearRegression(), X, y, [])

    def test_no_datetimeindex_y_raises(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        X = pd.DataFrame({"f1": range(10)}, index=dates)
        y = pd.Series(range(10))
        with pytest.raises(ValueError, match="DatetimeIndex"):
            walk_forward_validate(LinearRegression(), X, y, [])

    def test_empty_splits_returns_empty_predictions(self):
        X, y = _make_regression_data(750)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, [])

        assert len(result["predictions"]) == 0
        assert result["folds"] == []
        assert result["metrics"] == {}

    def test_predictions_are_numeric(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        assert pd.api.types.is_numeric_dtype(result["predictions"])

    def test_fold_predictions_match_fold_actuals_length(self):
        X, y = _make_regression_data(750)
        splits = create_walk_forward_splits(X)
        model = LinearRegression()

        result = walk_forward_validate(model, X, y, splits)

        for fold in result["folds"]:
            assert len(fold["predictions"]) == len(fold["actuals"])


# ── XGBoostModel ──────────────────────────────────────────────────


class TestXGBoostModel:
    def test_init_default_params(self):
        model = XGBoostModel()
        assert model.model.n_estimators == 100
        assert model.model.max_depth == 6
        assert model.model.learning_rate == 0.1

    def test_init_custom_params(self):
        model = XGBoostModel(params={"n_estimators": 50, "max_depth": 3})
        assert model.model.n_estimators == 50
        assert model.model.max_depth == 3

    def test_train_predict(self):
        X, y = _make_regression_data(200)
        model = XGBoostModel()
        model.train(X, y)
        preds = model.predict(X)

        assert isinstance(preds, pd.Series)
        assert len(preds) == len(y)
        assert preds.index.equals(y.index)

    def test_predict_returns_series_with_correct_index(self):
        X, y = _make_regression_data(200)
        model = XGBoostModel()
        model.train(X, y)

        X_test = X.iloc[:50]
        preds = model.predict(X_test)

        assert isinstance(preds, pd.Series)
        assert len(preds) == 50
        assert preds.index.equals(X_test.index)

    def test_get_feature_importance(self):
        X, y = _make_regression_data(200)
        model = XGBoostModel()
        model.train(X, y)
        importance = model.get_feature_importance()

        assert isinstance(importance, pd.Series)
        assert len(importance) == X.shape[1]
        assert set(importance.index) == set(X.columns)
        assert (importance >= 0).all()
        assert importance.is_monotonic_decreasing

    def test_overrides_default_params(self):
        model = XGBoostModel(params={"subsample": 0.5})
        assert model.model.subsample == 0.5
        assert model.model.n_estimators == 100


# ── LightGBMModel ─────────────────────────────────────────────────


class TestLightGBMModel:
    def test_init_default_params(self):
        model = LightGBMModel()
        assert model.model.n_estimators == 100
        assert model.model.max_depth == 6
        assert model.model.learning_rate == 0.1

    def test_init_custom_params(self):
        model = LightGBMModel(params={"n_estimators": 50, "max_depth": 3})
        assert model.model.n_estimators == 50
        assert model.model.max_depth == 3

    def test_train_predict(self):
        X, y = _make_regression_data(200)
        model = LightGBMModel()
        model.train(X, y)
        preds = model.predict(X)

        assert isinstance(preds, pd.Series)
        assert len(preds) == len(y)
        assert preds.index.equals(y.index)

    def test_predict_returns_series_with_correct_index(self):
        X, y = _make_regression_data(200)
        model = LightGBMModel()
        model.train(X, y)

        X_test = X.iloc[:50]
        preds = model.predict(X_test)

        assert isinstance(preds, pd.Series)
        assert len(preds) == 50
        assert preds.index.equals(X_test.index)

    def test_get_feature_importance(self):
        X, y = _make_regression_data(200)
        model = LightGBMModel()
        model.train(X, y)
        importance = model.get_feature_importance()

        assert isinstance(importance, pd.Series)
        assert len(importance) == X.shape[1]
        assert set(importance.index) == set(X.columns)
        assert (importance >= 0).all()
        assert importance.is_monotonic_decreasing

    def test_overrides_default_params(self):
        model = LightGBMModel(params={"subsample": 0.5})
        assert model.model.subsample == 0.5
        assert model.model.n_estimators == 100


# ── NeuralNetModel ───────────────────────────────────────────────


class TestNeuralNetModel:
    def test_init_default_hidden_dims(self):
        model = NeuralNetModel(input_dim=3)
        layer_dims = [
            m.out_features for m in model.model.net if isinstance(m, torch.nn.Linear)
        ]
        assert layer_dims == [64, 32, 1]

    def test_init_custom_hidden_dims(self):
        model = NeuralNetModel(input_dim=3, hidden_dims=[16, 8])
        layer_dims = [
            m.out_features for m in model.model.net if isinstance(m, torch.nn.Linear)
        ]
        assert layer_dims == [16, 8, 1]

    def test_train_predict(self):
        X, y = _make_classification_data(200)
        model = NeuralNetModel(input_dim=X.shape[1])
        model.train(X, y, epochs=5)
        preds = model.predict(X)

        assert isinstance(preds, pd.Series)
        assert len(preds) == len(y)
        assert preds.index.equals(y.index)

    def test_predict_returns_series_with_correct_index(self):
        X, y = _make_classification_data(200)
        model = NeuralNetModel(input_dim=X.shape[1])
        model.train(X, y, epochs=5)

        X_test = X.iloc[:50]
        preds = model.predict(X_test)

        assert isinstance(preds, pd.Series)
        assert len(preds) == 50
        assert preds.index.equals(X_test.index)

    def test_predictions_in_0_1_range(self):
        X, y = _make_classification_data(200)
        model = NeuralNetModel(input_dim=X.shape[1])
        model.train(X, y, epochs=5)
        preds = model.predict(X)

        assert (preds >= 0).all() and (preds <= 1).all()

    def test_train_improves_loss(self):
        X, y = _make_classification_data(200)
        model = NeuralNetModel(input_dim=X.shape[1])

        model.train(X, y, epochs=1)
        preds_before = model.predict(X)
        loss_before = ((preds_before - y) ** 2).mean()

        model.train(X, y, epochs=50)
        preds_after = model.predict(X)
        loss_after = ((preds_after - y) ** 2).mean()

        assert loss_after < loss_before
