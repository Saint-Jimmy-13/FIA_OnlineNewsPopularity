"""Comprehensive unit tests for all from-scratch ML models and utilities."""

from __future__ import annotations

import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score as skl_r2_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier

from ml_from_scratch import (
    MyDecisionTreeClassifier,
    MyElasticNet,
    MyElasticNetClassifier,
    MyKNNClassifier,
    MyKNNRegressor,
    MyLasso,
    MyLassoClassifier,
    MyLinearClassifier,
    MyLinearRegression,
    MyLogisticRegression,
    MyNeuralNetworkClassifier,
    MyNeuralNetworkRegressor,
    MyRidge,
    MyRidgeClassifier,
    MyStandardScaler,
    accuracy,
    f1_score_binary,
    mae,
    prepare_dataset,
    r2_score,
    rmse,
    stable_sigmoid,
)
from ml_from_scratch.data import _safe_extract_zip, download_dataset


def _finite_diff_check(model, X: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    """Return max relative error between analytic backprop grads and central finite differences."""
    y_col = y.reshape(-1, model.output_size)
    activations, pre_activations = model._forward_pass(X)
    w_grads, b_grads = model._backward_pass(y_col, activations, pre_activations)

    max_rel_err = 0.0
    for layer_idx in range(len(model.weights_)):
        # Check every weight element
        W = model.weights_[layer_idx]
        dW = w_grads[layer_idx]
        for idx in np.ndindex(W.shape):
            orig = W[idx]
            W[idx] = orig + eps
            loss_plus = model._compute_loss(y_col, model._forward_pass(X)[0][-1])
            W[idx] = orig - eps
            loss_minus = model._compute_loss(y_col, model._forward_pass(X)[0][-1])
            W[idx] = orig
            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            ana_grad = dW[idx]
            denom = max(abs(num_grad), abs(ana_grad), 1e-8)
            max_rel_err = max(max_rel_err, abs(num_grad - ana_grad) / denom)

        # Check every bias element
        b = model.biases_[layer_idx]
        db = b_grads[layer_idx]
        for idx in np.ndindex(b.shape):
            orig = b[idx]
            b[idx] = orig + eps
            loss_plus = model._compute_loss(y_col, model._forward_pass(X)[0][-1])
            b[idx] = orig - eps
            loss_minus = model._compute_loss(y_col, model._forward_pass(X)[0][-1])
            b[idx] = orig
            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            ana_grad = db[idx]
            denom = max(abs(num_grad), abs(ana_grad), 1e-8)
            max_rel_err = max(max_rel_err, abs(num_grad - ana_grad) / denom)

    return max_rel_err


def test_metrics_match_sklearn() -> None:
    y_true_c = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    y_pred_c = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    assert accuracy(y_true_c, y_pred_c) == pytest.approx(accuracy_score(y_true_c, y_pred_c))
    assert f1_score_binary(y_true_c, y_pred_c) == pytest.approx(f1_score(y_true_c, y_pred_c))

    y_true_r = np.array([10.0, 20.5, 30.0, 40.2])
    y_pred_r = np.array([12.0, 19.0, 28.5, 43.0])
    assert rmse(y_true_r, y_pred_r) == pytest.approx(
        np.sqrt(mean_squared_error(y_true_r, y_pred_r))
    )
    assert mae(y_true_r, y_pred_r) == pytest.approx(mean_absolute_error(y_true_r, y_pred_r))
    assert r2_score(y_true_r, y_pred_r) == pytest.approx(skl_r2_score(y_true_r, y_pred_r))


def test_scaler_constant_column_and_no_leakage() -> None:
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    scaler = MyStandardScaler().fit(X)
    Xt = scaler.transform(X)
    assert np.all(np.isfinite(Xt))
    assert np.allclose(Xt[:, 1], 0.0)

    rng = np.random.default_rng(0)
    df1 = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, 200),
            "f2": rng.normal(10, 2, 200),
            "shares": rng.integers(500, 3000, 200),
        }
    )
    split1 = prepare_dataset(df1, task="classification", test_size=0.2, random_state=42)
    # Training set should have exact zero mean and unit std; test set should NOT be forced to 0
    assert np.allclose(split1.X_train.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(split1.X_train.std(axis=0), 1.0, atol=1e-12)
    assert not np.allclose(split1.X_test.mean(axis=0), 0.0, atol=1e-3)


def test_decision_tree_matches_sklearn_and_handles_constant_features() -> None:
    X, y = make_classification(
        n_samples=600, n_features=12, n_informative=6, random_state=42
    )
    X_tr, X_te, y_tr, y_te = X[:450], X[450:], y[:450], y[450:]

    my_dt = MyDecisionTreeClassifier(max_depth=5, min_samples_split=4, random_state=42)
    my_dt.fit(X_tr, y_tr)
    my_acc = accuracy(y_te, my_dt.predict(X_te))

    skl_dt = DecisionTreeClassifier(
        criterion="entropy", max_depth=5, min_samples_split=4, random_state=42
    )
    skl_dt.fit(X_tr, y_tr)
    skl_acc = accuracy_score(y_te, skl_dt.predict(X_te))

    assert abs(my_acc - skl_acc) < 0.03

    # Edge case: all constant features must not crash
    X_const = np.ones((20, 4))
    y_mixed = np.array([0, 1] * 10)
    dt_const = MyDecisionTreeClassifier(max_depth=5, random_state=0).fit(X_const, y_mixed)
    preds = dt_const.predict(X_const)
    assert preds.shape == (20,)
    assert np.all(np.isin(preds, [0, 1]))


def test_linear_regression_and_regularization_match_sklearn() -> None:
    X, y = make_regression(
        n_samples=400, n_features=10, n_informative=4, noise=5.0, random_state=42
    )
    scaler = MyStandardScaler().fit(X)
    Xs = scaler.transform(X)
    y = y + 500.0  # Large non-zero intercept to catch bias regularization bugs

    # OLS
    my_ols = MyLinearRegression(learning_rate=0.1, n_iters=5000, tol=1e-12).fit(Xs, y)
    skl_ols = LinearRegression().fit(Xs, y)
    assert np.allclose(my_ols.weights_, skl_ols.coef_, atol=1e-2)
    assert my_ols.bias_ == pytest.approx(skl_ols.intercept_, abs=1e-2)

    # Ridge: MyRidge minimizes (1/2n)||Xw+b-y||^2 + (alpha/2)||w||^2
    # Equivalent to sklearn Ridge(alpha = alpha * n_samples)
    alpha = 0.2
    my_ridge = MyRidge(alpha=alpha, learning_rate=0.1, n_iters=5000, tol=1e-12).fit(Xs, y)
    skl_ridge = Ridge(alpha=alpha * Xs.shape[0]).fit(Xs, y)
    assert np.allclose(my_ridge.weights_, skl_ridge.coef_, atol=1e-2)
    assert my_ridge.bias_ == pytest.approx(skl_ridge.intercept_, abs=1e-2)

    # Lasso: proximal gradient should match sklearn Lasso closely AND produce exact zeros
    my_lasso = MyLasso(alpha=2.0, learning_rate=0.1, n_iters=5000, tol=1e-12).fit(Xs, y)
    skl_lasso = Lasso(alpha=2.0, max_iter=10000, tol=1e-10).fit(Xs, y)
    assert np.allclose(my_lasso.weights_, skl_lasso.coef_, atol=5e-2)
    assert my_lasso.bias_ == pytest.approx(skl_lasso.intercept_, abs=5e-2)
    assert np.any(my_lasso.weights_ == 0.0)

    # ElasticNet
    my_en = MyElasticNet(
        alpha=1.0, l1_ratio=0.5, learning_rate=0.1, n_iters=5000, tol=1e-12
    ).fit(Xs, y)
    skl_en = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000, tol=1e-10).fit(Xs, y)
    assert np.allclose(my_en.weights_, skl_en.coef_, atol=5e-2)
    assert my_en.bias_ == pytest.approx(skl_en.intercept_, abs=5e-2)


def test_linear_classifiers_match_ridge_classifier() -> None:
    X, y = make_classification(
        n_samples=600, n_features=12, n_informative=6, flip_y=0.15, random_state=42
    )
    scaler = MyStandardScaler().fit(X[:450])
    X_tr, X_te = scaler.transform(X[:450]), scaler.transform(X[450:])
    y_tr, y_te = y[:450], y[450:]

    alpha = 0.05
    my_rc = MyRidgeClassifier(alpha=alpha, learning_rate=0.1, n_iters=5000, tol=1e-12).fit(
        X_tr, y_tr
    )
    skl_rc = RidgeClassifier(alpha=alpha * X_tr.shape[0]).fit(X_tr, y_tr)

    assert np.array_equal(my_rc.predict(X_te), skl_rc.predict(X_te))
    assert accuracy(y_te, MyLinearClassifier(learning_rate=0.1, n_iters=5000).fit(X_tr, y_tr).predict(X_te)) > 0.70
    assert accuracy(y_te, MyLassoClassifier(alpha=0.01, learning_rate=0.1, n_iters=5000).fit(X_tr, y_tr).predict(X_te)) > 0.70
    assert accuracy(y_te, MyElasticNetClassifier(alpha=0.01, l1_ratio=0.5, learning_rate=0.1, n_iters=5000).fit(X_tr, y_tr).predict(X_te)) > 0.70


def test_logistic_regression_stability_and_sklearn_equivalence() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = stable_sigmoid(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))
    assert np.all(np.isfinite(s))
    assert s[0] == 0.0 and s[2] == 0.5 and s[-1] == 1.0

    X, y = make_classification(
        n_samples=600, n_features=10, n_informative=5, random_state=7
    )
    scaler = MyStandardScaler().fit(X[:450])
    X_tr, X_te = scaler.transform(X[:450]), scaler.transform(X[450:])
    y_tr, y_te = y[:450], y[450:]

    my_lr = MyLogisticRegression(learning_rate=0.2, n_iters=5000, alpha=0.0, tol=1e-12).fit(
        X_tr, y_tr
    )
    skl_lr = LogisticRegression(C=1e9, max_iter=5000, tol=1e-10).fit(X_tr, y_tr)

    preds = my_lr.predict(X_te)
    assert isinstance(preds, np.ndarray)
    assert np.allclose(my_lr.predict_proba(X_te), skl_lr.predict_proba(X_te)[:, 1], atol=1e-2)
    assert accuracy(y_te, preds) == pytest.approx(accuracy_score(y_te, skl_lr.predict(X_te)), abs=0.02)


def test_knn_matches_sklearn_exactly() -> None:
    X_r, y_r = make_regression(n_samples=250, n_features=8, noise=2.0, random_state=1)
    my_knr = MyKNNRegressor(k=7, batch_size=32).fit(X_r[:200], y_r[:200])
    skl_knr = KNeighborsRegressor(n_neighbors=7, metric="euclidean", algorithm="brute").fit(
        X_r[:200], y_r[:200]
    )
    assert np.allclose(my_knr.predict(X_r[200:]), skl_knr.predict(X_r[200:]), atol=1e-10)

    X_c, y_c = make_classification(n_samples=250, n_features=8, random_state=1)
    my_knc = MyKNNClassifier(k=7, batch_size=32).fit(X_c[:200], y_c[:200])
    skl_knc = KNeighborsClassifier(n_neighbors=7, metric="euclidean", algorithm="brute").fit(
        X_c[:200], y_c[:200]
    )
    assert np.array_equal(my_knc.predict(X_c[200:]), skl_knc.predict(X_c[200:]))


@pytest.mark.parametrize("activation", ["sigmoid", "tanh", "relu", "identity"])
def test_neural_network_backprop_gradient_check(activation: str) -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(12, 4))
    y_reg = rng.normal(0.0, 1.0, size=(12,))
    y_clf = rng.integers(0, 2, size=(12,)).astype(np.float64)

    reg = MyNeuralNetworkRegressor(
        input_size=4, hidden_sizes=[5, 3], output_size=1, activation=activation, alpha=0.01, random_state=42
    )
    clf = MyNeuralNetworkClassifier(
        input_size=4, hidden_sizes=[5, 3], output_size=1, activation=activation, alpha=0.01, random_state=42
    )

    assert _finite_diff_check(reg, X, y_reg, eps=1e-5) < 1e-6
    assert _finite_diff_check(clf, X, y_clf, eps=1e-5) < 1e-6


def test_neural_network_training_converges() -> None:
    X, y = make_classification(
        n_samples=500, n_features=8, n_informative=5, random_state=42
    )
    scaler = MyStandardScaler().fit(X[:400])
    X_tr, X_te = scaler.transform(X[:400]), scaler.transform(X[400:])
    y_tr, y_te = y[:400], y[400:]

    clf = MyNeuralNetworkClassifier(
        input_size=8, hidden_sizes=[16, 8], activation="relu", alpha=1e-4, random_state=42
    )
    clf.fit(X_tr, y_tr, learning_rate=0.05, epochs=200, optimizer="adam")
    assert clf.loss_history_[-1] < clf.loss_history_[0] * 0.5
    assert accuracy(y_te, clf.predict(X_te)) > 0.80

    Xr, yr = make_regression(n_samples=400, n_features=6, n_informative=4, noise=1.0, random_state=42)
    s_r = MyStandardScaler().fit(Xr[:320])
    Xr_tr, Xr_te = s_r.transform(Xr[:320]), s_r.transform(Xr[320:])
    yr_tr, yr_te = yr[:320], yr[320:]

    reg = MyNeuralNetworkRegressor(
        input_size=6, hidden_sizes=[16, 8], activation="relu", alpha=1e-4, random_state=42
    )
    reg.fit(Xr_tr, yr_tr, learning_rate=0.05, epochs=400, batch_size=64, optimizer="adam")
    assert reg.loss_history_[-1] < reg.loss_history_[0] * 0.05
    assert r2_score(yr_te, reg.predict(Xr_te)) > 0.95


def test_safe_extract_zip_blocks_zip_slip_and_non_https_urls(tmp_path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escaped.txt", "malicious")

    extract_dir = tmp_path / "out"
    extract_dir.mkdir()
    with pytest.raises(ValueError, match="Unsafe path traversal"):
        _safe_extract_zip(evil_zip, extract_dir)
    assert not (tmp_path / "escaped.txt").exists()

    abs_zip = tmp_path / "abs.zip"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr("/tmp/abs_escape.txt", "malicious")
    with pytest.raises(ValueError, match="Unsafe absolute path"):
        _safe_extract_zip(abs_zip, extract_dir)

    with pytest.raises(ValueError, match="Only HTTPS"):
        download_dataset(data_dir=tmp_path / "d", url="http://example.com/data.zip")


def test_metrics_reject_shape_mismatch_and_empty_inputs() -> None:
    y1 = np.array([1.0, 2.0, 3.0])
    y2 = np.array([[1.0], [2.0], [3.0]])
    for fn in (accuracy, f1_score_binary, rmse, mae, r2_score):
        with pytest.raises(ValueError):
            fn(y1, y2)
        with pytest.raises(ValueError):
            fn(np.array([]), np.array([]))


def test_linear_and_logistic_classifiers_handle_arbitrary_binary_labels() -> None:
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    for labels in (np.array([-1, -1, 1, 1]), np.array([2, 2, 3, 3])):
        lc = MyLinearClassifier(learning_rate=0.1, n_iters=500).fit(X, labels)
        assert np.array_equal(lc.predict(X), labels)

        lr = MyLogisticRegression(learning_rate=0.5, n_iters=500).fit(X, labels)
        assert np.array_equal(lr.predict(X), labels)

    # Non-binary labels must raise ValueError
    y_three = np.array([0, 1, 2, 0])
    with pytest.raises(ValueError, match="exactly 2 classes"):
        MyLinearClassifier().fit(X, y_three)
    with pytest.raises(ValueError, match="exactly 2 classes"):
        MyLogisticRegression().fit(X, y_three)


def test_linear_regression_divergence_guard() -> None:
    X = np.array([[10.0], [20.0], [30.0], [40.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model = MyLinearRegression(learning_rate=1e6, n_iters=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="diverged"):
            model.fit(X, y)


def test_neural_network_input_validation_and_consistent_loss_history() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=(20,))
    reg = MyNeuralNetworkRegressor(input_size=4, hidden_sizes=[6], random_state=0)
    with pytest.raises(ValueError, match="Expected 2D input with 4 features"):
        reg.fit(rng.normal(size=(20, 3)), y, epochs=2)

    reg.fit(X, y, learning_rate=0.05, epochs=5, batch_size=None)
    # Post-update loss recorded at the end of the final epoch must match current model loss
    final_pred = reg._forward_pass(X)[0][-1]
    assert reg.loss_history_[-1] == pytest.approx(reg._compute_loss(y.reshape(-1, 1), final_pred))
