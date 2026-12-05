"""Linear regression, linear classification, and logistic regression from scratch."""

from __future__ import annotations

from typing import Optional, Protocol

import numpy as np


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function without exp overflow."""
    z_arr = np.asarray(z, dtype=np.float64)
    pos = z_arr >= 0
    out = np.empty_like(z_arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def _soft_threshold(w: np.ndarray, thresh: float) -> np.ndarray:
    """Proximal operator for the L1 norm: sign(w) * max(|w| - thresh, 0)."""
    return np.sign(w) * np.maximum(np.abs(w) - thresh, 0.0)


class Penalty(Protocol):
    """Protocol for regularization penalties applied only to weights (never bias)."""

    def __call__(self, w: np.ndarray) -> float: ...
    def smooth_gradient(self, w: np.ndarray) -> np.ndarray: ...
    def proximal(self, w: np.ndarray, step_size: float) -> np.ndarray: ...


class L1Penalty:
    """L1 (Lasso) penalty: alpha * ||w||_1 (optimized via proximal gradient)."""

    def __init__(self, alpha: float = 0.1) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        self.alpha = float(alpha)

    def __call__(self, w: np.ndarray) -> float:
        return float(self.alpha * np.sum(np.abs(w)))

    def smooth_gradient(self, w: np.ndarray) -> np.ndarray:
        return np.zeros_like(w)

    def proximal(self, w: np.ndarray, step_size: float) -> np.ndarray:
        return _soft_threshold(w, step_size * self.alpha)


class L2Penalty:
    """L2 (Ridge) penalty: 0.5 * alpha * ||w||_2^2."""

    def __init__(self, alpha: float = 0.1) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        self.alpha = float(alpha)

    def __call__(self, w: np.ndarray) -> float:
        return float(0.5 * self.alpha * np.sum(np.square(w)))

    def smooth_gradient(self, w: np.ndarray) -> np.ndarray:
        return self.alpha * w

    def proximal(self, w: np.ndarray, step_size: float) -> np.ndarray:
        return w


class L1L2Penalty:
    """ElasticNet penalty: alpha * l1_ratio * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) * ||w||_2^2."""

    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError("l1_ratio must be between 0 and 1.")
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)

    def __call__(self, w: np.ndarray) -> float:
        l1_term = self.alpha * self.l1_ratio * np.sum(np.abs(w))
        l2_term = 0.5 * self.alpha * (1.0 - self.l1_ratio) * np.sum(np.square(w))
        return float(l1_term + l2_term)

    def smooth_gradient(self, w: np.ndarray) -> np.ndarray:
        return self.alpha * (1.0 - self.l1_ratio) * w

    def proximal(self, w: np.ndarray, step_size: float) -> np.ndarray:
        return _soft_threshold(w, step_size * self.alpha * self.l1_ratio)


class MyLinearRegression:
    """Linear Regression trained with (proximal) gradient descent.

    Minimizes:
        (1 / (2 * n)) * ||X w + b - y||_2^2 + penalty(w)

    Note that the bias term `b` is never regularized.
    """

    def __init__(
        self,
        regularization: Optional[Penalty] = None,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1.")
        self.regularization = regularization
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def _compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        if self.weights_ is None:
            raise RuntimeError("Model weights are not initialized.")
        residual = X @ self.weights_ + self.bias_ - y
        mse_term = 0.5 * float(np.mean(residual ** 2))
        reg_term = (
            self.regularization(self.weights_)
            if self.regularization is not None
            else 0.0
        )
        return mse_term + reg_term

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyLinearRegression":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []

        prev_loss = np.inf
        for i in range(self.n_iters):
            y_pred = X_arr @ self.weights_ + self.bias_
            error = y_pred - y_arr

            dw = (X_arr.T @ error) / n_samples
            if self.regularization is not None:
                dw = dw + self.regularization.smooth_gradient(self.weights_)
            db = float(np.mean(error))

            w_next = self.weights_ - self.learning_rate * dw
            if self.regularization is not None:
                w_next = self.regularization.proximal(w_next, self.learning_rate)

            self.weights_ = w_next
            self.bias_ -= self.learning_rate * db

            if i % 50 == 0 or i == self.n_iters - 1:
                loss = self._compute_loss(X_arr, y_arr)
                if not np.isfinite(loss):
                    raise ValueError(
                        "Gradient descent diverged (non-finite loss). Try a smaller learning_rate."
                    )
                self.loss_history_.append(loss)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.weights_ + self.bias_


class MyLasso(MyLinearRegression):
    """Linear Regression with L1 (Lasso) regularization (unregularized bias)."""

    def __init__(
        self,
        alpha: float = 0.1,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L1Penalty(alpha=alpha),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyRidge(MyLinearRegression):
    """Linear Regression with L2 (Ridge) regularization (unregularized bias)."""

    def __init__(
        self,
        alpha: float = 0.1,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L2Penalty(alpha=alpha),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyElasticNet(MyLinearRegression):
    """Linear Regression with ElasticNet (L1 + L2) regularization (unregularized bias)."""

    def __init__(
        self,
        alpha: float = 0.1,
        l1_ratio: float = 0.5,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L1L2Penalty(alpha=alpha, l1_ratio=l1_ratio),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyLinearClassifier(MyLinearRegression):
    """Binary classifier via least-squares linear regression with thresholding.

    Encodes any two distinct binary class labels as {-1, +1}, fits continuous
    linear predictions by minimizing regularized MSE, and classifies via
    sign(X w + b >= 0) at inference.
    """

    def __init__(
        self,
        regularization: Optional[Penalty] = None,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=regularization,
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyLinearClassifier":
        y_arr = np.asarray(y)
        classes = np.unique(y_arr)
        if classes.size != 2:
            raise ValueError(
                f"MyLinearClassifier requires exactly 2 classes, got {classes.size}: {classes.tolist()}."
            )
        self.classes_ = classes
        y_signed = np.where(y_arr == self.classes_[1], 1.0, -1.0)
        super().fit(X, y_signed)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return super().predict(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, self.classes_[1], self.classes_[0])


class MyLassoClassifier(MyLinearClassifier):
    """Least-squares binary classifier with L1 regularization."""

    def __init__(
        self,
        alpha: float = 0.01,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L1Penalty(alpha=alpha),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyRidgeClassifier(MyLinearClassifier):
    """Least-squares binary classifier with L2 regularization."""

    def __init__(
        self,
        alpha: float = 0.01,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L2Penalty(alpha=alpha),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyElasticNetClassifier(MyLinearClassifier):
    """Least-squares binary classifier with ElasticNet regularization."""

    def __init__(
        self,
        alpha: float = 0.01,
        l1_ratio: float = 0.5,
        learning_rate: float = 0.05,
        n_iters: int = 5000,
        tol: float = 1e-8,
    ) -> None:
        super().__init__(
            regularization=L1L2Penalty(alpha=alpha, l1_ratio=l1_ratio),
            learning_rate=learning_rate,
            n_iters=n_iters,
            tol=tol,
        )


class MyLogisticRegression:
    """Binary Logistic Regression trained with gradient descent.

    Minimizes binary cross-entropy loss with optional L2 penalty on weights:
        -(1/n) * sum(y log(p) + (1 - y) log(1 - p)) + 0.5 * alpha * ||w||_2^2
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iters: int = 5000,
        alpha: float = 0.0,
        tol: float = 1e-8,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.alpha = float(alpha)
        self.tol = tol
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.classes_: Optional[np.ndarray] = None
        self.loss_history_: list[float] = []

    def _compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        if self.weights_ is None:
            raise RuntimeError("Model weights are not initialized.")
        p = np.clip(probs, 1e-15, 1.0 - 1e-15)
        bce = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        reg = 0.5 * self.alpha * float(np.sum(self.weights_ ** 2))
        return bce + reg

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyLogisticRegression":
        X_arr = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        classes = np.unique(y_raw)
        if classes.size != 2:
            raise ValueError(
                f"MyLogisticRegression requires exactly 2 classes, got {classes.size}: {classes.tolist()}."
            )
        self.classes_ = classes
        y_arr = (y_raw == self.classes_[1]).astype(np.float64)
        n_samples, n_features = X_arr.shape

        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []

        prev_loss = np.inf
        for i in range(self.n_iters):
            logits = X_arr @ self.weights_ + self.bias_
            probs = stable_sigmoid(logits)
            error = probs - y_arr

            dw = (X_arr.T @ error) / n_samples + self.alpha * self.weights_
            db = float(np.mean(error))

            self.weights_ -= self.learning_rate * dw
            self.bias_ -= self.learning_rate * db

            if i % 50 == 0 or i == self.n_iters - 1:
                loss = self._compute_loss(probs, y_arr)
                if not np.isfinite(loss):
                    raise ValueError(
                        "Gradient descent diverged (non-finite loss). Try a smaller learning_rate."
                    )
                self.loss_history_.append(loss)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        return stable_sigmoid(X_arr @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        probs = self.predict_proba(X)
        return np.where(probs >= threshold, self.classes_[1], self.classes_[0])
