"""Vectorized k-Nearest Neighbors (KNN) Regressor and Classifier in NumPy."""

from __future__ import annotations

from typing import Optional

import numpy as np


class _BaseKNN:
    """Base class for batched Euclidean k-Nearest Neighbors."""

    def __init__(self, k: int = 3, batch_size: int = 512) -> None:
        if k < 1:
            raise ValueError("k must be at least 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.k = k
        self.batch_size = batch_size
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self._train_sq_norms: Optional[np.ndarray] = None

    def _fit_base(self, X: np.ndarray, y: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.k > X_arr.shape[0]:
            raise ValueError(
                f"k={self.k} cannot exceed number of training samples ({X_arr.shape[0]})."
            )
        self.X_train_ = X_arr
        self.y_train_ = np.asarray(y)
        self._train_sq_norms = np.sum(X_arr ** 2, axis=1)

    def _kneighbors_indices_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """Compute indices of the k nearest training points for a batch of queries."""
        if self.X_train_ is None or self._train_sq_norms is None:
            raise RuntimeError("Model must be fitted before querying neighbors.")
        batch_sq_norms = np.sum(X_batch ** 2, axis=1, keepdims=True)
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b (monotonic with Euclidean distance)
        sq_dists = batch_sq_norms + self._train_sq_norms[None, :] - 2.0 * (X_batch @ self.X_train_.T)
        np.maximum(sq_dists, 0.0, out=sq_dists)

        if self.k < self.X_train_.shape[0]:
            k_idx = np.argpartition(sq_dists, kth=self.k - 1, axis=1)[:, : self.k]
        else:
            k_idx = np.argsort(sq_dists, axis=1)
        return k_idx


class MyKNNRegressor(_BaseKNN):
    """k-Nearest Neighbors Regressor using batched Euclidean distance."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyKNNRegressor":
        self._fit_base(X, np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_test = X_arr.shape[0]
        preds = np.empty(n_test, dtype=np.float64)

        for start in range(0, n_test, self.batch_size):
            end = min(start + self.batch_size, n_test)
            k_idx = self._kneighbors_indices_batch(X_arr[start:end])
            preds[start:end] = np.mean(self.y_train_[k_idx], axis=1)

        return preds


class MyKNNClassifier(_BaseKNN):
    """k-Nearest Neighbors Classifier using batched Euclidean distance and majority vote."""

    def __init__(self, k: int = 3, batch_size: int = 512) -> None:
        super().__init__(k=k, batch_size=batch_size)
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyKNNClassifier":
        self.classes_, y_encoded = np.unique(np.asarray(y), return_inverse=True)
        self._fit_base(X, y_encoded)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_test = X_arr.shape[0]
        n_classes = self.classes_.size
        encoded_preds = np.empty(n_test, dtype=np.int64)

        for start in range(0, n_test, self.batch_size):
            end = min(start + self.batch_size, n_test)
            k_idx = self._kneighbors_indices_batch(X_arr[start:end])
            neighbor_labels = self.y_train_[k_idx]  # (batch, k)
            # Count class votes per row using vectorized broadcasting
            votes = (neighbor_labels[:, :, None] == np.arange(n_classes)[None, None, :]).sum(axis=1)
            encoded_preds[start:end] = np.argmax(votes, axis=1)

        return self.classes_[encoded_preds]
