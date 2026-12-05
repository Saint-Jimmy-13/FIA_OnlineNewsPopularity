"""Evaluation metrics implemented from scratch using NumPy."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _validate_1d_pair(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dtype: Optional[np.dtype | type] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate that y_true and y_pred are non-empty 1D arrays with identical shapes."""
    y_true_arr = np.asarray(y_true, dtype=dtype)
    y_pred_arr = np.asarray(y_pred, dtype=dtype)
    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D arrays, got shapes {y_true_arr.shape} and {y_pred_arr.shape}."
        )
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true_arr.shape}, y_pred has shape {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Input arrays must not be empty.")
    return y_true_arr, y_pred_arr


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    y_true_arr, y_pred_arr = _validate_1d_pair(y_true, y_pred)
    return float(np.mean(y_true_arr == y_pred_arr))


def f1_score_binary(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """Compute binary F1 score for the specified positive class label."""
    y_true_arr, y_pred_arr = _validate_1d_pair(y_true, y_pred)
    tp = np.sum((y_true_arr == pos_label) & (y_pred_arr == pos_label))
    fp = np.sum((y_true_arr != pos_label) & (y_pred_arr == pos_label))
    fn = np.sum((y_true_arr == pos_label) & (y_pred_arr != pos_label))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    y_true_arr, y_pred_arr = _validate_1d_pair(y_true, y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_pred_arr - y_true_arr) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE)."""
    y_true_arr, y_pred_arr = _validate_1d_pair(y_true, y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_pred_arr - y_true_arr)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination (R^2)."""
    y_true_arr, y_pred_arr = _validate_1d_pair(y_true, y_pred, dtype=np.float64)
    ss_res = np.sum((y_true_arr - y_pred_arr) ** 2)
    ss_tot = np.sum((y_true_arr - np.mean(y_true_arr)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)
