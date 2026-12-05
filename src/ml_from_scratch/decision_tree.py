"""Decision Tree Classifier implemented from scratch using entropy / information gain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MyNode:
    """Single node in a binary decision tree."""

    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["MyNode"] = None
    right: Optional["MyNode"] = None
    value: Optional[int] = None

    def is_leaf(self) -> bool:
        return self.value is not None


class MyDecisionTreeClassifier:
    """Entropy-based CART Decision Tree Classifier with O(N log N) split search.

    Parameters
    ----------
    max_depth : int
        Maximum depth of the tree.
    min_samples_split : int
        Minimum number of samples required to split an internal node.
    max_features : int or None
        Number of features to consider when looking for the best split.
        If None, all features are evaluated (in random permutation order for tie-breaking).
    random_state : int or None
        Seed for reproducible feature ordering / subsampling.
    """

    def __init__(
        self,
        max_depth: int = 100,
        min_samples_split: int = 2,
        max_features: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        if max_features is not None and max_features < 1:
            raise ValueError("max_features must be at least 1 or None.")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root: Optional[MyNode] = None
        self.classes_: Optional[np.ndarray] = None
        self._n_classes: int = 0
        self._rng: Optional[np.random.Generator] = None

    @staticmethod
    def _entropy_from_counts(counts: np.ndarray, total: np.ndarray | float) -> np.ndarray:
        """Compute Shannon entropy (base 2) from class counts along the last axis."""
        probs = np.divide(
            counts,
            total,
            out=np.zeros_like(counts, dtype=np.float64),
            where=total > 0,
        )
        log_probs = np.where(probs > 0, np.log2(np.where(probs > 0, probs, 1.0)), 0.0)
        return -np.sum(probs * log_probs, axis=-1)

    def _best_split(
        self, X: np.ndarray, y: np.ndarray, features: np.ndarray
    ) -> tuple[Optional[int], Optional[float], float]:
        """Find the feature and threshold maximizing information gain in O(F * N log N)."""
        n_samples = y.shape[0]
        total_counts = np.bincount(y, minlength=self._n_classes).astype(np.float64)
        parent_entropy = float(self._entropy_from_counts(total_counts, float(n_samples)))

        best_gain = 0.0
        best_feat: Optional[int] = None
        best_thresh: Optional[float] = None

        # Precompute one-hot matrix for fast cumulative class counts per sorted feature
        y_onehot = np.eye(self._n_classes, dtype=np.float64)[y]
        left_sizes = np.arange(1, n_samples, dtype=np.float64)[:, None]
        right_sizes = (n_samples - left_sizes)

        for feat in features:
            x_col = X[:, feat]
            order = np.argsort(x_col, kind="mergesort")
            x_sorted = x_col[order]

            # Valid split indices occur only where consecutive sorted values differ
            valid_mask = x_sorted[:-1] != x_sorted[1:]
            if not np.any(valid_mask):
                continue

            left_counts = np.cumsum(y_onehot[order], axis=0)[:-1]
            right_counts = total_counts - left_counts

            left_c = left_counts[valid_mask]
            right_c = right_counts[valid_mask]
            n_left = left_sizes[valid_mask]
            n_right = right_sizes[valid_mask]

            left_ent = self._entropy_from_counts(left_c, n_left)
            right_ent = self._entropy_from_counts(right_c, n_right)

            weighted_ent = (n_left[:, 0] * left_ent + n_right[:, 0] * right_ent) / n_samples
            gains = parent_entropy - weighted_ent

            local_best_pos = int(np.argmax(gains))
            local_best_gain = float(gains[local_best_pos])
            if local_best_gain > best_gain:
                split_indices = np.flatnonzero(valid_mask)
                idx = int(split_indices[local_best_pos])
                best_gain = local_best_gain
                best_feat = int(feat)
                best_thresh = float(0.5 * (x_sorted[idx] + x_sorted[idx + 1]))

        return best_feat, best_thresh, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> MyNode:
        n_samples, n_features = X.shape
        n_labels = int(np.unique(y).size)

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            majority_idx = int(np.argmax(np.bincount(y, minlength=self._n_classes)))
            return MyNode(value=majority_idx)

        n_select = (
            n_features
            if self.max_features is None
            else min(self.max_features, n_features)
        )
        if self._rng is None:
            raise RuntimeError("Random number generator is not initialized.")
        candidate_features = self._rng.choice(n_features, size=n_select, replace=False)

        best_feat, best_thresh, best_gain = self._best_split(X, y, candidate_features)

        # Guard against constant features or zero-gain splits
        if best_feat is None or best_thresh is None or best_gain <= 0.0:
            majority_idx = int(np.argmax(np.bincount(y, minlength=self._n_classes)))
            return MyNode(value=majority_idx)

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            majority_idx = int(np.argmax(np.bincount(y, minlength=self._n_classes)))
            return MyNode(value=majority_idx)

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return MyNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
        )

    def _traverse_tree(self, x: np.ndarray, node: MyNode) -> int:
        curr = node
        while not curr.is_leaf():
            if curr.feature is None or curr.threshold is None:
                raise RuntimeError("Corrupted internal node: missing feature or threshold.")
            if x[curr.feature] <= curr.threshold:
                if curr.left is None:
                    raise RuntimeError("Corrupted internal node: missing left child.")
                curr = curr.left
            else:
                if curr.right is None:
                    raise RuntimeError("Corrupted internal node: missing right child.")
                curr = curr.right
        if curr.value is None:
            raise RuntimeError("Corrupted leaf node: missing class value.")
        return curr.value

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyDecisionTreeClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self._n_classes = int(self.classes_.size)
        self._rng = np.random.default_rng(self.random_state)
        self.root = self._build_tree(X_arr, y_encoded, depth=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        encoded_preds = np.array(
            [self._traverse_tree(x, self.root) for x in X_arr], dtype=np.int64
        )
        return self.classes_[encoded_preds]
