"""Dataset loading, leak-free preprocessing, and feature scaling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Optional
from urllib.parse import urlparse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00332/"
    "OnlineNewsPopularity.zip"
)
NON_PREDICTIVE_COLUMNS = ("url", "timedelta")
TARGET_COLUMN = "shares"
CLASSIFICATION_THRESHOLD = 1400


class MyStandardScaler:
    """Standardize features by removing the mean and scaling to unit variance.

    Fit exclusively on training data to prevent train/test data leakage.
    Constant features (std == 0) are safely left unscaled (scale = 1.0).
    """

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "MyStandardScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


@dataclass
class DatasetSplit:
    """Container for leak-free preprocessed train/(optional val)/test splits."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    imputer: SimpleImputer
    scaler: MyStandardScaler
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract a zip archive while blocking path traversal (Zip Slip)."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute():
                raise ValueError(f"Unsafe absolute path in archive: {member.filename}")
            target_path = (dest_resolved / member_path).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe path traversal in archive: {member.filename}")
        zf.extractall(dest_resolved)


def download_dataset(
    data_dir: str | Path = "data",
    url: str = DATASET_URL,
    timeout: float = 60.0,
) -> Path:
    """Download and safely extract the UCI Online News Popularity dataset if missing."""
    data_path = Path(data_dir)
    csv_path = data_path / "OnlineNewsPopularity" / "OnlineNewsPopularity.csv"
    if csv_path.exists():
        return csv_path

    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Only HTTPS download URLs are permitted, got scheme '{parsed.scheme}'.")

    data_path.mkdir(parents=True, exist_ok=True)
    zip_path = data_path / "OnlineNewsPopularity.zip"
    if not zip_path.exists():
        tmp_path = data_path / "OnlineNewsPopularity.zip.part"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(response, out_f)
            tmp_path.replace(zip_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    _safe_extract_zip(zip_path, data_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected dataset file at {csv_path} after extraction."
        )
    return csv_path


def load_raw_dataframe(
    csv_path: str | Path | None = None,
    data_dir: str | Path = "data",
    drop_non_predictive: bool = True,
) -> pd.DataFrame:
    """Load the Online News Popularity CSV with cleaned column names."""
    path = Path(csv_path) if csv_path is not None else download_dataset(data_dir)
    df = pd.read_csv(path)
    df = df.rename(columns=lambda c: c.strip())
    if drop_non_predictive:
        cols_to_drop = [c for c in NON_PREDICTIVE_COLUMNS if c in df.columns]
        df = df.drop(columns=cols_to_drop)
    return df


def prepare_dataset(
    df: pd.DataFrame,
    task: str,
    test_size: float = 0.2,
    val_size: float = 0.0,
    random_state: int = 42,
    threshold: int = CLASSIFICATION_THRESHOLD,
    scale_features: bool = True,
) -> DatasetSplit:
    """Split raw DataFrame and fit imputation/scaling strictly on training data.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame containing predictive features and the target column.
    task : {'classification', 'regression'}
        Target task type.
    test_size : float
        Fraction of the full dataset reserved for the test set.
    val_size : float
        Fraction of the full dataset reserved for a validation set (0 for none).
    random_state : int
        Random seed for reproducible splitting.
    threshold : int
        Share threshold defining class 1 (shares >= threshold) in classification.
    scale_features : bool
        Whether to apply z-score standardization fit on the training set.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task must be 'classification' or 'regression'.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")
    if val_size < 0.0 or (test_size + val_size) >= 1.0:
        raise ValueError("val_size must be >= 0 and test_size + val_size must be < 1.")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in DataFrame.")

    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X_raw = df[feature_cols].to_numpy(dtype=np.float64)
    y_raw = df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    if task == "classification":
        y = (y_raw >= threshold).astype(np.int64)
        stratify_full = y
    else:
        y = y_raw.astype(np.float64)
        stratify_full = None

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_full,
    )

    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None
    if val_size > 0.0:
        relative_val_size = val_size / (1.0 - test_size)
        stratify_train = y_train_full if task == "classification" else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=relative_val_size,
            random_state=random_state,
            stratify=stratify_train,
        )
    else:
        X_train, y_train = X_train_full, y_train_full

    imputer = SimpleImputer(strategy="mean")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    if X_val is not None:
        X_val = imputer.transform(X_val)

    scaler = MyStandardScaler()
    if scale_features:
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        if X_val is not None:
            X_val = scaler.transform(X_val)
    else:
        scaler.fit(X_train)

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_cols,
        imputer=imputer,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
    )
