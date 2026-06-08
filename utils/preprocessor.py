"""
Feature engineering and normalization pipeline.
Merges OHLCV+technical features with sentiment score.
"""
from __future__ import annotations

import os
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils.data_fetcher import FEATURE_COLS


SCALER_COLS = FEATURE_COLS  # columns to scale (sentiment appended separately)
ALL_FEATURE_COLS = FEATURE_COLS + ["sentiment"]


def build_feature_matrix(
    df: pd.DataFrame,
    sentiment_series: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Merge technical features with sentiment.
    sentiment_series: daily sentiment scores indexed like df; defaults to 0.
    """
    feat = df[FEATURE_COLS].copy()
    if sentiment_series is not None:
        feat["sentiment"] = sentiment_series.reindex(df.index).fillna(0.0)
    else:
        feat["sentiment"] = 0.0
    return feat.dropna()


def fit_scaler(df: pd.DataFrame, path: Optional[str] = None) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df[ALL_FEATURE_COLS].values)
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(scaler, path)
    return scaler


def load_scaler(path: str) -> MinMaxScaler:
    return joblib.load(path)


def scale_features(df: pd.DataFrame, scaler: MinMaxScaler) -> np.ndarray:
    return scaler.transform(df[ALL_FEATURE_COLS].values)


def inverse_scale_close(scaled_val: float, scaler: MinMaxScaler) -> float:
    """Inverse-transform a single scaled close price."""
    close_idx = ALL_FEATURE_COLS.index("close")
    dummy = np.zeros((1, len(ALL_FEATURE_COLS)))
    dummy[0, close_idx] = scaled_val
    original = scaler.inverse_transform(dummy)
    return float(original[0, close_idx])


def make_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(len(features) - seq_len):
        xs.append(features[i : i + seq_len])
        ys.append(targets[i + seq_len])
    return np.array(xs), np.array(ys)


def train_val_split(
    X: np.ndarray, y: np.ndarray, val_ratio: float = 0.1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split = int(len(X) * (1 - val_ratio))
    return X[:split], y[:split], X[split:], y[split:]
