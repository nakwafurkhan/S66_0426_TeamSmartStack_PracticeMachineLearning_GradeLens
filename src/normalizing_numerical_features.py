"""
Normalizing Numerical Features Using MinMaxScaler

This module provides utilities for normalizing numerical features into a bounded
range with MinMaxScaler while avoiding data leakage.

Key Principle:
    Split first. Fit MinMaxScaler on training numerical features only. Transform
    test data with the fitted scaler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


@dataclass
class NormalizationReport:
    numerical_features: List[str]
    categorical_features: List[str]
    min_before: Dict[str, float]
    max_before: Dict[str, float]
    min_after: Dict[str, float]
    max_after: Dict[str, float]


class MinMaxNormalizer:
    """Fit MinMaxScaler on training data only and reuse it safely."""

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0)) -> None:
        self.scaler: Optional[MinMaxScaler] = None
        self.feature_range = feature_range
        self.numerical_features: List[str] = []
        self.categorical_features: List[str] = []
        self.feature_mins_: Dict[str, float] = {}
        self.feature_maxs_: Dict[str, float] = {}

    def build_preprocessor(
        self,
        numerical_features: List[str],
        categorical_features: List[str],
    ) -> ColumnTransformer:
        """Build a leak-safe preprocessing pipeline for normalization and encoding."""
        numeric_pipeline = Pipeline(steps=[("scaler", MinMaxScaler(feature_range=self.feature_range))])
        categorical_pipeline = Pipeline(steps=[("encoder", OneHotEncoder(handle_unknown="ignore"))])

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numerical_features),
                ("cat", categorical_pipeline, categorical_features),
            ]
        )

    def fit_train_only(
        self,
        X_train: pd.DataFrame,
        numerical_features: List[str],
        categorical_features: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fit MinMaxScaler on training numerical features only."""
        self.numerical_features = list(numerical_features)
        self.categorical_features = list(categorical_features or [])
        train_copy = X_train.copy()

        if self.numerical_features:
            self.scaler = MinMaxScaler(feature_range=self.feature_range)
            train_copy[self.numerical_features] = self.scaler.fit_transform(X_train[self.numerical_features])
            self.feature_mins_ = dict(zip(self.numerical_features, self.scaler.data_min_))
            self.feature_maxs_ = dict(zip(self.numerical_features, self.scaler.data_max_))

        return train_copy

    def transform_test(self, X_test: pd.DataFrame) -> pd.DataFrame:
        """Transform test numerical features using the fitted scaler."""
        if self.scaler is None:
            raise ValueError("MinMaxScaler has not been fitted. Call fit_train_only() first.")

        test_copy = X_test.copy()
        if self.numerical_features:
            test_copy[self.numerical_features] = self.scaler.transform(X_test[self.numerical_features])
        return test_copy

    def fit_transform_train_and_test(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        numerical_features: List[str],
        categorical_features: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fit on train, then transform train and test numerically."""
        X_train_normalized = self.fit_train_only(X_train, numerical_features, categorical_features)
        X_test_normalized = self.transform_test(X_test)
        return X_train_normalized, X_test_normalized

    def verify_normalization(self, X_normalized: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Check that normalized features are within the expected range for training data."""
        if not self.numerical_features:
            return {}

        verification = {}
        for feature in self.numerical_features:
            verification[feature] = {
                "min": float(np.min(X_normalized[feature])),
                "max": float(np.max(X_normalized[feature])),
            }
        return verification

    def save_scaler(self, path: str) -> None:
        """Persist the fitted scaler for production use."""
        if self.scaler is None:
            raise ValueError("No fitted scaler to save.")

        joblib.dump(
            {
                "scaler": self.scaler,
                "numerical_features": self.numerical_features,
                "categorical_features": self.categorical_features,
                "feature_range": self.feature_range,
            },
            path,
        )

    @staticmethod
    def load_scaler(path: str) -> Dict:
        """Load a previously fitted normalization bundle."""
        return joblib.load(path)

    def compare_scale_sensitivity(self, X: pd.DataFrame) -> pd.DataFrame:
        """Summarize raw ranges to motivate normalization choice."""
        rows = []
        for feature in self.numerical_features:
            series = X[feature]
            rows.append(
                {
                    "feature": feature,
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "range": float(series.max() - series.min()),
                    "std": float(series.std()),
                }
            )
        return pd.DataFrame(rows)


def quick_minmax_normalization(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numerical_features: List[str],
    categorical_features: Optional[List[str]] = None,
    feature_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[pd.DataFrame, pd.DataFrame, MinMaxNormalizer]:
    """Convenience wrapper for leak-safe MinMaxScaler usage."""
    normalizer = MinMaxNormalizer(feature_range=feature_range)
    X_train_normalized, X_test_normalized = normalizer.fit_transform_train_and_test(
        X_train=X_train,
        X_test=X_test,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )
    return X_train_normalized, X_test_normalized, normalizer
