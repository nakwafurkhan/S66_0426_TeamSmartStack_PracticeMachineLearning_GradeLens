"""
Scaling Numerical Features Using StandardScaler

This module provides educational and practical utilities for scaling numerical
features safely with StandardScaler while avoiding data leakage.

Key Principle:
    Always split first, then fit StandardScaler on training numerical features
    only, and transform test data using the fitted scaler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ScalingReport:
    numerical_features: List[str]
    categorical_features: List[str]
    mean_before: Dict[str, float]
    std_before: Dict[str, float]
    mean_after: Dict[str, float]
    std_after: Dict[str, float]


class StandardScalerHelper:
    """Fit StandardScaler on training data only and reuse it safely."""

    def __init__(self) -> None:
        self.scaler: Optional[StandardScaler] = None
        self.numerical_features: List[str] = []
        self.categorical_features: List[str] = []
        self.feature_means_: Dict[str, float] = {}
        self.feature_stds_: Dict[str, float] = {}

    def build_preprocessor(
        self,
        numerical_features: List[str],
        categorical_features: List[str],
    ) -> ColumnTransformer:
        """Build a leak-safe preprocessing pipeline."""
        numeric_pipeline = Pipeline(steps=[("scaler", StandardScaler())])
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
        """Fit StandardScaler on training numerical features only."""
        self.numerical_features = list(numerical_features)
        self.categorical_features = list(categorical_features or [])
        train_copy = X_train.copy()

        if self.numerical_features:
            self.scaler = StandardScaler()
            train_copy[self.numerical_features] = self.scaler.fit_transform(X_train[self.numerical_features])
            self.feature_means_ = dict(zip(self.numerical_features, self.scaler.mean_))
            self.feature_stds_ = dict(zip(self.numerical_features, self.scaler.scale_))

        return train_copy

    def transform_test(self, X_test: pd.DataFrame) -> pd.DataFrame:
        """Transform test numerical features using the fitted scaler."""
        if self.scaler is None:
            raise ValueError("StandardScaler has not been fitted. Call fit_train_only() first.")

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
        X_train_scaled = self.fit_train_only(X_train, numerical_features, categorical_features)
        X_test_scaled = self.transform_test(X_test)
        return X_train_scaled, X_test_scaled

    def verify_scaling(self, X_scaled: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Check that scaled features are approximately centered with unit variance."""
        if not self.numerical_features:
            return {}

        verification = {}
        for feature in self.numerical_features:
            verification[feature] = {
                "mean": float(np.mean(X_scaled[feature])),
                "std": float(np.std(X_scaled[feature], ddof=0)),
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
            },
            path,
        )

    @staticmethod
    def load_scaler(path: str) -> Dict:
        """Load a previously fitted scaler bundle."""
        return joblib.load(path)

    def compare_scale_sensitivity(self, X: pd.DataFrame) -> pd.DataFrame:
        """Show raw scale differences across numerical features."""
        rows = []
        for feature in self.numerical_features:
            series = X[feature]
            rows.append(
                {
                    "feature": feature,
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "range": float(series.max() - series.min()),
                }
            )
        return pd.DataFrame(rows)


def quick_standard_scaling(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numerical_features: List[str],
    categorical_features: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScalerHelper]:
    """Convenience wrapper for leak-safe StandardScaler usage."""
    helper = StandardScalerHelper()
    X_train_scaled, X_test_scaled = helper.fit_transform_train_and_test(
        X_train=X_train,
        X_test=X_test,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )
    return X_train_scaled, X_test_scaled, helper
