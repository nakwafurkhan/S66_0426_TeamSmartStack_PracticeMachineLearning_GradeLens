"""
Baseline Models Using Simple Heuristics

This module provides honest baseline strategies for classification and regression
so model performance can be compared against a trivial reference.

Key Principle:
    Always split first. Fit baseline logic only on training data, then evaluate
    on held-out data to avoid leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


@dataclass
class ClassificationBaselineResult:
    strategy: str
    accuracy: float
    report: str
    predictions: np.ndarray


@dataclass
class RegressionBaselineResult:
    strategy: str
    mse: float
    mae: float
    r2: float
    predictions: np.ndarray


class BaselineModeler:
    """Create and evaluate baseline models for classification or regression."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data before fitting any baseline."""
        stratify_y = y if stratify else None
        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_y,
        )

    def classification_baseline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        strategy: str = "most_frequent",
    ) -> ClassificationBaselineResult:
        """Evaluate a DummyClassifier baseline."""
        baseline = DummyClassifier(strategy=strategy, random_state=self.random_state)
        baseline.fit(X_train, y_train)
        predictions = baseline.predict(X_test)
        report = classification_report(y_test, predictions, zero_division=0)
        return ClassificationBaselineResult(
            strategy=strategy,
            accuracy=float(accuracy_score(y_test, predictions)),
            report=report,
            predictions=predictions,
        )

    def heuristic_classification_baseline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        heuristic_fn: Callable[[pd.DataFrame], pd.Series],
        name: str = "heuristic_rule",
    ) -> ClassificationBaselineResult:
        """Evaluate a hand-crafted heuristic baseline derived from training data logic."""
        _ = y_train  # Kept for API symmetry; heuristics should still be derived from train only.
        predictions = heuristic_fn(X_test)
        report = classification_report(y_test, predictions, zero_division=0)
        return ClassificationBaselineResult(
            strategy=name,
            accuracy=float(accuracy_score(y_test, predictions)),
            report=report,
            predictions=np.asarray(predictions),
        )

    def regression_baseline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        strategy: str = "mean",
    ) -> RegressionBaselineResult:
        """Evaluate a DummyRegressor baseline."""
        baseline = DummyRegressor(strategy=strategy)
        baseline.fit(X_train, y_train)
        predictions = baseline.predict(X_test)
        return RegressionBaselineResult(
            strategy=strategy,
            mse=float(mean_squared_error(y_test, predictions)),
            mae=float(mean_absolute_error(y_test, predictions)),
            r2=float(r2_score(y_test, predictions)),
            predictions=predictions,
        )

    def compare_classification_models(
        self,
        y_test: pd.Series,
        baseline_predictions: np.ndarray,
        model_predictions: np.ndarray,
    ) -> Dict[str, Dict[str, float]]:
        """Compare baseline and model using the same metrics."""
        return {
            "baseline": {
                "accuracy": float(accuracy_score(y_test, baseline_predictions)),
            },
            "model": {
                "accuracy": float(accuracy_score(y_test, model_predictions)),
            },
        }

    def compare_regression_models(
        self,
        y_test: pd.Series,
        baseline_predictions: np.ndarray,
        model_predictions: np.ndarray,
    ) -> Dict[str, Dict[str, float]]:
        """Compare regression baseline and model using the same metrics."""
        return {
            "baseline": {
                "mse": float(mean_squared_error(y_test, baseline_predictions)),
                "mae": float(mean_absolute_error(y_test, baseline_predictions)),
                "r2": float(r2_score(y_test, baseline_predictions)),
            },
            "model": {
                "mse": float(mean_squared_error(y_test, model_predictions)),
                "mae": float(mean_absolute_error(y_test, model_predictions)),
                "r2": float(r2_score(y_test, model_predictions)),
            },
        }

    def majority_class_summary(self, y_train: pd.Series) -> Dict[str, object]:
        """Summarize the majority class and its share."""
        counts = y_train.value_counts(normalize=False)
        majority_class = counts.idxmax()
        majority_share = float(counts.max() / len(y_train))
        return {
            "majority_class": majority_class,
            "count": int(counts.max()),
            "share": majority_share,
            "distribution": counts.to_dict(),
        }

    def mean_and_median_summary(self, y_train: pd.Series) -> Dict[str, float]:
        """Summarize simple regression baselines."""
        return {
            "mean": float(np.mean(y_train)),
            "median": float(np.median(y_train)),
        }


def majority_class_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ClassificationBaselineResult:
    """Convenience helper for a majority-class classification baseline."""
    modeler = BaselineModeler(random_state=random_state)
    X_train, X_test, y_train, y_test = modeler.split_data(X, y, test_size=test_size, stratify=True)
    return modeler.classification_baseline(X_train, y_train, X_test, y_test, strategy="most_frequent")


def mean_regression_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> RegressionBaselineResult:
    """Convenience helper for a mean regression baseline."""
    modeler = BaselineModeler(random_state=random_state)
    X_train, X_test, y_train, y_test = modeler.split_data(X, y, test_size=test_size, stratify=False)
    return modeler.regression_baseline(X_train, y_train, X_test, y_test, strategy="mean")
