"""
K-Nearest Neighbors (KNN) Training Module

This module provides utilities for training, tuning, and evaluating a KNN
classifier with leakage-safe preprocessing (StandardScaler for numerical
features + OneHotEncoder for categorical features) bundled inside a single
sklearn Pipeline.

Key Principles:
    1. KNN is a distance-based learner. Feature scaling is non-negotiable —
       otherwise the largest-scale feature dominates every distance
       computation and the rest of the features effectively disappear.
    2. Scaling MUST be inside a Pipeline so that the scaler is fit on
       training data only. Fitting the scaler on the full dataset (or on
       test data) leaks information about the test distribution into the
       training process.
    3. The optimal K is a function of the dataset, not a constant. Pick K by
       cross-validation on the training set, never by peeking at the test set.

Typical usage:

    from src.knn_model import build_knn_pipeline, tune_knn, evaluate_knn

    pipeline = build_knn_pipeline(numerical_cols, categorical_cols)
    best_pipeline, cv_results = tune_knn(pipeline, X_train, y_train,
                                         k_values=range(1, 31))
    metrics = evaluate_knn(best_pipeline, X_test, y_test)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_knn_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    n_neighbors: int = 5,
    metric: str = "minkowski",
    weights: str = "uniform",
) -> Pipeline:
    """
    Construct a leakage-safe KNN pipeline.

    The pipeline is structured as:
        ColumnTransformer
          ├── StandardScaler on numerical features
          └── OneHotEncoder on categorical features
        → KNeighborsClassifier

    StandardScaler centers each numerical feature at zero with unit
    variance, so every feature contributes on the same scale to the
    Euclidean distance. OneHotEncoder turns categorical labels into
    indicator columns that also live on a [0, 1] scale, which is
    compatible with the scaled numerical features.

    Args:
        numerical_cols: Numerical feature column names.
        categorical_cols: Categorical feature column names.
        n_neighbors: Initial K value (will typically be replaced by
            GridSearchCV).
        metric: Distance metric. "minkowski" with the default p=2 is
            Euclidean distance.
        weights: "uniform" (every neighbor votes equally) or "distance"
            (closer neighbors weighted higher).

    Returns:
        An unfitted sklearn Pipeline ready for .fit().
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    metric=metric,
                    weights=weights,
                ),
            ),
        ]
    )


def tune_knn(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k_values: Iterable[int] = range(1, 31),
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Tuple[Pipeline, Dict]:
    """
    Search for the best K with stratified K-fold cross-validation.

    Important: Cross-validation is performed on the TRAINING data only.
    The test set never influences hyperparameter selection.

    Args:
        pipeline: A pipeline built by `build_knn_pipeline`.
        X_train: Training features.
        y_train: Training target.
        k_values: Iterable of K values to try.
        cv: Number of CV folds.
        scoring: sklearn scoring string. We default to "f1_macro" because
            the GradeLens target is imbalanced — accuracy can be misleading.

    Returns:
        (best_pipeline, results_dict) where results_dict contains keys
        "best_k", "best_cv_score", "k_values", "mean_test_scores",
        "mean_train_scores" suitable for plotting.
    """
    param_grid = {"knn__n_neighbors": list(k_values)}

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    results = {
        "best_k": int(grid.best_params_["knn__n_neighbors"]),
        "best_cv_score": float(grid.best_score_),
        "k_values": list(k_values),
        "mean_test_scores": grid.cv_results_["mean_test_score"].tolist(),
        "mean_train_scores": grid.cv_results_["mean_train_score"].tolist(),
        "scoring": scoring,
        "cv": cv,
    }
    return grid.best_estimator_, results


def evaluate_knn(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict:
    """
    Compute classification metrics on the held-out test set.

    Returns:
        Dictionary with accuracy, macro-averaged precision/recall/F1,
        a per-class classification report (string), the confusion matrix
        as a numpy array, and the raw predictions.
    """
    predictions = model.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "predictions": predictions,
    }


def majority_class_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> Dict:
    """
    Train a DummyClassifier(strategy="most_frequent") and return its
    metrics on the same test set as the KNN model.

    The baseline is the "honest" reference: any real model must clearly
    beat it. If KNN only marginally beats most_frequent on accuracy, that
    is a red flag — especially on imbalanced data where the majority
    class strategy can look deceptively strong.
    """
    baseline = DummyClassifier(strategy="most_frequent", random_state=random_state)
    baseline.fit(X_train, y_train)
    predictions = baseline.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "predictions": predictions,
    }
