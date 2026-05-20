"""
Decision Tree Training Module

This module provides utilities for training, tuning, and interpreting a
Decision Tree classifier for the GradeLens project. It is intentionally
self-contained — it does not depend on `src/bias_variance_analysis`, so
the corresponding notebook can be reviewed and merged independently.

Key Principles:
    1. Decision Trees require NO feature scaling — splits are based on
       rank order, not magnitude. The categorical feature still needs
       one-hot encoding, which we do inside a Pipeline so the encoding
       is fitted on training data only.
    2. An unconstrained tree memorises the training set (100% train
       accuracy, large gap to test). We always tune `max_depth` and
       `min_samples_leaf` together via GridSearchCV on the training set.
    3. Cross-validation runs on TRAINING data only. The test set is
       touched exactly once, for the final reported metrics.

Typical usage:

    from src.decision_tree import (
        build_tree_pipeline, tune_tree, evaluate_tree, feature_importances,
    )

    pipeline = build_tree_pipeline(Config.NUMERICAL_FEATURES,
                                   Config.CATEGORICAL_FEATURES)
    best_pipeline, results = tune_tree(pipeline, X_train, y_train)
    metrics = evaluate_tree(best_pipeline, X_test, y_test)
    importances = feature_importances(best_pipeline)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


@dataclass
class TreeBehavior:
    """Train/test/CV snapshot for a fitted Decision Tree pipeline."""

    train_score: float
    test_score: float
    cv_mean: float
    cv_std: float
    train_test_gap: float
    train_cv_gap: float


def build_tree_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    min_samples_split: int = 2,
    criterion: str = "gini",
    random_state: int = 42,
    class_weight: Optional[str] = None,
) -> Pipeline:
    """
    Build a leakage-safe Decision Tree pipeline.

    Decision Trees don't need scaling, but we still wrap them in a
    Pipeline so the OneHotEncoder for the categorical Department feature
    fits on training data only. The classifier step is named `'clf'` so
    GridSearchCV can address its hyperparameters as `'clf__max_depth'`.

    Notes:
        - We use `OneHotEncoder` (not LabelEncoder) so the tree doesn't
          spuriously treat encoded values as ordinal.
        - `handle_unknown='ignore'` lets the pipeline cope with unseen
          categories at prediction time.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    min_samples_split=min_samples_split,
                    criterion=criterion,
                    random_state=random_state,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def evaluate_tree(
    model: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "accuracy",
) -> Dict:
    """
    Compute the four metrics the assignment requires: train score, test
    score, cross-validation mean ± std, and per-class breakdown.

    The estimator is cloned twice — once for the fit-and-score on the
    held-out test set, once for cross-validation on the training set —
    so the caller's instance is not mutated.
    """
    fitted = clone(model)
    fitted.fit(X_train, y_train)

    train_score = float(fitted.score(X_train, y_train))
    test_score = float(fitted.score(X_test, y_test))
    test_pred = fitted.predict(X_test)

    cv_scores = cross_val_score(
        clone(model), X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
    )

    behaviour = TreeBehavior(
        train_score=train_score,
        test_score=test_score,
        cv_mean=float(np.mean(cv_scores)),
        cv_std=float(np.std(cv_scores)),
        train_test_gap=train_score - test_score,
        train_cv_gap=train_score - float(np.mean(cv_scores)),
    )

    return {
        "fitted": fitted,
        "behaviour": behaviour,
        "test_predictions": test_pred,
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision_macro": float(
            precision_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_test, test_pred, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, test_pred),
    }


def tune_tree(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_depth_values: Iterable = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, None),
    min_samples_leaf_values: Iterable = (1, 2, 5, 10, 20),
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Tuple[Pipeline, Dict]:
    """
    Joint grid search over `max_depth` × `min_samples_leaf`.

    We use `f1_macro` as the scoring metric because the GradeLens target
    is imbalanced — accuracy alone would let a model that always
    predicts the majority class look misleadingly competitive.

    Returns:
        (best_pipeline, results_dict) where `results_dict` contains
        `best_params`, `best_score`, `cv_results_` (the full sklearn
        dict), `max_depth_values`, `min_samples_leaf_values`. Cross-
        validation is on the training set only.
    """
    param_grid = {
        "clf__max_depth": list(max_depth_values),
        "clf__min_samples_leaf": list(min_samples_leaf_values),
    }
    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    return grid.best_estimator_, {
        "best_params": grid.best_params_,
        "best_score": float(grid.best_score_),
        "cv_results_": grid.cv_results_,
        "max_depth_values": list(max_depth_values),
        "min_samples_leaf_values": list(min_samples_leaf_values),
        "scoring": scoring,
        "cv": cv,
    }


def feature_importances(
    fitted_pipeline: Pipeline,
) -> pd.DataFrame:
    """
    Pull the fitted DecisionTreeClassifier's `feature_importances_` out
    of the pipeline and pair them with their (post-encoding) column
    names. Returns a tidy DataFrame sorted descending.

    Decision-tree feature importance = total impurity reduction
    attributable to each feature, weighted by the number of samples at
    each node where it was used. It tells you what the model relied on,
    not necessarily what is *causally* important — sanity-check against
    domain knowledge.
    """
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    classifier = fitted_pipeline.named_steps["clf"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    return (
        pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def majority_class_baseline_accuracy(
    y_train: pd.Series,
    y_test: pd.Series,
) -> float:
    """
    Compute the accuracy of always predicting the training-set majority
    class on the test set. This is the reference any real model must
    beat to claim it has learned anything.
    """
    majority = y_train.value_counts(normalize=False).idxmax()
    return float((y_test == majority).mean())
