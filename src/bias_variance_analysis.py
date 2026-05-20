"""
Bias-Variance Diagnostic Module

This module provides reusable helpers for diagnosing whether a model
suffers from high bias (underfitting), high variance (overfitting), or
sits in a balanced regime. It is intentionally model-agnostic — any
sklearn-compatible estimator/pipeline can be passed in.

Key Principles:
    1. Bias = train and test both poor; gap small.
    2. Variance = train very good; test much worse; gap large.
    3. The gap between train and test is the primary diagnostic signal.
    4. Cross-validation std is a direct measurement of variance.
    5. Learning curves disambiguate when point estimates are unclear:
       - converging high curves → bias
       - persistent train-CV gap → variance

Typical usage:

    from src.bias_variance_analysis import (
        evaluate_model_behavior,
        diagnose_bias_variance,
        compute_learning_curve,
        complexity_sweep,
    )

    behavior = evaluate_model_behavior(pipeline, X_train, X_test, y_train, y_test)
    diagnosis = diagnose_bias_variance(behavior, threshold_gap=0.10,
                                       threshold_low=0.75)

    lc = compute_learning_curve(pipeline, X_train, y_train)
    sweep = complexity_sweep(make_pipeline_fn, X_train, y_train,
                             param_name='clf__max_depth',
                             param_values=[1, 2, 3, 5, 8, None])

The diagnose_bias_variance helper returns a structured verdict with the
evidence that produced it, so the same logic can be reused in PR
descriptions, dashboards, or downstream automation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_score, learning_curve, validation_curve


@dataclass
class ModelBehavior:
    """A single train/test/CV snapshot for a fitted model."""

    train_score: float
    test_score: float
    cv_mean: float
    cv_std: float
    gap: float  # train - test (positive = potential overfit signature)
    scoring: str

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class Diagnosis:
    """A structured bias-vs-variance verdict with the supporting evidence."""

    verdict: str  # one of: 'high_bias', 'high_variance', 'balanced', 'both'
    reason: str
    recommendation: str
    behavior: ModelBehavior


def evaluate_model_behavior(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "accuracy",
) -> ModelBehavior:
    """
    Fit `estimator` on the training data, then capture every signal we need
    to reason about its bias-variance behaviour.

    Notes:
        - The estimator is cloned so the caller's instance is not mutated.
        - Cross-validation runs on TRAINING data only — the test set is
          touched exactly once, for the held-out score.
    """
    model = clone(estimator)
    model.fit(X_train, y_train)

    train_score = float(model.score(X_train, y_train))
    test_score = float(model.score(X_test, y_test))

    cv_scores = cross_val_score(
        clone(estimator),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    return ModelBehavior(
        train_score=train_score,
        test_score=test_score,
        cv_mean=float(np.mean(cv_scores)),
        cv_std=float(np.std(cv_scores)),
        gap=train_score - test_score,
        scoring=scoring,
    )


def diagnose_bias_variance(
    behavior: ModelBehavior,
    threshold_gap: float = 0.05,
    threshold_low: float = 0.75,
) -> Diagnosis:
    """
    Convert a `ModelBehavior` snapshot into a structured diagnosis.

    Heuristic rules (the assignment uses metric-driven justification, so we
    expose the thresholds explicitly):

    - effective_gap > threshold_gap and train_score high → high variance
    - test_score < threshold_low and effective_gap < threshold_gap → high bias
    - both of the above true → both (data / pipeline issue)
    - otherwise → balanced

    `effective_gap` is `max(train - test, train - cv_mean)`. The held-out
    test set is a single random sample of the data, so its gap can swing
    in either direction; the train-vs-CV gap is averaged over CV folds
    and is a more robust variance signal. We take the larger of the two
    so a model is flagged as high-variance if EITHER signal is loud
    enough.

    threshold_gap defaults to 0.05 (a 5-point effective gap is typically
    considered large for a held-out test of this size with 5-fold CV).
    threshold_low defaults to 0.75 — below this, train+test together is
    suspicious for a 3-class classifier on this dataset.
    """
    train, test = behavior.train_score, behavior.test_score
    train_test_gap = train - test
    train_cv_gap = train - behavior.cv_mean
    effective_gap = max(train_test_gap, train_cv_gap)

    high_variance = effective_gap > threshold_gap and train >= threshold_low
    high_bias = (
        test < threshold_low
        and abs(train_test_gap) <= threshold_gap
        and abs(train_cv_gap) <= threshold_gap
    )

    if high_variance and high_bias:
        return Diagnosis(
            verdict="both",
            reason=(
                f"Train={train:.3f}, Test={test:.3f}, "
                f"train-test gap={train_test_gap:+.3f}, "
                f"train-CV gap={train_cv_gap:+.3f}, "
                f"CV={behavior.cv_mean:.3f}±{behavior.cv_std:.3f}. "
                "Gap is large AND test score is poor — pipeline or data "
                "quality should be inspected before tuning."
            ),
            recommendation=(
                "Audit the data pipeline (leakage, missingness, label "
                "noise) before applying bias- or variance-focused fixes."
            ),
            behavior=behavior,
        )

    if high_variance:
        return Diagnosis(
            verdict="high_variance",
            reason=(
                f"Train={train:.3f} >> CV={behavior.cv_mean:.3f}±"
                f"{behavior.cv_std:.3f} (train-CV gap={train_cv_gap:+.3f}; "
                f"train-test gap={train_test_gap:+.3f}). "
                "Model is memorising the training set — its generalisation "
                "performance is materially worse than its training score."
            ),
            recommendation=(
                "Reduce model complexity (e.g. limit tree depth, increase K, "
                "raise regularisation), collect more training data, or apply "
                "feature selection."
            ),
            behavior=behavior,
        )

    if high_bias:
        return Diagnosis(
            verdict="high_bias",
            reason=(
                f"Train={train:.3f} and Test={test:.3f} are both low while "
                f"both gaps are small (train-test={train_test_gap:+.3f}, "
                f"train-CV={train_cv_gap:+.3f}). Model is underfitting — "
                "its functional form is not flexible enough for the signal."
            ),
            recommendation=(
                "Increase model complexity (e.g. deeper tree, smaller K, "
                "polynomial features), reduce regularisation, or add more "
                "informative features. More DATA will not help."
            ),
            behavior=behavior,
        )

    return Diagnosis(
        verdict="balanced",
        reason=(
            f"Train={train:.3f}, Test={test:.3f}, "
            f"train-test gap={train_test_gap:+.3f}, "
            f"train-CV gap={train_cv_gap:+.3f}, "
            f"CV={behavior.cv_mean:.3f}±{behavior.cv_std:.3f}. "
            "Train, test, and CV agree; gaps are within tolerance. Model "
            "is in a healthy bias-variance regime."
        ),
        recommendation=(
            "Iterate carefully — further complexity changes may push the "
            "model out of this balanced regime."
        ),
        behavior=behavior,
    )


def compute_learning_curve(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_sizes: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    cv: int = 5,
    scoring: str = "accuracy",
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generate the (train_sizes, train_scores, val_scores) tuple for a
    learning curve, using sklearn's `learning_curve` under the hood.

    Returns a dict so it can be JSON-serialised or pickled for later
    re-plotting without recomputing.
    """
    sizes, train_scores, val_scores = learning_curve(
        clone(estimator),
        X_train,
        y_train,
        cv=cv,
        train_sizes=np.asarray(train_sizes),
        scoring=scoring,
        shuffle=True,
        random_state=random_state,
        n_jobs=-1,
    )
    return {
        "train_sizes": sizes,
        "train_scores": train_scores,
        "val_scores": val_scores,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "val_mean": val_scores.mean(axis=1),
        "val_std": val_scores.std(axis=1),
    }


def complexity_sweep(
    estimator_factory: Callable[[], BaseEstimator],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_name: str,
    param_values: Iterable,
    cv: int = 5,
    scoring: str = "accuracy",
) -> pd.DataFrame:
    """
    Sweep a single complexity-related hyperparameter and return a
    DataFrame of (param_value, train_mean, train_std, val_mean, val_std).

    Uses sklearn's `validation_curve`, which automatically refits a fresh
    estimator for each parameter value on each CV fold. The returned
    DataFrame is in plot-ready shape:

        param_value   train_mean   train_std   val_mean   val_std
        ----------------------------------------------------------
        1             0.610        0.012       0.602      0.045
        2             0.730        0.015       0.711      0.040
        ...

    Notes on `param_name`:
        - If the estimator is a Pipeline whose final step is named
          `clf`, pass `'clf__max_depth'` etc.
        - If the estimator is a bare classifier, pass `'max_depth'`.
    """
    train_scores, val_scores = validation_curve(
        estimator_factory(),
        X_train,
        y_train,
        param_name=param_name,
        param_range=list(param_values),
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    return pd.DataFrame(
        {
            "param_value": list(param_values),
            "train_mean": train_scores.mean(axis=1),
            "train_std": train_scores.std(axis=1),
            "val_mean": val_scores.mean(axis=1),
            "val_std": val_scores.std(axis=1),
        }
    )


def format_behavior_table(
    rows: Sequence[Tuple[str, ModelBehavior]],
) -> pd.DataFrame:
    """Render a list of (label, ModelBehavior) tuples into a side-by-side
    comparison DataFrame — useful for showing baseline vs. intervention."""
    return pd.DataFrame(
        [
            {
                "Model": label,
                "Train score": round(b.train_score, 4),
                "Test score": round(b.test_score, 4),
                "Gap (train-test)": round(b.gap, 4),
                f"CV mean ({b.scoring})": round(b.cv_mean, 4),
                "CV std": round(b.cv_std, 4),
            }
            for label, b in rows
        ]
    )
