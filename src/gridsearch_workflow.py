"""
GridSearchCV Workflow Module

This module provides reusable helpers for disciplined hyperparameter
tuning via `GridSearchCV` on the GradeLens project. The patterns it
encodes are the ones the lesson is most insistent about:

    1. Preprocessing belongs INSIDE the Pipeline. Anything that depends
       on data statistics (StandardScaler, OneHotEncoder, imputation)
       must be fit per-fold by the CV machinery, never on the full
       training set in advance.
    2. The test set is touched exactly once, after tuning is complete.
    3. The scoring metric is chosen explicitly to align with the
       business objective — `macro_f1` for the imbalanced 3-class
       GradeLens target, not the default `accuracy`.
    4. Both the best CV score AND its standard deviation are reported,
       so a 0.82 ± 0.15 result is not silently confused with a stable
       0.82.

It is self-contained — it does not import from any of the other
in-flight modules (`knn_model`, `bias_variance_analysis`,
`decision_tree`, `feature_importance_analysis`), so the corresponding
PR can be reviewed and merged independently.

Typical usage:

    from src.gridsearch_workflow import (
        build_logreg_pipeline,
        evaluate_pipeline,
        run_grid_search,
        compare_baseline_to_tuned,
    )

    pipeline = build_logreg_pipeline(...)
    baseline = evaluate_pipeline(pipeline, X_train, X_test, y_train, y_test)

    grid, results = run_grid_search(
        pipeline, X_train, y_train,
        param_grid={
            'clf__C': [0.01, 0.1, 1, 10, 100],
            'clf__penalty': ['l1', 'l2'],
        },
        scoring='f1_macro',
    )
    tuned = evaluate_pipeline(grid.best_estimator_, X_train, X_test,
                              y_train, y_test, already_fitted=True)
    print(compare_baseline_to_tuned(baseline, tuned))
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_logreg_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    C: float = 1.0,
    penalty: str = "l2",
    solver: str = "lbfgs",
    max_iter: int = 1000,
    random_state: int = 42,
    class_weight: Optional[str] = None,
) -> Pipeline:
    """
    Construct a leakage-safe Logistic Regression pipeline.

    The pipeline structure is:

        ColumnTransformer
          ├── StandardScaler on numerical features
          └── OneHotEncoder on categorical features
        → LogisticRegression

    Logistic Regression depends on scale (it minimises a regularised
    loss whose gradient is feature-scale-sensitive), so scaling is
    non-negotiable. By putting StandardScaler INSIDE the pipeline we
    ensure GridSearchCV re-fits the scaler on each CV fold's training
    slice — no test-fold information leaks into the scaler's mean and
    variance.

    The classifier step is named `'clf'` so GridSearchCV can address
    its hyperparameters as `clf__C`, `clf__penalty`, etc.

    Args:
        C: Inverse of regularization strength. Smaller C => stronger
           regularization => more bias, less variance.
        penalty: 'l1' (Lasso — induces sparsity) or 'l2' (Ridge — shrinks
                 toward zero).
        solver: 'lbfgs' (l2 only), 'liblinear' (l1+l2, no multinomial),
                'saga' (all penalties + multinomial).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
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
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    solver=solver,
                    max_iter=max_iter,
                    random_state=random_state,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "accuracy",
    already_fitted: bool = False,
) -> Dict[str, Any]:
    """
    Fit (if needed) and produce a complete train / test / CV summary.

    Cross-validation always uses a freshly cloned, UNFITTED estimator on
    the training set only. The test set is touched exactly once via
    `.score(X_test, y_test)` and `.predict(X_test)`.
    """
    fitted = pipeline if already_fitted else clone(pipeline).fit(X_train, y_train)
    test_pred = fitted.predict(X_test)
    cv_scores = cross_val_score(
        clone(pipeline) if already_fitted else clone(pipeline),
        X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1,
    )
    return {
        "fitted": fitted,
        "train_score": float(fitted.score(X_train, y_train)),
        "test_score": float(fitted.score(X_test, y_test)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_f1_macro": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "cv_mean": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
        "train_test_gap": float(fitted.score(X_train, y_train) - fitted.score(X_test, y_test)),
        "classification_report": classification_report(
            y_test, test_pred, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, test_pred),
        "test_predictions": test_pred,
    }


def run_grid_search(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Dict[str, Iterable],
    cv: int = 5,
    scoring: str = "f1_macro",
    return_train_score: bool = True,
    n_jobs: int = -1,
) -> Tuple[GridSearchCV, Dict[str, Any]]:
    """
    Execute GridSearchCV on the training set only.

    The grid + scoring are chosen by the caller; this helper just
    wires them through with the cross-validation discipline the
    lesson insists on (return_train_score so the CV-vs-train gap is
    inspectable, n_jobs=-1 to parallelise).

    Returns (grid, results_dict) where results_dict has the
    pre-extracted fields the assignment requires: best_params,
    best_score (CV mean at the optimum), best_std (CV std at the
    optimum, from cv_results_), and the full cv_results_ dict.
    """
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        return_train_score=return_train_score,
        n_jobs=n_jobs,
    )
    grid.fit(X_train, y_train)

    best_idx = int(np.argmax(grid.cv_results_["mean_test_score"]))
    best_std = float(grid.cv_results_["std_test_score"][best_idx])
    n_combinations = len(grid.cv_results_["mean_test_score"])

    return grid, {
        "best_params": dict(grid.best_params_),
        "best_score": float(grid.best_score_),
        "best_std": best_std,
        "n_combinations": n_combinations,
        "n_fits": n_combinations * cv,
        "cv": cv,
        "scoring": scoring,
        "cv_results_": grid.cv_results_,
    }


def compare_baseline_to_tuned(
    baseline_eval: Dict[str, Any],
    tuned_eval: Dict[str, Any],
) -> pd.DataFrame:
    """Render baseline vs tuned metrics as a tidy DataFrame."""
    return pd.DataFrame(
        [
            {
                "Model": label,
                "Train": round(ev["train_score"], 4),
                "Test": round(ev["test_score"], 4),
                "Train-test gap": round(ev["train_test_gap"], 4),
                "Test macro-F1": round(ev["test_f1_macro"], 4),
                "CV mean": round(ev["cv_mean"], 4),
                "CV std": round(ev["cv_std"], 4),
            }
            for label, ev in [
                ("Baseline (untuned)", baseline_eval),
                ("Tuned (GridSearchCV best)", tuned_eval),
            ]
        ]
    )


def cv_results_to_dataframe(
    results: Dict[str, Any],
    param_names: List[str],
) -> pd.DataFrame:
    """
    Pull the relevant columns out of the raw `cv_results_` dict and
    return a tidy, plot-ready DataFrame. `param_names` should match
    the keys of the grid (e.g. ['clf__C', 'clf__penalty']).
    """
    cvr = results["cv_results_"]
    base_cols = {f"param_{p}": cvr[f"param_{p}"] for p in param_names}
    other_cols = {
        "mean_train_score": cvr["mean_train_score"],
        "mean_test_score": cvr["mean_test_score"],
        "std_test_score": cvr["std_test_score"],
        "rank_test_score": cvr["rank_test_score"],
    }
    df = pd.DataFrame({**base_cols, **other_cols})
    return df.sort_values("rank_test_score").reset_index(drop=True)


def coarse_to_fine_strategy(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    coarse_grid: Dict[str, Iterable],
    fine_grid_fn,
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Dict[str, Any]:
    """
    Demonstrate the coarse-to-fine tuning strategy from the lesson.

    Step 1: run a coarse grid to identify the promising region.
    Step 2: caller-provided `fine_grid_fn` takes the coarse winner and
            returns a finer grid around it.
    Step 3: run the fine grid.

    Both phases run on training data only. We report the total fits
    and what each phase contributed.
    """
    coarse_grid_obj, coarse_results = run_grid_search(
        pipeline, X_train, y_train, coarse_grid, cv=cv, scoring=scoring
    )
    fine_grid = fine_grid_fn(coarse_results["best_params"])
    fine_grid_obj, fine_results = run_grid_search(
        pipeline, X_train, y_train, fine_grid, cv=cv, scoring=scoring
    )

    return {
        "coarse": {
            "grid_definition": coarse_grid,
            "grid_search": coarse_grid_obj,
            "results": coarse_results,
        },
        "fine": {
            "grid_definition": fine_grid,
            "grid_search": fine_grid_obj,
            "results": fine_results,
        },
        "total_fits": coarse_results["n_fits"] + fine_results["n_fits"],
        "exhaustive_equivalent_fits": None,  # populate at the call site
    }
