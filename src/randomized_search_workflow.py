"""
RandomizedSearchCV Workflow Module

This module provides reusable helpers for disciplined hyperparameter
tuning via `RandomizedSearchCV` on the GradeLens project. The patterns
it encodes are the ones the lesson is most insistent about:

    1. Preprocessing belongs INSIDE the Pipeline. The lesson is
       explicit that scaling/encoding outside the Pipeline silently
       contaminates every CV fold's preprocessing.
    2. `random_state` is set so the run is reproducible — without it,
       every execution samples different configurations and the
       reported best score is not trustworthy.
    3. Distribution choices follow the lesson: `randint` for integer
       hyperparameters, `loguniform` for anything that spans orders of
       magnitude (regularisation, learning rates), `uniform` for
       bounded fractions, and lists for categorical choices.
    4. `return_train_score=True` so the train-CV gap stays inspectable.
    5. Test set is never seen during tuning — `RandomizedSearchCV`'s
       internal CV operates strictly on the training data.

The module is self-contained — it does not import from any of the
other in-flight modules (`knn_model`, `bias_variance_analysis`,
`decision_tree`, `feature_importance_analysis`, `gridsearch_workflow`),
so the corresponding PR can be reviewed and merged independently.

Typical usage:

    from src.randomized_search_workflow import (
        build_rf_pipeline,
        evaluate_pipeline,
        run_randomized_search,
        n_iter_plateau_analysis,
        compare_search_methods,
        coarse_to_fine_random_then_grid,
    )

    pipeline = build_rf_pipeline(num_cols, cat_cols)
    baseline = evaluate_pipeline(pipeline, X_train, X_test, y_train, y_test)

    rs, results = run_randomized_search(
        pipeline, X_train, y_train,
        param_distributions=DEFAULT_RF_DISTRIBUTIONS,
        n_iter=50,
        scoring='f1_macro',
    )
    tuned = evaluate_pipeline(rs.best_estimator_, X_train, X_test,
                              y_train, y_test, already_fitted=True)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Default distributions used by the notebook. Each one demonstrates a
# different distribution type from the lesson.
DEFAULT_RF_DISTRIBUTIONS = {
    "clf__n_estimators": randint(50, 500),        # randint — uniform over integers
    "clf__max_depth": randint(2, 30),             # randint
    "clf__min_samples_split": randint(2, 20),     # randint
    "clf__min_samples_leaf": randint(1, 15),      # randint
    "clf__max_features": ["sqrt", "log2", None],  # list — categorical choices
    "clf__max_samples": uniform(0.5, 0.5),        # uniform — fraction in [0.5, 1.0]
}


def build_rf_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: Optional[str] = "sqrt",
    bootstrap: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """
    Build a leakage-safe Random Forest pipeline.

    The categorical Department is one-hot encoded inside a
    `ColumnTransformer`; numerical features are passed through
    (Random Forests don't need scaling). The classifier step is
    named `'clf'` so RandomizedSearchCV can address its
    hyperparameters as `clf__n_estimators`, `clf__max_depth`, etc.

    Notes:
        - `bootstrap=True` is the default so `max_samples` is a
          legal hyperparameter to sweep.
        - `n_jobs` on the classifier is set inside the search
          call instead, so the search itself controls parallelism.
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
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    bootstrap=bootstrap,
                    random_state=random_state,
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
    Compute train + test + CV summary for a pipeline.

    The test set is touched exactly once. CV always uses a freshly
    cloned, unfitted estimator on training data only.
    """
    fitted = pipeline if already_fitted else clone(pipeline).fit(X_train, y_train)
    test_pred = fitted.predict(X_test)
    cv_scores = cross_val_score(
        clone(pipeline) if already_fitted else clone(pipeline),
        X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1,
    )
    train_score = float(fitted.score(X_train, y_train))
    test_score = float(fitted.score(X_test, y_test))
    return {
        "fitted": fitted,
        "train_score": train_score,
        "test_score": test_score,
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_f1_macro": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "cv_mean": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
        "train_test_gap": train_score - test_score,
        "classification_report": classification_report(
            y_test, test_pred, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, test_pred),
    }


def run_randomized_search(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_distributions: Dict[str, Any],
    n_iter: int = 50,
    cv: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[RandomizedSearchCV, Dict[str, Any]]:
    """
    Execute RandomizedSearchCV on the training set only.

    Returns (search_object, results_dict) where results_dict has:
        - best_params, best_score, best_std (CV std at the best config)
        - n_iter, n_fits, cv, scoring
        - elapsed_seconds
        - cv_results_  (the full raw dict)
    """
    rs = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
        return_train_score=True,
        n_jobs=n_jobs,
    )
    t0 = time.time()
    rs.fit(X_train, y_train)
    elapsed = time.time() - t0

    best_idx = int(np.argmax(rs.cv_results_["mean_test_score"]))
    best_std = float(rs.cv_results_["std_test_score"][best_idx])

    return rs, {
        "best_params": dict(rs.best_params_),
        "best_score": float(rs.best_score_),
        "best_std": best_std,
        "n_iter": n_iter,
        "n_fits": n_iter * cv,
        "cv": cv,
        "scoring": scoring,
        "random_state": random_state,
        "elapsed_seconds": elapsed,
        "cv_results_": rs.cv_results_,
    }


def n_iter_plateau_analysis(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_distributions: Dict[str, Any],
    n_iter_values: Iterable[int] = (10, 25, 50, 75, 100),
    cv: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Re-run RandomizedSearchCV at each value of `n_iter` and capture
    the best CV score and elapsed time. Returned as a tidy DataFrame
    so a "score vs n_iter" plateau curve is one matplotlib call away.

    The same `random_state` is used in every call so the smaller runs
    are strict subsets of the larger runs (RandomizedSearchCV with a
    fixed seed samples in a deterministic order).
    """
    rows = []
    for n in n_iter_values:
        _, results = run_randomized_search(
            pipeline=pipeline,
            X_train=X_train, y_train=y_train,
            param_distributions=param_distributions,
            n_iter=int(n),
            cv=cv,
            scoring=scoring,
            random_state=random_state,
        )
        rows.append({
            "n_iter": int(n),
            "best_score": results["best_score"],
            "best_std": results["best_std"],
            "elapsed_seconds": results["elapsed_seconds"],
        })
    return pd.DataFrame(rows)


def head_to_head_grid_vs_random(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    grid_params: Dict[str, List],
    random_params: Dict[str, Any],
    n_iter: int,
    cv: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Run GridSearchCV and RandomizedSearchCV on overlapping search
    spaces and report the head-to-head: number of fits, elapsed time,
    best CV score. Lets us demonstrate the lesson's efficiency claim
    on our own data instead of just stating it.

    Note: the two searches DO NOT need to be over identical spaces.
    The lesson's point is that random search with `n_iter` ~50
    typically finds a config within a few percent of an exhaustive
    grid that may have hundreds or thousands of cells. This helper
    measures both runs and returns a comparison DataFrame.
    """
    t0 = time.time()
    gs = GridSearchCV(
        estimator=pipeline, param_grid=grid_params, cv=cv,
        scoring=scoring, return_train_score=True, n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    gs_elapsed = time.time() - t0
    gs_n_combinations = len(gs.cv_results_["mean_test_score"])

    rs, rs_results = run_randomized_search(
        pipeline=pipeline,
        X_train=X_train, y_train=y_train,
        param_distributions=random_params,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
    )

    return {
        "grid": {
            "n_combinations": gs_n_combinations,
            "n_fits": gs_n_combinations * cv,
            "elapsed_seconds": gs_elapsed,
            "best_params": dict(gs.best_params_),
            "best_score": float(gs.best_score_),
        },
        "random": rs_results,
        "comparison": pd.DataFrame([
            {
                "Method": "GridSearchCV",
                "Configs evaluated": gs_n_combinations,
                "Model fits": gs_n_combinations * cv,
                "Elapsed (s)": round(gs_elapsed, 2),
                "Best CV score": round(float(gs.best_score_), 4),
            },
            {
                "Method": f"RandomizedSearchCV (n_iter={n_iter})",
                "Configs evaluated": n_iter,
                "Model fits": n_iter * cv,
                "Elapsed (s)": round(rs_results["elapsed_seconds"], 2),
                "Best CV score": round(rs_results["best_score"], 4),
            },
        ]),
    }


def coarse_to_fine_random_then_grid(
    pipeline_factory: Callable[[], Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_distributions: Dict[str, Any],
    fine_grid_fn: Callable[[Dict[str, Any]], Dict[str, List]],
    n_iter: int = 50,
    cv: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    The hybrid strategy from the lesson:

    1. **Broad**: RandomizedSearchCV over wide distributions
       (`n_iter` random samples)
    2. **Narrow**: GridSearchCV over a narrow grid built by
       `fine_grid_fn` around the coarse winner

    Returns both phases' results plus the total fit count so the
    efficiency claim is quantified.
    """
    rs, rs_results = run_randomized_search(
        pipeline=pipeline_factory(),
        X_train=X_train, y_train=y_train,
        param_distributions=random_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
    )
    fine_grid = fine_grid_fn(rs_results["best_params"])
    t0 = time.time()
    gs = GridSearchCV(
        estimator=pipeline_factory(),
        param_grid=fine_grid,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    gs_elapsed = time.time() - t0
    gs_n_combinations = len(gs.cv_results_["mean_test_score"])

    return {
        "phase_1_random": {
            "search": rs,
            "results": rs_results,
        },
        "phase_2_grid": {
            "search": gs,
            "n_combinations": gs_n_combinations,
            "n_fits": gs_n_combinations * cv,
            "elapsed_seconds": gs_elapsed,
            "best_params": dict(gs.best_params_),
            "best_score": float(gs.best_score_),
            "grid_definition": fine_grid,
        },
        "total_fits": rs_results["n_fits"] + gs_n_combinations * cv,
    }


def compare_baseline_tuned(
    baseline_eval: Dict[str, Any],
    tuned_eval: Dict[str, Any],
    baseline_label: str = "Baseline (default RF)",
    tuned_label: str = "Tuned (RandomizedSearchCV)",
) -> pd.DataFrame:
    """Render the baseline-vs-tuned comparison table."""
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
            for label, ev in [(baseline_label, baseline_eval),
                              (tuned_label, tuned_eval)]
        ]
    )


def cv_results_to_dataframe(
    results: Dict[str, Any],
    param_names: List[str],
) -> pd.DataFrame:
    """Pull the relevant columns out of `cv_results_` for plotting."""
    cvr = results["cv_results_"]
    return pd.DataFrame({
        **{f"param_{p}": cvr[f"param_{p}"] for p in param_names},
        "mean_train_score": cvr["mean_train_score"],
        "mean_test_score": cvr["mean_test_score"],
        "std_test_score": cvr["std_test_score"],
        "rank_test_score": cvr["rank_test_score"],
    }).sort_values("rank_test_score").reset_index(drop=True)
