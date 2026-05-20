"""
Scikit-Learn Pipeline Workflow Module

This module provides helpers for the lesson's central claim: that
preprocessing inside a Pipeline is the only way to get an honest
cross-validation score and a deployable artifact, and that
preprocessing outside the Pipeline silently inflates CV metrics.

The module's organising principle is the lesson's correctness
guarantee:

    1. Train/test split happens BEFORE any preprocessing is fit.
    2. All preprocessing (imputation, scaling, encoding) lives INSIDE
       a Pipeline so that every CV fold re-fits it on that fold's
       training portion only.
    3. ColumnTransformer is used for mixed feature types with explicit
       column lists (`remainder='drop'`).
    4. `OneHotEncoder(handle_unknown='ignore')` so unseen categories
       at prediction time become an all-zero row, not a runtime crash.
    5. The fitted pipeline is a single deployable artifact — preprocessing
       + model, saved together with joblib.

The module is self-contained: it does not import from any of the
other in-flight modules (`knn_model`, `bias_variance_analysis`,
`decision_tree`, `feature_importance_analysis`, `gridsearch_workflow`,
`randomized_search_workflow`), so the corresponding PR can land
independently of #29 / #30 / #31 / #32 / #33 / #34.

Typical usage:

    from src.pipeline_workflow import (
        build_full_pipeline, inject_missing_values,
        evaluate_pipeline, compare_leaked_vs_pipeline,
        save_pipeline_artifact, load_pipeline_artifact,
    )

    X_train_aug, X_test_aug = inject_missing_values(X_train, X_test)
    pipeline = build_full_pipeline(num_cols, cat_cols)
    results = evaluate_pipeline(pipeline, X_train_aug, X_test_aug,
                                y_train, y_test)
    save_pipeline_artifact(results['fitted'], '/tmp/gradelens.pkl')
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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


def build_full_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    estimator: Any = None,
    num_imputer_strategy: str = "median",
    cat_imputer_strategy: str = "most_frequent",
    random_state: int = 42,
) -> Pipeline:
    """
    Build the production-grade nested pipeline from the lesson:

        ColumnTransformer
            ├── numerical sub-Pipeline:
            │       SimpleImputer(strategy=median) → StandardScaler
            └── categorical sub-Pipeline:
                    SimpleImputer(strategy=most_frequent) → OneHotEncoder

        → estimator (default: LogisticRegression)

    The estimator step is named `'clf'` so GridSearchCV can address
    its hyperparameters via `clf__*`. Sub-pipeline steps are named
    `imputer` / `scaler` / `encoder` so the imputer strategy itself
    can be tuned via `preprocessor__num__imputer__strategy`.

    Notes:
        - Logistic Regression is the default because it benefits from
          scaling (which makes the leakage demonstration visible).
          For Random Forest, the `StandardScaler` is technically
          unnecessary but the imputer + encoder are still essential
          for missing values + categoricals.
        - `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
          so unseen production categories produce all-zero rows
          instead of crashing.
        - `remainder='drop'` because being explicit about which
          columns are processed prevents accidental leakage of IDs
          or timestamps.
    """
    if estimator is None:
        estimator = LogisticRegression(
            max_iter=1000, random_state=random_state
        )

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=num_imputer_strategy)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=cat_imputer_strategy)),
            ("encoder",
             OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numerical_cols),
            ("cat", cat_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", estimator),
        ]
    )


def inject_missing_values(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    missing_rate: float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop a random ~`missing_rate` fraction of cells in each column
    (numerical and categorical) so the SimpleImputer in the pipeline
    has something honest to do.

    GradeLens has no naturally missing values, but the lesson is
    explicit about imputation as a key pipeline step. Injecting
    missingness lets us demonstrate the nested ColumnTransformer with
    SimpleImputer correctly, including the leakage mechanism (an
    imputer fit on the full training set sees validation-fold
    statistics for free).

    Independent missingness is applied to train and test
    separately — the test missing pattern is drawn from a *different*
    seed so the imputer fitted on train cannot trivially memorise
    test missingness positions.
    """
    rng_train = np.random.default_rng(seed)
    rng_test = np.random.default_rng(seed + 1)

    X_train_aug = X_train.copy()
    X_test_aug = X_test.copy()

    for col in X_train_aug.columns:
        train_mask = rng_train.random(len(X_train_aug)) < missing_rate
        test_mask = rng_test.random(len(X_test_aug)) < missing_rate
        X_train_aug.loc[train_mask, col] = np.nan
        X_test_aug.loc[test_mask, col] = np.nan

    return X_train_aug, X_test_aug


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "f1_macro",
    already_fitted: bool = False,
) -> Dict[str, Any]:
    """
    Fit (if needed) the pipeline and return train, test, and
    cross-validation metrics. CV runs on the training set only.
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
        "cv_scoring": scoring,
        "train_test_gap": train_score - test_score,
        "classification_report": classification_report(
            y_test, test_pred, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, test_pred),
    }


def compare_leaked_vs_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numerical_cols: List[str],
    categorical_cols: List[str],
    cv: int = 5,
    scoring: str = "f1_macro",
    n_seeds: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Empirically demonstrate the lesson's central claim: that fitting
    preprocessing outside the Pipeline produces an inflated CV score
    compared with the leakage-safe pipeline-internal approach.

    Method:
        We compute CV macro-F1 two ways, averaged over `n_seeds`
        different CV splits (to reduce noise so the inflation gap
        is visible):

        - LEAKED: fit `SimpleImputer` and `StandardScaler` on the
          FULL `X_train` once, then run `cross_val_score` on the
          model alone over the pre-transformed array. The
          preprocessing has already seen the validation fold's data,
          so its statistics include validation-fold influence.

        - PIPELINE: identical preprocessing wrapped inside a Pipeline.
          `cross_val_score` refits the imputer/scaler on each fold's
          training portion only.

        Same data, same splits, same estimator — only the leakage
        boundary differs.

    Returns dict with both CV mean / std and the per-seed score lists
    so the gap can be plotted.
    """
    from sklearn.model_selection import StratifiedKFold

    leaked_scores: List[float] = []
    pipeline_scores: List[float] = []

    for seed in range(n_seeds):
        # Same fold splits for both approaches at each seed
        cv_obj = StratifiedKFold(n_splits=cv, shuffle=True,
                                 random_state=random_state + seed)

        # --- LEAKED preprocessing ---
        # Step 1: separately impute + scale numericals (fit on FULL X_train)
        num_imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_num = num_imputer.fit_transform(X_train[numerical_cols])
        X_num_scaled = scaler.fit_transform(X_num)
        # Step 2: separately impute + one-hot categoricals (fit on FULL X_train)
        cat_imputer = SimpleImputer(strategy="most_frequent")
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_cat = cat_imputer.fit_transform(X_train[categorical_cols])
        X_cat_enc = ohe.fit_transform(X_cat)
        # Step 3: stack
        X_train_leaked = np.hstack([X_num_scaled, X_cat_enc])
        # Step 4: CV on the model alone — preprocessing has already
        # seen validation-fold rows in steps 1-3
        leaked_fold_scores = cross_val_score(
            LogisticRegression(max_iter=1000,
                               random_state=random_state),
            X_train_leaked, y_train, cv=cv_obj, scoring=scoring,
            n_jobs=-1,
        )
        leaked_scores.append(float(np.mean(leaked_fold_scores)))

        # --- PIPELINE preprocessing (leak-safe) ---
        pipeline = build_full_pipeline(
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols,
            estimator=LogisticRegression(max_iter=1000,
                                         random_state=random_state),
        )
        pipeline_fold_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv_obj,
            scoring=scoring, n_jobs=-1,
        )
        pipeline_scores.append(float(np.mean(pipeline_fold_scores)))

    leaked_arr = np.array(leaked_scores)
    pipeline_arr = np.array(pipeline_scores)
    inflation = leaked_arr - pipeline_arr

    return {
        "leaked_mean": float(leaked_arr.mean()),
        "leaked_std": float(leaked_arr.std()),
        "pipeline_mean": float(pipeline_arr.mean()),
        "pipeline_std": float(pipeline_arr.std()),
        "inflation_mean": float(inflation.mean()),
        "inflation_per_seed": inflation.tolist(),
        "leaked_per_seed": leaked_arr.tolist(),
        "pipeline_per_seed": pipeline_arr.tolist(),
        "n_seeds": n_seeds,
        "cv": cv,
        "scoring": scoring,
    }


def save_pipeline_artifact(
    fitted_pipeline: Pipeline,
    path: str,
) -> str:
    """
    Save a fitted Pipeline (preprocessing + model) as a single
    deployment artifact. Returns the path written.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(fitted_pipeline, path)
    return path


def load_pipeline_artifact(path: str) -> Pipeline:
    """Reload a saved Pipeline from disk."""
    return joblib.load(path)


def majority_class_accuracy(
    y_train: pd.Series, y_test: pd.Series, random_state: int = 42
) -> float:
    """Quick majority-class baseline accuracy for context."""
    dummy = DummyClassifier(strategy="most_frequent",
                            random_state=random_state)
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    return float(dummy.score(np.zeros((len(y_test), 1)), y_test))


def grid_search_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Dict[str, Iterable],
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Tuple[GridSearchCV, Dict[str, Any]]:
    """
    GridSearchCV on a full pipeline. Cross-validation runs strictly on
    the training set; the pipeline takes care of refitting
    preprocessing on each fold's training portion. The double-
    underscore parameter names in the grid let us tune the imputer
    strategy AND the model's hyperparameters in one search.
    """
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_idx = int(np.argmax(grid.cv_results_["mean_test_score"]))
    best_std = float(grid.cv_results_["std_test_score"][best_idx])

    return grid, {
        "best_params": dict(grid.best_params_),
        "best_score": float(grid.best_score_),
        "best_std": best_std,
        "n_combinations": len(grid.cv_results_["mean_test_score"]),
        "cv_results_": grid.cv_results_,
    }
