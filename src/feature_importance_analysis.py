"""
Feature Importance Analysis Module

This module provides reusable helpers for interpreting feature
importance from tree-based models. It is intentionally self-contained —
it does NOT import from `src/decision_tree.py`, `src/knn_model.py`, or
`src/bias_variance_analysis.py`, so the corresponding PR can be reviewed
and merged independently of #29 / #30 / #31.

Key Principles:
    1. MDI (impurity-based) importance is fast but biased — it favours
       high-cardinality features and underweights correlated features.
       It is a starting point, not a verdict.
    2. Permutation importance is computed on HELD-OUT data
       (test set, never training data) so it measures the model's
       reliance on the feature for GENERALISATION, not memorisation.
    3. MDI and permutation should agree on stable rankings. Disagreements
       are signals to investigate — usually correlation or
       high-cardinality bias.
    4. Causation ≠ importance. Importance tells you what the model used,
       not what's causally important in the world.

Typical usage:

    from src.feature_importance_analysis import (
        build_rf_pipeline, tune_rf, mdi_importances,
        permutation_importances, compare_importances,
        feature_removal_experiment, add_synthetic_id_column,
    )

    pipeline = build_rf_pipeline(...)
    best_pipeline, results = tune_rf(pipeline, X_train, y_train)
    mdi = mdi_importances(best_pipeline)
    perm = permutation_importances(best_pipeline, X_test, y_test)
    comparison = compare_importances(mdi, perm)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_rf_pipeline(
    numerical_cols: List[str],
    categorical_cols: List[str],
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    random_state: int = 42,
    class_weight: Optional[str] = None,
) -> Pipeline:
    """
    Build a leakage-safe Random Forest pipeline.

    Random Forests don't need scaling (trees split on rank order), but
    the categorical Department still has to be one-hot encoded. We wrap
    both steps in a Pipeline so the encoder fits on training data only.

    Notes:
        - The classifier step is named `'clf'` so GridSearchCV can
          address its hyperparameters as `clf__n_estimators` etc.
        - Random Forests are the recommended estimator for interpreting
          feature importance — averaging across trees stabilises the
          ranking that a single tree's greedy splits would render noisy.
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
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    class_weight=class_weight,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def tune_rf(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators_values: Iterable = (100, 200, 400),
    max_depth_values: Iterable = (4, 6, 8, None),
    min_samples_leaf_values: Iterable = (1, 2, 5),
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Tuple[Pipeline, Dict]:
    """
    Joint grid search over n_estimators × max_depth × min_samples_leaf.

    Cross-validation runs on the TRAINING set only. The grid is kept
    deliberately small (36 cells) because feature importance
    interpretation is the goal here, not exhaustive hyperparameter
    optimisation — a well-tuned-enough model is sufficient and lets us
    focus reviewer attention on the importance analysis.
    """
    param_grid = {
        "clf__n_estimators": list(n_estimators_values),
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
        "scoring": scoring,
        "cv": cv,
    }


def evaluate_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "accuracy",
) -> Dict:
    """
    Train + test + CV summary for a tree-based pipeline. Required by
    the assignment's "model must generalise before interpreting
    importance" rule.
    """
    fitted = clone(model)
    fitted.fit(X_train, y_train)
    test_pred = fitted.predict(X_test)
    cv_scores = cross_val_score(
        clone(model), X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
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
    }


def mdi_importances(fitted_pipeline: Pipeline) -> pd.DataFrame:
    """
    Pull mean decrease in impurity (MDI / Gini importance) out of the
    fitted pipeline and pair each value with its post-encoding column
    name. Returns a tidy DataFrame sorted descending.

    MDI is normalised to sum to 1.0 across all features.
    """
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    classifier = fitted_pipeline.named_steps["clf"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    df = pd.DataFrame({"feature": feature_names, "mdi": importances})
    return df.sort_values("mdi", ascending=False).reset_index(drop=True)


def permutation_importances(
    fitted_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: str = "accuracy",
) -> pd.DataFrame:
    """
    Compute permutation importance ON THE TEST SET (never the training
    set — see the assignment's leakage rule).

    Returns a DataFrame with columns: feature, permutation, permutation_std.
    Note the column names use the ORIGINAL feature names — permutation
    importance shuffles raw input columns, so it does not split a
    categorical into its one-hot indicators the way MDI does.
    """
    result = permutation_importance(
        fitted_pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "permutation": result.importances_mean,
                "permutation_std": result.importances_std,
            }
        )
        .sort_values("permutation", ascending=False)
        .reset_index(drop=True)
    )


def aggregate_mdi_by_original_feature(
    mdi_df: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
) -> pd.DataFrame:
    """
    Roll up the post-encoding MDI scores (which split a categorical into
    its one-hot indicators) back to the original feature names so the
    table is directly comparable to the permutation table.
    """
    rows = []
    for col in numerical_cols:
        match = mdi_df[mdi_df["feature"] == f"num__{col}"]
        rows.append(
            {"feature": col, "mdi": float(match["mdi"].iloc[0]) if len(match) else 0.0}
        )
    for col in categorical_cols:
        match = mdi_df[mdi_df["feature"].str.startswith(f"cat__{col}_")]
        rows.append(
            {"feature": col, "mdi": float(match["mdi"].sum())}
        )
    return (
        pd.DataFrame(rows)
        .sort_values("mdi", ascending=False)
        .reset_index(drop=True)
    )


def compare_importances(
    mdi_by_original: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Side-by-side MDI vs permutation comparison with ranks and a
    disagreement column. The ranks make it easy to spot features that
    one method considers important and the other does not.
    """
    merged = (
        mdi_by_original.rename(columns={"mdi": "MDI"})
        .merge(perm_df, on="feature", how="outer")
        .fillna(0.0)
    )
    merged["MDI_rank"] = merged["MDI"].rank(ascending=False, method="min").astype(int)
    merged["perm_rank"] = (
        merged["permutation"].rank(ascending=False, method="min").astype(int)
    )
    merged["rank_diff"] = merged["MDI_rank"] - merged["perm_rank"]
    return merged.sort_values("MDI", ascending=False).reset_index(drop=True)


def feature_removal_experiment(
    pipeline_factory,
    feature_to_remove: str,
    numerical_cols: List[str],
    categorical_cols: List[str],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
    scoring: str = "accuracy",
) -> Dict:
    """
    Retrain the pipeline without `feature_to_remove` and report the
    change in test accuracy and CV mean. Used to validate whether a
    "low-importance" feature is actually safe to drop.

    Args:
        pipeline_factory: Callable that takes (numerical_cols,
            categorical_cols) and returns a pipeline. Lets us reuse the
            same hyperparameters as the original model.
        feature_to_remove: Original feature name (will be removed from
            whichever list it appears in).

    Returns: dict with before/after metrics and the deltas.
    """
    remaining_numerical = [c for c in numerical_cols if c != feature_to_remove]
    remaining_categorical = [c for c in categorical_cols if c != feature_to_remove]

    if (
        len(remaining_numerical) + len(remaining_categorical)
        == len(numerical_cols) + len(categorical_cols)
    ):
        raise ValueError(
            f"Feature {feature_to_remove!r} not found in numerical_cols "
            f"or categorical_cols."
        )

    pipeline_with = pipeline_factory(numerical_cols, categorical_cols)
    pipeline_without = pipeline_factory(remaining_numerical, remaining_categorical)

    with_eval = evaluate_model(
        pipeline_with, X_train, X_test, y_train, y_test, cv=cv, scoring=scoring
    )
    without_eval = evaluate_model(
        pipeline_without,
        X_train[remaining_numerical + remaining_categorical],
        X_test[remaining_numerical + remaining_categorical],
        y_train,
        y_test,
        cv=cv,
        scoring=scoring,
    )

    return {
        "feature_removed": feature_to_remove,
        "with_feature": with_eval,
        "without_feature": without_eval,
        "delta_test_score": without_eval["test_score"] - with_eval["test_score"],
        "delta_cv_mean": without_eval["cv_mean"] - with_eval["cv_mean"],
    }


def add_synthetic_high_cardinality_feature(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    seed: int = 42,
    feature_name: str = "noise_id",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add a synthetic high-cardinality NUMERIC feature with no real
    relationship to the target.

    This deliberately demonstrates the high-cardinality MDI bias the
    assignment is about. GradeLens already excludes the real StudentID,
    so we inject a pure-noise feature with as many unique values as
    training rows. Pure tree-based MDI will assign it non-trivial
    importance because more unique values create more candidate splits,
    one of which is bound to fit the training noise by chance.

    Permutation importance on the held-out test set will (correctly)
    flag it as ~0 because the feature carries no generalising signal.

    Returns copies of X_train and X_test with the new column appended.
    """
    rng = np.random.default_rng(seed)
    train_size = len(X_train)
    test_size = len(X_test)

    X_train_aug = X_train.copy()
    X_test_aug = X_test.copy()

    # Use the same statistical distribution train/test so the new
    # feature isn't trivially distinguishable; the lack of any
    # generalising relationship to y is what makes it noise.
    X_train_aug[feature_name] = rng.integers(0, train_size * 4, size=train_size)
    X_test_aug[feature_name] = rng.integers(0, train_size * 4, size=test_size)

    return X_train_aug, X_test_aug
