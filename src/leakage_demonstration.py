"""
Data Leakage Demonstration Module

This module's purpose is to make data leakage VISIBLE on the GradeLens
dataset by running the same evaluation in both leaky and pipeline-safe
versions side-by-side. Where PR #35 (`pipeline_workflow.py`) focused on
the *structural* correctness of pipelines, this module focuses on the
*empirical* demonstration of the leakage mechanism.

We exercise four scenarios drawn directly from the lesson:

    1. **Target encoding before split** — replaces a categorical
       feature with the mean of `y` per category, computed on the
       full dataset. The target is directly injected into a feature
       that the test set will then see encoded with its own labels.
    2. **Feature selection (SelectKBest) before split** — picks the
       k features most correlated with the target. If the target
       includes test rows, the selection is implicitly tuned to test
       labels.
    3. **Scaling before split** — the classic StandardScaler-on-full-
       dataset leak. On clean datasets the inflation is small but
       directionally consistent.
    4. **Type-1 target leakage (post-event feature)** — a feature
       constructed *after* the outcome event that encodes the
       outcome itself. In training the model gets ~100% accuracy.
       At deployment the feature won't exist and the model collapses.

Each scenario has both a `..._leaked()` function (does the wrong
thing) and a `..._safe()` function (wraps the same logic inside a
Pipeline). The notebook compares them on identical data.

The module is self-contained — it does not import from any of the
other in-flight modules (`knn_model`, `bias_variance_analysis`,
`decision_tree`, `feature_importance_analysis`, `gridsearch_workflow`,
`randomized_search_workflow`, `pipeline_workflow`), so the PR can
land independently of #29 / #30 / #31 / #32 / #33 / #34 / #35.

Typical usage:

    from src.leakage_demonstration import (
        run_target_encoding_scenario,
        run_feature_selection_scenario,
        run_scaling_scenario,
        run_post_event_target_leak_scenario,
        collect_scenarios,
    )

    results = collect_scenarios(X_train, X_test, y_train, y_test, ...)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ScenarioResult:
    """One leakage scenario's full result set."""

    scenario: str
    description: str
    leaked: Dict[str, float]
    safe: Dict[str, float]
    inflation: Dict[str, float]


class TargetEncoder(BaseEstimator, TransformerMixin):
    """
    Small sklearn-compatible target encoder used by the leakage scenarios.

    For each categorical column, replaces every category with the mean
    of the *numerically-encoded* target across the training rows that
    have that category. The target is mapped to ordinal codes 0/1/2 in
    sorted order before averaging — so for the GradeLens 3-class
    target the per-category encoded value is a real number in [0, 2].

    Unknown categories at transform time fall back to the global mean
    of the encoded target — the same fallback strategy that
    `category_encoders.TargetEncoder` uses.

    Built from scratch instead of depending on `category_encoders`
    because that package's sklearn compatibility shim breaks on the
    sklearn version pinned for this project.
    """

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        y = pd.Series(y).reset_index(drop=True)
        cats = sorted(y.unique())
        self.class_to_code_ = {c: i for i, c in enumerate(cats)}
        y_codes = y.map(self.class_to_code_).astype(float)
        self.global_mean_ = float(y_codes.mean())
        cols = self.cols if self.cols is not None else list(X.columns)
        self.maps_ = {}
        for col in cols:
            grouped = (
                X.assign(_y_=y_codes.values)
                .groupby(col)["_y_"]
                .mean()
                .to_dict()
            )
            self.maps_[col] = grouped
        self.fit_columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col, mapping in self.maps_.items():
            X[col] = (
                X[col].map(mapping).fillna(self.global_mean_).astype(float)
            )
        return X

    def fit_transform(self, X, y, **fit_params):
        return self.fit(X, y).transform(X)


def _metrics(
    model_or_pipeline,
    X_train,
    X_test,
    y_train,
    y_test,
    cv_obj,
    scoring: str = "f1_macro",
) -> Dict[str, float]:
    """
    Standard train / CV / test summary for one configuration.

    Notes:
        - `model_or_pipeline` is fitted on `(X_train, y_train)` for the
          train + test scores, then a fresh clone is used for CV.
        - `cv_obj` is passed in so leaked and safe runs use exactly
          the same splits.
    """
    fitted = clone(model_or_pipeline).fit(X_train, y_train)
    train_score = float(fitted.score(X_train, y_train))
    test_score = float(fitted.score(X_test, y_test))
    test_pred = fitted.predict(X_test)
    test_f1 = float(f1_score(y_test, test_pred, average="macro",
                             zero_division=0))
    cv_scores = cross_val_score(
        clone(model_or_pipeline),
        X_train, y_train, cv=cv_obj, scoring=scoring, n_jobs=-1,
    )
    return {
        "train_score": train_score,
        "test_score": test_score,
        "test_f1_macro": test_f1,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "train_test_gap": train_score - test_score,
        "train_cv_gap": train_score - float(cv_scores.mean()),
        "cv_test_gap": float(cv_scores.mean()) - test_score,
    }


def run_target_encoding_scenario(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    categorical_cols: List[str],
    numerical_cols: List[str],
    cv: int = 5,
    random_state: int = 42,
) -> ScenarioResult:
    """
    Demonstrate target-encoding leakage.

    LEAKED: fit a TargetEncoder on the *full concatenated* (X_train + X_test)
    using *full y* (a deliberate test-set label leak), then split-aware
    score the model.

    SAFE: TargetEncoder inside a Pipeline that fits per fold.

    Target encoding is the highest-severity leakage scenario in the
    lesson — the target *directly* contaminates a feature.
    """
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True,
                             random_state=random_state)

    # --- LEAKED ---
    # Concatenate train+test to fit the target encoder on EVERYTHING,
    # then split apart again. This deliberately injects test labels
    # into the encoded categorical features.
    X_all = pd.concat([X_train_raw, X_test_raw], axis=0)
    y_all = pd.concat([y_train, y_test], axis=0)
    leaky_te = TargetEncoder(cols=categorical_cols)
    X_all_enc = leaky_te.fit_transform(X_all, y_all)
    X_train_leaked = X_all_enc.iloc[: len(X_train_raw)].copy()
    X_test_leaked = X_all_enc.iloc[len(X_train_raw):].copy()
    # Scale the numerical columns on the leaked encoded train set
    scaler_leaked = StandardScaler()
    X_train_leaked[numerical_cols] = scaler_leaked.fit_transform(
        X_train_leaked[numerical_cols]
    )
    X_test_leaked[numerical_cols] = scaler_leaked.transform(
        X_test_leaked[numerical_cols]
    )
    leaked_metrics = _metrics(
        LogisticRegression(max_iter=1000, random_state=random_state),
        X_train_leaked, X_test_leaked,
        y_train, y_test, cv_obj=cv_obj,
    )

    # --- SAFE: TargetEncoder + Scaler inside a Pipeline ---
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", TargetEncoder(cols=categorical_cols), categorical_cols),
        ],
        remainder="drop",
    )
    safe_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=random_state)),
        ]
    )
    safe_metrics = _metrics(
        safe_pipeline,
        X_train_raw, X_test_raw,
        y_train, y_test, cv_obj=cv_obj,
    )

    return ScenarioResult(
        scenario="Target encoding before split",
        description=(
            "TargetEncoder fitted on full dataset (incl. test labels) "
            "vs. inside Pipeline that refits per CV fold."
        ),
        leaked=leaked_metrics,
        safe=safe_metrics,
        inflation={
            "train": leaked_metrics["train_score"]
                     - safe_metrics["train_score"],
            "test": leaked_metrics["test_score"]
                    - safe_metrics["test_score"],
            "cv_mean": leaked_metrics["cv_mean"]
                       - safe_metrics["cv_mean"],
            "test_f1_macro": leaked_metrics["test_f1_macro"]
                             - safe_metrics["test_f1_macro"],
        },
    )


def run_feature_selection_scenario(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numerical_cols: List[str],
    categorical_cols: List[str],
    k: int = 5,
    cv: int = 5,
    random_state: int = 42,
) -> ScenarioResult:
    """
    Demonstrate SelectKBest leakage.

    LEAKED: SelectKBest fitted on FULL dataset (incl. test labels)
    via `f_classif`. The selected features are those most correlated
    with the *combined* train+test target — implicitly tuned to test
    labels.

    SAFE: SelectKBest inside the Pipeline.

    Note: GradeLens has only 4 numerical features; we deliberately add
    noise features so SelectKBest has a real choice to make. Without
    noise features the leak has no surface to express itself.
    """
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True,
                             random_state=random_state)

    # Add noise features so SelectKBest has a real choice
    rng = np.random.default_rng(random_state)
    n_noise = 8
    noise_cols = [f"noise_{i}" for i in range(n_noise)]
    X_train_with_noise = X_train_raw.copy()
    X_test_with_noise = X_test_raw.copy()
    for col in noise_cols:
        X_train_with_noise[col] = rng.standard_normal(len(X_train_raw))
        X_test_with_noise[col] = rng.standard_normal(len(X_test_raw))

    # One-hot encode categoricals first (both versions) so we have a
    # uniform numeric matrix
    def _encode(df, fit_categories):
        out = df.copy()
        for col in categorical_cols:
            for cat in fit_categories[col]:
                out[f"{col}__{cat}"] = (out[col] == cat).astype(int)
            out = out.drop(columns=[col])
        return out

    # Fit categories on full train+test together (a tiny extra leak
    # that's secondary to the SelectKBest leak; we include it because
    # encoding before split is what naive practitioners do)
    fit_cats = {
        col: sorted(
            pd.concat([X_train_with_noise[col], X_test_with_noise[col]])
              .unique()
        )
        for col in categorical_cols
    }
    X_train_enc = _encode(X_train_with_noise, fit_cats)
    X_test_enc = _encode(X_test_with_noise, fit_cats)

    # --- LEAKED: SelectKBest fitted on FULL X and FULL y ---
    X_all_enc = pd.concat([X_train_enc, X_test_enc], axis=0)
    y_all = pd.concat([y_train, y_test], axis=0)
    selector_leaked = SelectKBest(score_func=f_classif, k=k)
    selector_leaked.fit(X_all_enc, y_all)
    selected_cols = X_all_enc.columns[selector_leaked.get_support()]
    X_train_leaked = X_train_enc[selected_cols].copy()
    X_test_leaked = X_test_enc[selected_cols].copy()
    scaler_leaked = StandardScaler()
    X_train_leaked[:] = scaler_leaked.fit_transform(X_train_leaked)
    X_test_leaked[:] = scaler_leaked.transform(X_test_leaked)
    leaked_metrics = _metrics(
        LogisticRegression(max_iter=1000, random_state=random_state),
        X_train_leaked, X_test_leaked, y_train, y_test, cv_obj=cv_obj,
    )

    # --- SAFE: SelectKBest inside a Pipeline ---
    # Use already-encoded train (categories fit on train only)
    train_only_cats = {
        col: sorted(X_train_with_noise[col].unique())
        for col in categorical_cols
    }
    X_train_safe_enc = _encode(X_train_with_noise, train_only_cats)
    X_test_safe_enc = _encode(X_test_with_noise, train_only_cats)
    safe_pipeline = Pipeline(
        steps=[
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=random_state)),
        ]
    )
    safe_metrics = _metrics(
        safe_pipeline,
        X_train_safe_enc, X_test_safe_enc, y_train, y_test, cv_obj=cv_obj,
    )

    return ScenarioResult(
        scenario="SelectKBest before split",
        description=(
            f"SelectKBest(k={k}) fitted on full dataset vs. inside "
            f"Pipeline. {n_noise} noise features added to give the "
            "selector a real choice."
        ),
        leaked=leaked_metrics,
        safe=safe_metrics,
        inflation={
            "train": leaked_metrics["train_score"]
                     - safe_metrics["train_score"],
            "test": leaked_metrics["test_score"]
                    - safe_metrics["test_score"],
            "cv_mean": leaked_metrics["cv_mean"]
                       - safe_metrics["cv_mean"],
            "test_f1_macro": leaked_metrics["test_f1_macro"]
                             - safe_metrics["test_f1_macro"],
        },
    )


def run_scaling_scenario(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numerical_cols: List[str],
    categorical_cols: List[str],
    cv: int = 5,
    random_state: int = 42,
) -> ScenarioResult:
    """
    Demonstrate the classic StandardScaler-before-split leakage.

    LEAKED: StandardScaler fitted on the full concatenated dataset,
    then split.

    SAFE: StandardScaler inside the Pipeline.

    On clean datasets like GradeLens the magnitude is small but
    directionally consistent. We include it for completeness — it's
    the canonical example the lesson uses.
    """
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True,
                             random_state=random_state)

    # One-hot encode categoricals (categories fit on train+test together
    # — secondary leak, but matches a naive workflow)
    fit_cats = {
        col: sorted(
            pd.concat([X_train_raw[col], X_test_raw[col]]).unique()
        )
        for col in categorical_cols
    }

    def _encode(df):
        out = df.copy()
        for col in categorical_cols:
            for cat in fit_cats[col]:
                out[f"{col}__{cat}"] = (out[col] == cat).astype(int)
            out = out.drop(columns=[col])
        return out

    X_train_enc = _encode(X_train_raw)
    X_test_enc = _encode(X_test_raw)

    # --- LEAKED: scaler fitted on the union ---
    X_all_enc = pd.concat([X_train_enc, X_test_enc], axis=0)
    scaler_leaked = StandardScaler()
    scaler_leaked.fit(X_all_enc[numerical_cols])
    X_train_leaked = X_train_enc.copy()
    X_train_leaked[numerical_cols] = scaler_leaked.transform(
        X_train_leaked[numerical_cols]
    )
    X_test_leaked = X_test_enc.copy()
    X_test_leaked[numerical_cols] = scaler_leaked.transform(
        X_test_leaked[numerical_cols]
    )
    leaked_metrics = _metrics(
        LogisticRegression(max_iter=1000, random_state=random_state),
        X_train_leaked, X_test_leaked, y_train, y_test, cv_obj=cv_obj,
    )

    # --- SAFE: scaler inside a Pipeline (with proper per-fold categorical
    # encoding via the project's standard ColumnTransformer pattern) ---
    safe_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False),
             categorical_cols),
        ],
        remainder="drop",
    )
    safe_pipeline = Pipeline(
        steps=[
            ("preprocess", safe_preprocessor),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=random_state)),
        ]
    )
    safe_metrics = _metrics(
        safe_pipeline,
        X_train_raw, X_test_raw, y_train, y_test, cv_obj=cv_obj,
    )

    return ScenarioResult(
        scenario="Scaling before split",
        description=(
            "StandardScaler fitted on full dataset vs. inside Pipeline. "
            "Canonical example; magnitude is small on clean datasets."
        ),
        leaked=leaked_metrics,
        safe=safe_metrics,
        inflation={
            "train": leaked_metrics["train_score"]
                     - safe_metrics["train_score"],
            "test": leaked_metrics["test_score"]
                    - safe_metrics["test_score"],
            "cv_mean": leaked_metrics["cv_mean"]
                       - safe_metrics["cv_mean"],
            "test_f1_macro": leaked_metrics["test_f1_macro"]
                             - safe_metrics["test_f1_macro"],
        },
    )


def inject_post_event_target_leak(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inject a synthetic "post-event" feature into X that encodes the
    target with a tiny amount of noise. In production this column
    would not exist at prediction time (it's created *after* the
    outcome). At training time it's a near-perfect predictor.

    This is the canonical Type-1 leakage demonstration.
    """
    rng = np.random.default_rng(seed)
    # Map the categorical target to an ordinal 0/1/2 then add noise
    code_map = {"At-Risk": 0, "Average": 1, "High": 2}
    train_codes = y_train.map(code_map).astype(float).values
    test_codes = y_test.map(code_map).astype(float).values
    train_feat = train_codes + rng.normal(0, noise, len(train_codes))
    test_feat = test_codes + rng.normal(0, noise, len(test_codes))

    X_train_aug = X_train.copy()
    X_test_aug = X_test.copy()
    X_train_aug["post_event_outcome_proxy"] = train_feat
    X_test_aug["post_event_outcome_proxy"] = test_feat
    return X_train_aug, X_test_aug


def run_post_event_target_leak_scenario(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numerical_cols: List[str],
    categorical_cols: List[str],
    cv: int = 5,
    random_state: int = 42,
) -> ScenarioResult:
    """
    Demonstrate Type-1 (target) leakage: a feature created *after*
    the outcome event encodes the outcome itself.

    WITH leak: a noisy copy of the target is added as a column.
    WITHOUT leak: the leaky column is dropped.

    Same model (Logistic Regression in a Pipeline), same data,
    only the feature set changes.
    """
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True,
                             random_state=random_state)

    X_train_leak, X_test_leak = inject_post_event_target_leak(
        X_train_raw, X_test_raw, y_train, y_test,
        noise=0.1, seed=random_state,
    )
    leaky_numerical = numerical_cols + ["post_event_outcome_proxy"]

    leaky_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), leaky_numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False),
             categorical_cols),
        ],
        remainder="drop",
    )
    leaky_pipeline = Pipeline(
        steps=[
            ("preprocess", leaky_preprocessor),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=random_state)),
        ]
    )
    leaked_metrics = _metrics(
        leaky_pipeline,
        X_train_leak, X_test_leak, y_train, y_test, cv_obj=cv_obj,
    )

    safe_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False),
             categorical_cols),
        ],
        remainder="drop",
    )
    safe_pipeline = Pipeline(
        steps=[
            ("preprocess", safe_preprocessor),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=random_state)),
        ]
    )
    safe_metrics = _metrics(
        safe_pipeline,
        X_train_raw, X_test_raw, y_train, y_test, cv_obj=cv_obj,
    )

    return ScenarioResult(
        scenario="Type-1: post-event target leak",
        description=(
            "Adds a noisy copy of y as a feature (would not exist at "
            "deployment) vs. drops it. Pipeline cannot fix this — the "
            "feature itself is the problem."
        ),
        leaked=leaked_metrics,
        safe=safe_metrics,
        inflation={
            "train": leaked_metrics["train_score"]
                     - safe_metrics["train_score"],
            "test": leaked_metrics["test_score"]
                    - safe_metrics["test_score"],
            "cv_mean": leaked_metrics["cv_mean"]
                       - safe_metrics["cv_mean"],
            "test_f1_macro": leaked_metrics["test_f1_macro"]
                             - safe_metrics["test_f1_macro"],
        },
    )


def collect_scenarios(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numerical_cols: List[str],
    categorical_cols: List[str],
    cv: int = 5,
    random_state: int = 42,
) -> List[ScenarioResult]:
    """Run all four scenarios and return them in a fixed order."""
    return [
        run_post_event_target_leak_scenario(
            X_train_raw, X_test_raw, y_train, y_test,
            numerical_cols, categorical_cols, cv, random_state,
        ),
        run_target_encoding_scenario(
            X_train_raw, X_test_raw, y_train, y_test,
            categorical_cols, numerical_cols, cv, random_state,
        ),
        run_feature_selection_scenario(
            X_train_raw, X_test_raw, y_train, y_test,
            numerical_cols, categorical_cols, k=5, cv=cv,
            random_state=random_state,
        ),
        run_scaling_scenario(
            X_train_raw, X_test_raw, y_train, y_test,
            numerical_cols, categorical_cols, cv, random_state,
        ),
    ]


def scenarios_to_dataframe(
    results: List[ScenarioResult],
) -> pd.DataFrame:
    """Render the scenarios as a tidy DataFrame for plotting / tables."""
    rows = []
    for r in results:
        rows.append({
            "Scenario": r.scenario,
            "Leaked train": round(r.leaked["train_score"], 4),
            "Leaked test": round(r.leaked["test_score"], 4),
            "Leaked CV": round(r.leaked["cv_mean"], 4),
            "Safe train": round(r.safe["train_score"], 4),
            "Safe test": round(r.safe["test_score"], 4),
            "Safe CV": round(r.safe["cv_mean"], 4),
            "Δ test (leaked - safe)": round(r.inflation["test"], 4),
            "Δ CV (leaked - safe)": round(r.inflation["cv_mean"], 4),
        })
    return pd.DataFrame(rows)
