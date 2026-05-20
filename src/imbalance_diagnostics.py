"""
Class Imbalance Diagnostics Module

This module provides reusable helpers for **diagnosing** class
imbalance — what the lesson calls "diagnosis before treatment."
No resampling, no class weights, no threshold magic happens here.
Those mitigation tools belong in the next assignment (5.39); this
one is strictly about understanding what imbalance is doing to a
model's metrics and behavior.

Key principles from the lesson:

    1. **Check distribution first**, before anything else.
    2. **Always compute the majority-class baseline** as the
       performance floor for context.
    3. **Stratified everything** — splits AND cross-validation. On
       extreme imbalance, unstratified CV can produce fold F1 swings
       of 0.3+.
    4. **Confusion matrix is mandatory**, not optional.
    5. **Precision/Recall/F1** for the minority class, not just
       overall accuracy.
    6. **PR-AUC** is often more informative than ROC-AUC on extreme
       imbalance, because ROC's FPR stays low when TN is huge.
    7. **Threshold ≠ 0.5** is often the right answer; the default is
       calibrated for balanced data.

The module is self-contained — it does not import from any of the
other in-flight modules.

Typical usage:

    from src.imbalance_diagnostics import (
        analyze_distribution,
        severity_label,
        majority_baseline,
        evaluate_imbalance_aware,
        threshold_sweep,
        synthesize_extreme_imbalance,
        stratified_vs_random_cv,
    )

    distribution = analyze_distribution(y)
    baseline = majority_baseline(X_train, X_test, y_train, y_test)
    full = evaluate_imbalance_aware(model, X_train, X_test,
                                    y_train, y_test, positive_class='At-Risk')
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
)


# Severity thresholds from the lesson
SEVERITY_THRESHOLDS = [
    (0.20, "mild"),
    (0.10, "moderate"),
    (0.05, "severe"),
    (0.00, "extreme"),
]


def severity_label(min_class_proportion: float) -> str:
    """
    Map the minority class proportion to the lesson's severity bucket.

    The lesson's table:
        > 20%     mild
        10-20%    moderate
        5-10%     severe
        < 5%      extreme
    """
    if min_class_proportion >= 0.20:
        return "mild"
    if min_class_proportion >= 0.10:
        return "moderate"
    if min_class_proportion >= 0.05:
        return "severe"
    return "extreme"


@dataclass
class DistributionSummary:
    counts: pd.Series
    proportions: pd.Series
    majority_class: Any
    majority_proportion: float
    minority_class: Any
    minority_proportion: float
    n_classes: int
    severity: str


def analyze_distribution(y: pd.Series) -> DistributionSummary:
    """
    Run the lesson's Step 1: counts, proportions, severity bucket.

    Works for binary and multi-class. For multi-class, "minority" is
    the rarest class — the one most likely to be ignored by an
    accuracy-optimised model.
    """
    counts = y.value_counts().sort_values(ascending=False)
    proportions = (counts / counts.sum()).astype(float)
    majority_class = counts.index[0]
    minority_class = counts.index[-1]
    return DistributionSummary(
        counts=counts,
        proportions=proportions,
        majority_class=majority_class,
        majority_proportion=float(proportions.iloc[0]),
        minority_class=minority_class,
        minority_proportion=float(proportions.iloc[-1]),
        n_classes=int(counts.shape[0]),
        severity=severity_label(float(proportions.iloc[-1])),
    )


def majority_baseline(
    X_train,
    X_test,
    y_train: pd.Series,
    y_test: pd.Series,
    positive_class: Optional[Any] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Run the lesson's Step 2: train `DummyClassifier(strategy="most_frequent")`
    and report what the majority-class baseline scores on each
    metric. This is the *floor* a real model must clear meaningfully
    on the minority class.

    For binary problems, pass `positive_class` to get binary-style
    precision/recall/F1 against that class.
    """
    dummy = DummyClassifier(strategy="most_frequent",
                            random_state=random_state)
    dummy.fit(X_train, y_train)
    pred = dummy.predict(X_test)

    out: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "predictions": pred,
        "confusion_matrix": confusion_matrix(y_test, pred,
                                             labels=sorted(y_train.unique())),
        "classification_report": classification_report(
            y_test, pred, zero_division=0,
        ),
        "majority_class": dummy.classes_[
            dummy.class_prior_.argmax()
        ] if hasattr(dummy, "class_prior_") else None,
    }
    if positive_class is not None:
        # Binary-style metrics treating `positive_class` as the positive
        y_test_b = (y_test == positive_class).astype(int)
        pred_b = (pred == positive_class).astype(int)
        out["positive_class_precision"] = float(
            precision_score(y_test_b, pred_b, zero_division=0)
        )
        out["positive_class_recall"] = float(
            recall_score(y_test_b, pred_b, zero_division=0)
        )
        out["positive_class_f1"] = float(
            f1_score(y_test_b, pred_b, zero_division=0)
        )
    out["f1_macro"] = float(
        f1_score(y_test, pred, average="macro", zero_division=0)
    )
    out["precision_macro"] = float(
        precision_score(y_test, pred, average="macro", zero_division=0)
    )
    out["recall_macro"] = float(
        recall_score(y_test, pred, average="macro", zero_division=0)
    )
    return out


def evaluate_imbalance_aware(
    model,
    X_train,
    X_test,
    y_train: pd.Series,
    y_test: pd.Series,
    positive_class: Optional[Any] = None,
    cv: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Run the lesson's full evaluation suite:

    - Accuracy
    - Macro precision / recall / F1
    - Per-class classification report
    - Confusion matrix
    - For binary problems (positive_class given):
        - Positive-class precision / recall / F1
        - ROC-AUC (binary or one-vs-rest for multiclass)
        - PR-AUC (average_precision_score) — the metric the lesson
          says often beats ROC-AUC on extreme imbalance
    - Stratified 5-fold CV macro-F1 (lesson's recommendation for
      imbalanced data)
    """
    fitted = clone(model).fit(X_train, y_train)
    pred = fitted.predict(X_test)

    out: Dict[str, Any] = {
        "fitted": fitted,
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(
            f1_score(y_test, pred, average="macro", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_test, pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, pred, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_test, pred, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=sorted(y_train.unique())
        ),
        "predictions": pred,
    }

    if positive_class is not None:
        y_test_b = (y_test == positive_class).astype(int)
        pred_b = (pred == positive_class).astype(int)
        out["positive_class_precision"] = float(
            precision_score(y_test_b, pred_b, zero_division=0)
        )
        out["positive_class_recall"] = float(
            recall_score(y_test_b, pred_b, zero_division=0)
        )
        out["positive_class_f1"] = float(
            f1_score(y_test_b, pred_b, zero_division=0)
        )

        # ROC-AUC and PR-AUC require predict_proba
        if hasattr(fitted, "predict_proba"):
            classes_list = list(fitted.classes_)
            if positive_class in classes_list:
                col = classes_list.index(positive_class)
                proba_pos = fitted.predict_proba(X_test)[:, col]
                out["positive_class_probabilities"] = proba_pos
                out["roc_auc"] = float(roc_auc_score(y_test_b, proba_pos))
                out["pr_auc"] = float(
                    average_precision_score(y_test_b, proba_pos)
                )

    # Stratified CV macro-F1 on TRAINING data only
    skf = StratifiedKFold(n_splits=cv, shuffle=True,
                          random_state=random_state)
    cv_scores = cross_val_score(
        clone(model), X_train, y_train, cv=skf,
        scoring="f1_macro", n_jobs=-1,
    )
    out["cv_f1_macro_mean"] = float(cv_scores.mean())
    out["cv_f1_macro_std"] = float(cv_scores.std())
    return out


def threshold_sweep(
    fitted_model,
    X_test,
    y_test: pd.Series,
    positive_class: Any,
    thresholds: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Sweep the classification threshold across [0.05, 0.95] and report
    precision / recall / F1 / accuracy for the positive class at each
    threshold. Tidy DataFrame ready for plotting.

    Default 0.5 is calibrated for balanced data; on imbalanced
    problems the optimum F1 threshold is often 0.2-0.4.
    """
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    classes_list = list(fitted_model.classes_)
    col = classes_list.index(positive_class)
    proba = fitted_model.predict_proba(X_test)[:, col]
    y_test_b = (y_test == positive_class).astype(int).values

    rows = []
    for t in thresholds:
        pred_b = (proba >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "precision": float(precision_score(y_test_b, pred_b, zero_division=0)),
            "recall": float(recall_score(y_test_b, pred_b, zero_division=0)),
            "f1": float(f1_score(y_test_b, pred_b, zero_division=0)),
            "accuracy": float(accuracy_score(y_test_b, pred_b)),
            "positive_predictions": int(pred_b.sum()),
        })
    return pd.DataFrame(rows)


def synthesize_extreme_imbalance(
    n_samples: int = 5000,
    minority_fraction: float = 0.05,
    n_features: int = 6,
    informative_separation: float = 1.5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build a synthetic binary classification dataset with extreme
    imbalance for demonstrating the metric divergence the lesson
    warns about.

    The two classes have Gaussian features with a controlled mean
    separation — strong enough that a real model COULD learn the
    minority class, but small enough that an accuracy-greedy model
    will ignore it.
    """
    rng = np.random.default_rng(seed)
    n_minority = int(n_samples * minority_fraction)
    n_majority = n_samples - n_minority

    # Majority class features ~ N(0, 1)
    X_maj = rng.standard_normal((n_majority, n_features))
    # Minority class features ~ N(separation, 1) — shifted upward
    X_min = (rng.standard_normal((n_minority, n_features))
             + informative_separation)

    X = np.vstack([X_maj, X_min])
    y = np.concatenate([np.zeros(n_majority), np.ones(n_minority)]).astype(int)

    # Shuffle so the minority isn't all at the bottom
    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]

    df_X = pd.DataFrame(
        X, columns=[f"x{i}" for i in range(n_features)]
    )
    return df_X, pd.Series(y, name="y")


def stratified_vs_random_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Demonstrate the lesson's claim that on imbalanced data, plain
    KFold produces wildly less stable CV scores than StratifiedKFold.

    Returns per-fold scores and mean ± std for both.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True,
                          random_state=random_state)
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    stratified_scores = cross_val_score(
        clone(model), X, y, cv=skf, scoring=scoring, n_jobs=-1,
    )
    random_scores = cross_val_score(
        clone(model), X, y, cv=kf, scoring=scoring, n_jobs=-1,
    )
    return {
        "stratified_fold_scores": stratified_scores.tolist(),
        "stratified_mean": float(stratified_scores.mean()),
        "stratified_std": float(stratified_scores.std()),
        "random_fold_scores": random_scores.tolist(),
        "random_mean": float(random_scores.mean()),
        "random_std": float(random_scores.std()),
        "stability_gap": float(random_scores.std()
                               - stratified_scores.std()),
    }


def pr_and_roc_curves(
    fitted_model,
    X_test,
    y_test: pd.Series,
    positive_class: Any,
) -> Dict[str, Any]:
    """
    Compute Precision-Recall and ROC curves at every probability
    threshold the model gives us, plus their AUCs. Returns the
    arrays so the notebook can plot both side by side.
    """
    classes_list = list(fitted_model.classes_)
    col = classes_list.index(positive_class)
    proba = fitted_model.predict_proba(X_test)[:, col]
    y_test_b = (y_test == positive_class).astype(int).values

    precision, recall, pr_thresholds = precision_recall_curve(y_test_b, proba)
    fpr, tpr, roc_thresholds = roc_curve(y_test_b, proba)

    return {
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "pr_auc": float(average_precision_score(y_test_b, proba)),
        "roc_auc": float(roc_auc_score(y_test_b, proba)),
        "positive_class_prevalence": float(y_test_b.mean()),
    }
