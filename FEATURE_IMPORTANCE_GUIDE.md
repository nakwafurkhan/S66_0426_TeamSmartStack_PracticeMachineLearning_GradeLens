# Feature Importance Interpretation Guide

This guide accompanies `notebooks/16_feature_importance_interpretation.ipynb`
and `src/feature_importance_analysis.py`. It explains the choices behind
the feature-importance workflow added to the GradeLens project and is
intended as a reference for interpreting tree-based importance scores
correctly — without falling for the bias and correlation traps the
lesson warns about.

## 1. Why a dedicated module

Feature importance is the most-misused diagnostic in tree-based ML.
It is easy to compute, fast to plot, and tempting to read as a
ranking of "what matters" — but every step of that reasoning can go
wrong without rigour:

- The model has to generalise before any importance is meaningful.
- MDI (impurity-based importance) is biased toward high-cardinality
  features and underweights correlated ones.
- Permutation importance must be computed on held-out data, never on
  the training set.
- "Importance" is not "causation", and any feature-removal decision
  needs to be validated by retraining.

The helper module formalises each of these steps into a function so
they can be re-run consistently and so a reviewer can audit the
workflow at a glance:

| Helper | Purpose |
| ------ | ------- |
| `build_rf_pipeline` | Random Forest pipeline with `ColumnTransformer(passthrough + OneHotEncoder) → RandomForestClassifier` |
| `tune_rf` | Joint `n_estimators × max_depth × min_samples_leaf` grid search via 5-fold CV macro-F1 on training data only |
| `evaluate_model` | Train, test, CV mean ± std summary — the "is this model actually any good?" gate |
| `mdi_importances` | Pulls `feature_importances_` from the fitted pipeline (post-encoding names) |
| `aggregate_mdi_by_original_feature` | Rolls the one-hot indicator MDIs back up to original feature names |
| `permutation_importances` | Permutation importance on the test set, 10 shuffles per feature |
| `compare_importances` | Side-by-side MDI vs permutation with rank-diff column |
| `feature_removal_experiment` | Retrain without a candidate feature; report Δ test / Δ CV |
| `add_synthetic_high_cardinality_feature` | Inject a noise column to demonstrate the MDI bias when GradeLens itself has no high-cardinality columns |

## 2. Why Random Forest as the model

The lesson is explicit: *if you're using importance to inform business
decisions, always use Random Forest importance, not single-tree
importance.* Averaging across many trees stabilises the ranking that
a single tree's greedy splits render noisy.

We tune three knobs jointly (`n_estimators ∈ {100, 200, 400}`,
`max_depth ∈ {4, 6, 8, None}`, `min_samples_leaf ∈ {1, 2, 5}`) on
5-fold CV macro-F1. Macro-F1 (not accuracy) is the right metric here
because the GradeLens target is imbalanced — a majority-class predictor
already gets 60% accuracy, and we don't want the grid search to
converge toward depth settings that simply protect the `Average`
class at the cost of `At-Risk` recall.

The grid is deliberately small (36 cells) — the goal of this notebook
is to *interpret* importance, not exhaustively tune. A well-tuned-enough
model is sufficient.

## 3. The "model must generalise" gate

The assignment is explicit: "feature importance from a poorly
performing model will not receive full marks." Before drawing any
importance conclusions we verify:

| Signal | What we check |
| ------ | ------------- |
| Train ≈ Test ≈ CV mean | The test score wasn't a lucky split. |
| CV std < ~0.05 | Predictions are stable across folds. |
| Test > Majority baseline (0.60) by a wide margin | The model has learned something real. |

On the GradeLens dataset, the tuned RF lands at:

- Train accuracy: 0.973
- Test accuracy: 0.960
- Test macro-F1: 0.953
- CV mean ± std: 0.945 ± 0.020
- Train-test gap: +0.013

All four conditions pass. The model generalises. Importance is
interpretable.

## 4. Observed MDI ranking

| Rank | Feature              | MDI    |
| ---- | -------------------- | ------ |
| 1    | `Assignments_Avg`    | 0.329  |
| 2    | `Attendance_Percent` | 0.258  |
| 3    | `Peer_Score_Received` | 0.208 |
| 4    | `Peer_Score_Given`   | 0.190  |
| 5    | `Department`         | 0.014  |

Domain interpretation:

- **`Assignments_Avg` dominates** — the closest available proxy to
  the target. Expected.
- **`Attendance_Percent` second** — chronic absence is a classic
  early-warning signal. Expected.
- **Peer-score features mid-tier** — engagement signals that
  correlate with performance. Expected.
- **`Department` near zero** — exactly what we want. Department is
  a fixed enrolment fact, not a behaviour. Its near-zero MDI is the
  positive signal that the model is responding to behaviour rather
  than to which programme a student happens to belong to.

## 5. Correlation matrix — the necessary cross-check

Before declaring any feature "unimportant" we check whether its
information was *absorbed* by a correlated partner. The GradeLens
numerical features have meaningful pairwise correlations:

| Feature pair | Correlation |
| ------------ | ----------- |
| `Attendance_Percent` ↔ `Assignments_Avg` | +0.655 |
| `Attendance_Percent` ↔ `Peer_Score_Received` | +0.618 |
| `Peer_Score_Received` ↔ `Assignments_Avg` | +0.602 |
| `Peer_Score_Given` ↔ `Peer_Score_Received` | +0.518 |
| `Peer_Score_Given` ↔ `Assignments_Avg` | +0.509 |

This matters for interpretation. If `Peer_Score_Given` had a much
lower MDI than `Peer_Score_Received` we'd be wary of declaring it
useless — its information likely overlaps significantly with its
partner. The two are 0.52 correlated.

## 6. Permutation importance — the test-set check

Permutation importance is computed on the **test set** (the
assignment is explicit about this) with 10 shuffles per feature and
`scoring=accuracy`.

| Feature              | Permutation | std    |
| -------------------- | ----------- | ------ |
| `Assignments_Avg`    | 0.180       | 0.027  |
| `Attendance_Percent` | 0.177       | 0.023  |
| `Peer_Score_Received` | 0.128      | 0.019  |
| `Peer_Score_Given`   | 0.069       | 0.023  |
| `Department`         | 0.014       | 0.008  |

For the real GradeLens features, **MDI and permutation produce
identical rankings** (all `rank_diff = 0`). That's the strongest form
of agreement: both methods reach the same conclusion from very
different mechanisms (training-time impurity reduction vs. test-time
performance degradation). When they agree this cleanly, the finding
is robust.

## 7. The high-cardinality bias demonstration

GradeLens has no naturally high-cardinality features (`StudentID` is
already excluded), so the assignment's `CustomerID` scenario does not
arise organically. To demonstrate the MDI bias unambiguously we
inject a synthetic `noise_id` column with ~353 unique values out of
400 training rows and zero correlation with the target.

The two methods then disagree, exactly as predicted:

| Feature       | MDI    | Permutation | Conclusion |
| ------------- | ------ | ----------- | ---------- |
| `noise_id`    | 0.020  | 0.004 ± 0.007 | MDI inflated (2.4× Department's MDI); permutation correctly ~0. |
| `Department`  | 0.008  | 0.003       | Both methods agree this is near-zero. |

`noise_id` ends up *higher* in MDI than `Department` even though
`Department` carries some real (if small) signal. Permutation flags
this as misleading: the model wasn't actually using `noise_id` to
generalise; the MDI score was an artefact of high cardinality.

The directional pattern matches the scenario question's CustomerID
example exactly. (Not as dramatic as 0.32 → 0.00 because GradeLens
is too small for the random splitter to find 0.32 of total impurity
in noise, but the bias direction is the same.)

## 8. Feature removal experiment

We retrain the model *without* each candidate feature and observe the
change in test and CV scores:

| Feature removed       | Δ test accuracy | Δ CV mean |
| --------------------- | --------------- | --------- |
| `Peer_Score_Given` (lowest real MDI) | +0.000 | -0.0175 |
| `noise_id` (synthetic) | +0.0100 | +0.0050 |

Interpretation:

- **Removing the real "lowest MDI" feature** (`Peer_Score_Given`)
  holds the test score but *drops CV mean by 1.75 points*. This is
  the correlation effect in action — its MDI was suppressed because
  the model already had `Peer_Score_Received` doing similar work, but
  the feature still contributed something on average across folds.
  **Don't drop this feature** without further investigation.
- **Removing the synthetic noise** *improves* both test and CV
  scores. The permutation verdict was correct; the MDI inflation was
  spurious. **Drop this feature without hesitation.**

The general rule: don't remove a feature based on MDI alone. Validate
with permutation (does the model rely on it for generalisation?) and
confirm with a retraining experiment.

## 9. File map

| File | Purpose |
| ---- | ------- |
| `src/feature_importance_analysis.py` | Reusable helpers (model, MDI, correlation, permutation, removal, cardinality demo) |
| `notebooks/16_feature_importance_interpretation.ipynb` | Full assignment walkthrough — 11 sections |
| `notebooks/plots/fi_mdi_bar.png` | MDI ranking bar chart |
| `notebooks/plots/fi_correlation_heatmap.png` | Numerical feature correlation matrix |
| `notebooks/plots/fi_permutation_bar.png` | Permutation importance (test set) with std error bars |
| `notebooks/plots/fi_mdi_vs_permutation.png` | Side-by-side MDI vs permutation bar chart |
| `notebooks/plots/fi_cardinality_demo.png` | High-cardinality bias demo with synthetic `noise_id` highlighted |

## 10. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.feature_importance_analysis import (
    build_rf_pipeline, tune_rf, evaluate_model,
    mdi_importances, permutation_importances,
    aggregate_mdi_by_original_feature, compare_importances,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

pipeline = build_rf_pipeline(Config.NUMERICAL_FEATURES,
                             Config.CATEGORICAL_FEATURES)
best_pipeline, _ = tune_rf(pipeline, X_train, y_train,
                           scoring='f1_macro')
metrics = evaluate_model(best_pipeline, X_train, X_test, y_train, y_test)
assert metrics['cv_std'] < 0.05, 'Model is not stable enough to interpret.'

mdi = aggregate_mdi_by_original_feature(
    mdi_importances(metrics['fitted']),
    Config.NUMERICAL_FEATURES, Config.CATEGORICAL_FEATURES,
)
perm = permutation_importances(metrics['fitted'], X_test, y_test)
print(compare_importances(mdi, perm))
```

## 11. Reading rules

1. **Never trust MDI alone.** Always pair with permutation on the
   test set.
2. **Check correlation first.** A zero-MDI feature could be the
   victim of a correlated partner, not actually useless.
3. **`rank_diff = 0` is gold.** Where MDI and permutation agree, the
   finding is robust enough to present to a domain stakeholder.
4. **Don't drop a feature on importance alone.** Validate with a
   retraining experiment and watch both the test score AND CV mean.
5. **High-cardinality + high MDI + low permutation = bias.** This
   is the textbook signature of MDI's structural over-counting of
   features with many unique values.
6. **Importance ≠ causation.** All of the above identifies what the
   model relies on, not what causes the outcome in the world.
