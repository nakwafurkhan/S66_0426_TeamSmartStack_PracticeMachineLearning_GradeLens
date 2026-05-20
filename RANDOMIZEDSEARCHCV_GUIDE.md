# RandomizedSearchCV Workflow Guide

This guide accompanies `notebooks/18_randomized_search_random_forest.ipynb`
and `src/randomized_search_workflow.py`. It explains the choices behind
the random-search workflow added to the GradeLens project and acts as a
reference for any future tuning experiment in this repository where
RandomizedSearchCV is the right tool.

## 1. Why a dedicated module

RandomizedSearchCV is already used internally by the KNN, Decision
Tree, and Random Forest helpers from earlier PRs. This module isolates
the *methodology* — pipeline construction, distribution selection,
search-result interpretation, `n_iter` plateau analysis, and the
hybrid coarse-to-fine strategy — so it can be reused on any future
model class without re-implementing the boilerplate.

| Helper | Purpose |
| ------ | ------- |
| `build_rf_pipeline` | Random Forest inside a Pipeline with passthrough numerical + OneHotEncoder categorical; classifier step named `'clf'` so search addresses params via `clf__*`. |
| `evaluate_pipeline` | Train + test + 5-fold CV summary in one call. Test set touched exactly once. |
| `run_randomized_search` | Wraps `RandomizedSearchCV` with `return_train_score=True`, `random_state` enforced, `n_jobs=-1`, and pre-extracts `best_params`, `best_score`, `best_std` so the lesson's reporting requirements (always-with-std) are not optional. |
| `n_iter_plateau_analysis` | Re-runs the search at multiple `n_iter` values with a fixed seed so larger runs strictly extend smaller ones; returns a DataFrame with best score and elapsed time per `n_iter`. |
| `head_to_head_grid_vs_random` | Runs `GridSearchCV` and `RandomizedSearchCV` on overlapping search spaces and returns a tidy comparison DataFrame with fits, elapsed time, and best CV score. |
| `coarse_to_fine_random_then_grid` | The lesson's recommended hybrid: random search to explore, GridSearch to refine. |
| `compare_baseline_tuned` | Renders the assignment-required baseline-vs-tuned comparison table. |
| `cv_results_to_dataframe` | Pulls the relevant fields out of `cv_results_` for plotting. |
| `DEFAULT_RF_DISTRIBUTIONS` | A pre-configured 6-hyperparameter distribution dict demonstrating `randint`, `uniform`, and list distribution types in one place. |

## 2. Why Random Forest as the demo model

Three reasons:

1. **Many hyperparameters.** Random Forest naturally has 5+
   hyperparameters that interact (`n_estimators`, `max_depth`,
   `min_samples_split`, `min_samples_leaf`, `max_features`,
   `max_samples` for bootstrap fraction). This is exactly the regime
   where the lesson argues RandomizedSearchCV's sampling-based
   approach beats GridSearchCV's combinatorial explosion.
2. **Distribution variety.** Random Forest tuning needs `randint`
   (integer counts), `uniform` (the bootstrap fraction `max_samples`),
   AND a categorical list (`max_features`). One model, three
   distribution types — the cleanest possible demonstration.
3. **It's already the project's deployed model** in `main.py`. Tuning
   the same model class with rigour means whatever we find can drop
   directly into production.

## 3. The distribution choices

The lesson is emphatic that **distribution type matches parameter
semantics**:

| Hyperparameter | Distribution | Why |
| -------------- | ------------ | --- |
| `n_estimators` | `randint(50, 500)` | Integer count of trees; below 50 is variance-prone, above 500 wastes compute. |
| `max_depth` | `randint(2, 30)` | Integer complexity lever; spans bias regime (depth 2) through variance regime (depth 30+). |
| `min_samples_split` | `randint(2, 20)` | Integer regularisation; bigger floor = less variance. |
| `min_samples_leaf` | `randint(1, 15)` | Tighter floor than split. |
| `max_features` | `['sqrt', 'log2', None]` | Categorical — three sensible defaults for forest feature subsampling. |
| `max_samples` | `uniform(0.5, 0.5)` (i.e. `[0.5, 1.0]`) | Bootstrap sample fraction; below 0.5 hurts statistical power. |

### When to use `loguniform`

The lesson is explicit: any parameter spanning multiple orders of
magnitude (`C` in Logistic Regression, `alpha` in Ridge/Lasso,
`learning_rate` in Gradient Boosting) should use `loguniform`.
Without it, a `uniform(1e-4, 1e2)` distribution puts ~99% of its
probability mass above 1 — values like `C=0.001` would essentially
never be sampled.

Random Forest doesn't have a "spans-many-orders-of-magnitude"
parameter in its standard tuning surface, so `loguniform` isn't used
in §3 of the notebook. For completeness, here is the recipe you'd
use for Logistic Regression:

```python
from scipy.stats import loguniform
param_distributions = {
    "model__C": loguniform(1e-4, 1e2),   # 6 orders of magnitude
    "model__penalty": ["l2"],
}
```

## 4. Observed results

**Tuned Random Forest** (RandomizedSearchCV `n_iter=50`, `scoring='f1_macro'`,
`random_state=42`):

| Metric | Baseline (defaults) | Tuned |
| ------ | ------------------- | ----- |
| Train accuracy | 1.0000 | 0.9875 |
| Test accuracy | 0.9600 | **0.9700** |
| Test macro-F1 | 0.9533 | **0.9686** |
| CV mean ± std | 0.9375 ± 0.0224 | **0.9475 ± 0.0200** |
| Train-test gap | +0.0400 | **+0.0175** |

Per-class on the tuned test set:

| Class | Precision | Recall | F1 | Support |
| ----- | --------- | ------ | -- | ------- |
| At-Risk | 1.00 | 1.00 | 1.00 | 17 |
| Average | 0.95 | 1.00 | 0.98 | 60 |
| High | 1.00 | 0.87 | 0.93 | 23 |
| Macro avg | 0.98 | 0.96 | 0.97 | 100 |

Notable: **the tuned model gets every `At-Risk` student right**
(precision and recall both 1.0). For the educational use-case, this
is the highest-value metric.

## 5. The `n_iter` plateau

| `n_iter` | Best CV macro-F1 | Best CV std | Elapsed (s) |
| -------- | ---------------- | ----------- | ----------- |
| 10 | 0.9409 ± 0.022 | 0.022 | 8.6 |
| 25 | 0.9409 ± 0.022 | 0.022 | 17.6 |
| 50 | **0.9444 ± 0.021** | 0.021 | 38.0 |
| 75 | 0.9444 ± 0.021 | 0.021 | 58.9 |
| 100 | 0.9444 ± 0.021 | 0.021 | 76.3 |

Interpretation: best CV jumps between 25 and 50 iterations and then
flat-lines through 100. **`n_iter=50` is the right answer for this
search space** — below that, the search misses a better config; above
that, additional iterations cost compute without finding anything new.
The lesson's recommended 50-100 range is correct for 6-hyperparameter
RF tuning on this dataset; 50 is the efficient pick.

## 6. GridSearchCV vs RandomizedSearchCV head-to-head

On an overlapping sub-grid (3 hyperparameters: `n_estimators`,
`max_depth`, `max_features`):

| Method | Configs | Fits | Elapsed | Best CV macro-F1 |
| ------ | ------- | ---- | ------- | ---------------- |
| GridSearchCV | 60 cells | 300 | 47.7s | 0.9445 |
| RandomizedSearchCV `n_iter=20` | 20 samples | 100 | 16.4s | **0.9445** |

Identical best CV score (to 4 decimals); **3× fewer fits, 3× faster**.
On the full 6-hyperparameter space the exhaustive grid would be 4× ×
14× × 3× × 14× × 3× × (cont. fraction) = an infeasible product,
while random search at the same `n_iter=50` runs in under a minute.
This is the lesson's central efficiency claim demonstrated on our own
data.

## 7. The hybrid coarse-to-fine strategy

| Phase | Method | Cells / Iter | Fits | Elapsed | Best CV |
| ----- | ------ | ------------ | ---- | ------- | ------- |
| 1 | RandomizedSearchCV | 50 | 250 | 37.8s | 0.9444 |
| 2 | GridSearchCV (narrow around winner) | 18 cells | 90 | 26.6s | **0.9480** |

Phase 2 improves the CV score by +0.4pp by drilling in around the
Phase 1 winner. Total cost 340 fits vs an exhaustive 6-D grid that
would need thousands.

## 8. The scenario reproduction

The assignment's scenario question describes `n_iter=15` with wide
ranges producing train 0.99, test 0.74, CV 0.91 — i.e. severe
overfitting with a deceptively high CV. We reproduced the pathology
on our dataset and then fixed it:

| Approach | Best params (key) | Train | Test | Gap | CV best | CV std |
| -------- | ----------------- | ----- | ---- | --- | ------- | ------ |
| Scenario reproduction | `max_depth=18, max_samples=0.97` | 0.955 | 0.900 | +0.055 | 0.9350 (acc) | 0.017 |
| Fix | `max_depth=9, max_samples=0.73` | 0.980 | 0.930 | +0.050 | 0.9444 (F1) | 0.022 |

The fix found a **shallower tree** (depth 9 vs 18), used a
**smaller bootstrap fraction**, and posted a **+3pp test accuracy**
improvement. The fix changes were exactly what the lesson prescribes:

- `n_iter` 15 → 75 (let the search actually explore)
- Wide ranges → tightened (don't waste samples on pathological values)
- `scoring='accuracy'` → `scoring='f1_macro'` (align with imbalanced
  target)

The GradeLens dataset is clean enough that even the broken version
doesn't fully collapse to the scenario's 0.74 test — it lands at 0.90.
The *pattern* matches exactly (overfit search returns the
most-overfit candidate); the magnitude is dataset-dependent.

## 9. File map

| File | Purpose |
| ---- | ------- |
| `src/randomized_search_workflow.py` | Reusable helpers + `DEFAULT_RF_DISTRIBUTIONS` |
| `notebooks/18_randomized_search_random_forest.ipynb` | Full walkthrough, 14 sections |
| `notebooks/plots/rs_baseline_vs_tuned.png` | Bar chart: baseline vs tuned across train / test / gap / CV |
| `notebooks/plots/rs_hyperparameter_scatter.png` | 6-panel scatter — CV score vs each hyperparameter (the random-search "cloud") |
| `notebooks/plots/rs_n_iter_plateau.png` | Best CV score and elapsed time vs `n_iter` |
| `notebooks/plots/rs_grid_vs_random_h2h.png` | Side-by-side compute vs quality comparison |
| `notebooks/plots/rs_scenario_demo.png` | Scenario reproduction + fix |

## 10. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.randomized_search_workflow import (
    build_rf_pipeline, evaluate_pipeline, run_randomized_search,
    DEFAULT_RF_DISTRIBUTIONS,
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
baseline = evaluate_pipeline(pipeline, X_train, X_test, y_train, y_test)

rs, results = run_randomized_search(
    pipeline, X_train, y_train,
    param_distributions=DEFAULT_RF_DISTRIBUTIONS,
    n_iter=50,
    scoring='f1_macro',
    random_state=Config.RANDOM_STATE,
)
tuned = evaluate_pipeline(rs.best_estimator_, X_train, X_test,
                          y_train, y_test, already_fitted=True)
```

## 11. Reading rules

1. **Always set `random_state`.** Without it, every run samples
   different configs and the best score is not trustworthy.
2. **Pick `n_iter` from a plateau plot, not from intuition.** The
   lesson's recommended 50-100 is a starting point; the plateau
   curve tells you when you have enough.
3. **Distribution type matters.** `randint` for integers,
   `loguniform` for anything spanning orders of magnitude,
   `uniform` for bounded fractions, lists for categoricals.
4. **Pipeline matters.** Anything that depends on data statistics
   (`StandardScaler`, `OneHotEncoder`, imputation) must be a step
   inside the Pipeline. Outside = silent leakage into every CV fold.
5. **CV on training only; test set once at the end.** Same rule as
   GridSearchCV.
6. **Always report `best_std` alongside `best_score`.** A 0.94 ± 0.05
   result is not honest if reported as 0.94.
7. **Random search alone is great for exploration; pair with a small
   GridSearch for production-final tuning.**
