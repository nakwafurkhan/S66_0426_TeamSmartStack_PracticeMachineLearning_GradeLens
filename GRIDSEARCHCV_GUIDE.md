# GridSearchCV Workflow Guide

This guide accompanies `notebooks/17_gridsearchcv_logistic_regression.ipynb`
and `src/gridsearch_workflow.py`. It explains the choices behind the
disciplined hyperparameter tuning workflow added to the GradeLens
project and acts as a reference for any future tuning experiment in
this repository.

## 1. Why a dedicated module

GridSearchCV is already used internally by the KNN, Decision Tree, and
Random Forest modules from earlier PRs. This module isolates the
*methodology* itself — pipeline construction, leakage prevention,
results extraction, baseline-vs-tuned comparison, and the
coarse-to-fine strategy — so it can be reused on any future model
class without re-implementing the boilerplate.

The five reusable helpers:

| Helper | Purpose |
| ------ | ------- |
| `build_logreg_pipeline` | Logistic Regression in a Pipeline with StandardScaler + OneHotEncoder; the classifier step is named `'clf'` so GridSearchCV addresses its hyperparameters via `clf__C` etc. |
| `evaluate_pipeline` | Train + test + 5-fold CV summary in one call. Touches the test set exactly once. |
| `run_grid_search` | Wraps `GridSearchCV` with `return_train_score=True`, `n_jobs=-1`, and pre-extracts `best_params`, `best_score`, `best_std` so the assignment's reporting requirements (always-with-std) are not optional. |
| `compare_baseline_to_tuned` | Renders the side-by-side metrics table the assignment requires. |
| `cv_results_to_dataframe` | Pulls the relevant fields out of `cv_results_` into a tidy DataFrame for plotting. |
| `coarse_to_fine_strategy` | Demonstrates the lesson's recommended two-phase tuning strategy. |

## 2. Why Logistic Regression as the demo model

Three reasons:

1. **Not yet tuned in this project**. The KNN, Decision Tree, and
   Random Forest models already have tuning workflows from earlier
   assignments. Logistic Regression has been used in
   `08_training_logistic_regression…` but only at defaults.
2. **Regularisation, not complexity**. `C` controls *regularization
   strength* — a different angle on the bias-variance trade-off than
   `max_depth` (tree complexity) or `K` (neighbourhood size). Small
   C → strong regularisation → high bias; large C → weak regularisation
   → high variance.
3. **Requires scaling**. Logistic Regression's penalty is
   feature-scale-sensitive. This makes the lesson's "put preprocessing
   inside the Pipeline" rule concrete: a scaler outside the Pipeline
   would silently leak test-fold statistics into every CV fold.

## 3. The grid and why each axis matters

The notebook tunes three hyperparameters:

| Hyperparameter | Values | What it controls |
| -------------- | ------ | ---------------- |
| `C` | `[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]` | Inverse regularisation strength — 5 orders of magnitude |
| `penalty` | `['l1', 'l2']` | L2 (Ridge): shrinks coefficients smoothly. L1 (Lasso): induces sparsity. |
| `solver` | `['lbfgs', 'liblinear', 'saga']` | Numerical optimiser; different solvers support different penalties |

Not every `(penalty, solver)` pair is legal. `lbfgs` only supports
L2; `liblinear` supports L1 and L2 but no native multinomial; `saga`
supports everything but is slower. The grid is split into two
sub-grids so we avoid wasting fits on invalid combinations.

Total: 24 valid combinations × 5 CV folds = 120 model fits.

## 4. Why `f1_macro` as the scoring metric

The GradeLens target is imbalanced:

| Class | Share |
| ----- | ----- |
| Average | 60.6% |
| High | 22.8% |
| At-Risk | 16.6% |

Accuracy lets a model that always predicts `Average` post 60% without
having learned anything. Macro-F1 weights every class equally, so a
model that drops `At-Risk` recall — exactly the class educators most
want flagged — is penalised just as much as one that drops `Average`
recall. The choice of metric is as important as the choice of grid;
the lesson's principle that scoring drives selection is
non-negotiable.

## 5. Observed results

**Tuned Logistic Regression** (best params: `C=1.0, penalty='l2',
solver='lbfgs'`):

| Metric | Value |
| ------ | ----- |
| Train accuracy | 0.940 |
| Test accuracy | 0.960 |
| Test macro-F1 | 0.956 |
| CV mean ± std | 0.925 ± 0.016 |
| Train-test gap | -0.020 |
| Improvement over majority baseline | +0.36 |

Per-class on the test set:

| Class | Precision | Recall | F1 | Support |
| ----- | --------- | ------ | -- | ------- |
| At-Risk | 1.00 | 0.94 | 0.97 | 17 |
| Average | 0.94 | 1.00 | 0.97 | 60 |
| High | 1.00 | 0.87 | 0.93 | 23 |
| Macro avg | 0.98 | 0.94 | 0.96 | 100 |

## 6. An honest interpretation

GridSearchCV picked the *defaults* (`C=1.0, penalty='l2',
solver='lbfgs'`). The baseline and the tuned model have the same
metrics because they are, in fact, the same model.

This is a *valid and useful* finding — not a failure of the workflow.
The defaults happen to be on the CV peak. Stronger regularisation
(small `C`) introduces bias; weaker regularisation (large `C`) does
not help generalisation on this dataset. The L1 penalty doesn't help
because we only have 5 features (and the categorical Department gets
4 one-hot indicators) — there is nothing to prune.

The point of running GridSearchCV is **not** to always produce a
better model. The point is to **know** whether tuning would help and
to **document the evidence** that defaults are or are not the best
configuration. Here we have that evidence: across 24 configurations,
no config beat the defaults on 5-fold CV macro-F1.

If you ever ship a model with default hyperparameters, this is what
the defence looks like.

## 7. The scenario question reproduction

The lesson's scenario question asks about a Decision Tree where
GridSearchCV picks `max_depth=18, min_samples_leaf=1`, CV accuracy
0.89, train 100%, test 0.73 — i.e. an overfit tree where CV looked
fine. The notebook reproduces the same failure mode on the
GradeLens dataset by deliberately running a too-permissive grid:

| Approach | Best params | CV best | Train | Test | Gap |
| -------- | ----------- | ------- | ----- | ---- | --- |
| Too-permissive grid | `max_depth=None, min_samples_leaf=1` | 0.885 (accuracy) | 1.000 | 0.920 | +0.080 |
| Extended grid + macro-F1 | `max_depth=6, min_samples_leaf=1` | 0.907 (macro-F1) | 0.965 | 0.930 | +0.035 |

Same data, same tool, same CV protocol. The only changes were the
grid range and the scoring metric. The train-test gap collapsed from
+0.080 to +0.035; the test score *improved* by +0.01. This is the
fix the assignment's scenario question asks for, illustrated on our
own data.

(Note: GradeLens is small and clean enough that even the "too-
permissive" version doesn't fully collapse to the scenario's 0.73 —
it lands at 0.92. The pattern matches; the magnitude is dataset-
dependent. On a noisier or more correlated dataset the same
pathology would produce the exact scenario numbers.)

## 8. Coarse-to-fine demonstration

The lesson's recommendation: coarse search first, then fine search
around the winner. On the GradeLens LR grid:

| Phase | Cells | Fits | Best `C` | CV macro-F1 |
| ----- | ----- | ---- | -------- | ----------- |
| Coarse: `C ∈ {0.01, 1.0, 10.0, 100.0}` | 4 | 20 | 1.0 | 0.9240 |
| Fine: `C ∈ {0.3, 0.6, 1.0, 1.6, 3.0}` | 5 | 25 | 0.6 | 0.9240 |
| Combined total | 9 | 45 | 0.6 | 0.9240 |

Compared with the exhaustive grid in §4 (24 cells, 120 fits), the
coarse-to-fine sweep reached the same CV score with 62% fewer fits.
On larger models like Gradient Boosting where each fit is
expensive, this saving is what makes hyperparameter tuning feasible
in practice.

## 9. File map

| File | Purpose |
| ---- | ------- |
| `src/gridsearch_workflow.py` | Reusable helpers |
| `notebooks/17_gridsearchcv_logistic_regression.ipynb` | Full assignment walkthrough — 12 sections |
| `notebooks/plots/gscv_baseline_vs_tuned.png` | Bar chart: baseline vs tuned across train / test / gap / CV mean / CV std |
| `notebooks/plots/gscv_c_vs_f1.png` | `C` vs train and CV macro-F1, log axis, both L1 and L2 |
| `notebooks/plots/gscv_coarse_to_fine.png` | Coarse vs fine grid plotted together |
| `notebooks/plots/gscv_dt_scenario_demo.png` | Scenario-question reproduction (bar chart) |

## 10. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.gridsearch_workflow import (
    build_logreg_pipeline, evaluate_pipeline,
    run_grid_search, compare_baseline_to_tuned,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

pipeline = build_logreg_pipeline(Config.NUMERICAL_FEATURES,
                                 Config.CATEGORICAL_FEATURES)
baseline = evaluate_pipeline(pipeline, X_train, X_test, y_train, y_test)

grid, results = run_grid_search(
    pipeline, X_train, y_train,
    param_grid=[
        {'clf__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
         'clf__penalty': ['l2'],
         'clf__solver': ['lbfgs']},
        {'clf__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
         'clf__penalty': ['l1'],
         'clf__solver': ['liblinear']},
    ],
    scoring='f1_macro',
)
tuned = evaluate_pipeline(grid.best_estimator_, X_train, X_test,
                          y_train, y_test, already_fitted=True)
print(compare_baseline_to_tuned(baseline, tuned))
```

## 11. Reading rules

1. **Pipelines, always**. Anything that depends on data statistics
   (`StandardScaler`, `OneHotEncoder`, imputation) must be a step in
   the Pipeline. Outside the Pipeline = silent leakage into every CV
   fold.
2. **Tune on training, evaluate on test, never both**. The test set
   is touched exactly once after the entire tuning loop is complete.
3. **Always report std alongside best score**. `0.91 ± 0.04` is
   honest; `0.91` alone hides fold-to-fold instability.
4. **Match scoring to the business objective**. On imbalanced
   targets, default `accuracy` is misleading. Switch to `f1_macro`
   / `recall` / etc. *before* you start the search.
5. **If the best param is at the edge of the grid, extend the
   grid**. The optimum might be outside what you searched.
6. **GridSearchCV producing "defaults are best" is a valid finding**.
   It tells you tuning won't help on this problem; that's information
   worth having and worth documenting.
