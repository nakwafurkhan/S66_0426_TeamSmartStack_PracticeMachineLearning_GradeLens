# Bias-Variance Diagnostic Guide

This guide accompanies `notebooks/14_bias_variance_analysis.ipynb` and
`src/bias_variance_analysis.py`. It explains the choices behind the
bias-variance diagnostic added to the GradeLens project and serves as a
reference for diagnosing any future model in this repo.

## 1. Why an explicit diagnostic module

The lessons in this project (`5.30 KNN`, `5.31 Bias and Variance`) all
emphasise the same point: *naming the failure mode is half the fix*.
Without a structured diagnosis, practitioners default to the same
intervention (usually "tune more hyperparameters") regardless of whether
the model is biased or overfit. The wrong fix wastes time at best and
makes things worse at worst.

`src/bias_variance_analysis.py` formalises the diagnostic loop into four
reusable functions:

| Helper | Purpose |
| ------ | ------- |
| `evaluate_model_behavior` | Returns a single `ModelBehavior` snapshot — train score, test score, CV mean ± std, and the train-test gap. |
| `diagnose_bias_variance` | Converts a `ModelBehavior` into a structured `Diagnosis` (`high_bias` / `high_variance` / `balanced` / `both`) with the supporting evidence and a recommended fix. |
| `compute_learning_curve` | Thin wrapper around sklearn's `learning_curve` that returns a plot-ready dict. |
| `complexity_sweep` | Thin wrapper around `validation_curve` for sweeping a single complexity hyperparameter and producing a tidy DataFrame. |

The functions are model-agnostic — any sklearn-compatible estimator or
pipeline can be passed in, so the same diagnostic can be applied to
Logistic Regression, KNN, Decision Tree, or anything added later.

## 2. The diagnostic rules

`diagnose_bias_variance` uses two thresholds, both exposed as keyword
arguments so callers can tune them per project:

| Argument | Default | Meaning |
| -------- | ------- | ------- |
| `threshold_gap` | `0.05` | An effective gap of more than 5 points is considered large for the GradeLens test set (n=100) and 5-fold CV. |
| `threshold_low` | `0.75` | Below this, train + test together is suspicious for a 3-class classifier on this dataset. |

The "effective gap" is `max(train - test, train - cv_mean)`. We use the
larger of the train-vs-test and train-vs-CV gaps because:

- The held-out test set is a single random sample of 100 students. Its
  gap can swing in either direction by chance.
- The train-vs-CV gap is averaged over 5 folds, so it is a more robust
  variance signal.
- Taking the larger of the two means a model is flagged as variance-y
  if EITHER signal is loud enough — false negatives are worse than
  false positives here, because the cost of a missed diagnosis is
  shipping an overfit model.

The four possible verdicts:

| Verdict | Trigger | Recommended fix |
| ------- | ------- | --------------- |
| `high_variance` | effective gap > `threshold_gap` AND train ≥ `threshold_low` | Reduce complexity, regularise, or collect more data. |
| `high_bias` | test < `threshold_low` AND both gaps within `threshold_gap` | Add complexity / features. More data WILL NOT help. |
| `both` | high_variance AND high_bias both true | Audit the pipeline (leakage, missingness, label noise) before tuning. |
| `balanced` | neither | Iterate carefully — further changes may push the model out of the regime. |

## 3. Workflow in the notebook

The notebook (`14_bias_variance_analysis.ipynb`) follows the assignment
exactly:

1. **Split** with the project's `DataSplitter` (stratified, no leakage).
2. **Baseline model** — an *unconstrained* `DecisionTreeClassifier`.
   This is a textbook high-variance starting point because the tree can
   grow until every leaf is pure.
3. **Diagnose** with `evaluate_model_behavior` + `diagnose_bias_variance`.
4. **Confirm** with a learning curve (`compute_learning_curve`):
   train at 1.0, validation rising but still gapped → variance.
5. **Choose the intervention size** with a complexity sweep
   (`complexity_sweep`) over `max_depth ∈ {1, 2, 3, 4, 5, 6, 8, 10, 15, None}`.
6. **Apply** the intervention — `max_depth` set to the CV-best value.
7. **Re-evaluate** and compare against baseline.
8. **Reflect** in writing (assignment requirement).
9. **Answer** the scenario-based question explicitly using bias-variance
   trade-off, model complexity, and generalisation framing.

## 4. Observed results on GradeLens

| Model                                 | Train | Test | Gap (train-test) | CV mean ± std | Verdict |
| ------------------------------------- | ----- | ---- | ---------------- | ------------- | ------- |
| Unconstrained Decision Tree           | 1.000 | 0.920 | +0.080          | 0.885 ± 0.034 | `high_variance` (train-CV gap +0.115) |
| Decision Tree, `max_depth=6`          | 0.965 | 0.930 | +0.035          | 0.915 ± 0.037 | `balanced` |

What the intervention actually achieved:

- **Test accuracy** went *up* from 0.92 → 0.93 (more variance gone than
  bias added).
- **Train-test gap** collapsed from 0.080 → 0.035.
- **CV mean** went up from 0.885 → 0.915 (a 3-point improvement on
  unseen folds — the strongest generalisation signal).
- **Train score** dropped from 1.000 → 0.965 (a small amount of bias
  added — the price paid for the variance reduction).

This is the bias-variance trade-off operating in our favour: we paid
~3.5 points of training accuracy and got ~3 points of CV / +1 point of
test accuracy in return.

## 5. Why a Decision Tree (and not the existing RF / KNN)

The bias-variance framework is most visible on a model where complexity
is controlled by a single, interpretable lever. Decision Trees give us
exactly that — `max_depth`. Random Forest and KNN are also good
candidates but they have multiple knobs (n_estimators / max_features /
n_neighbors / weights) that all interact, making the "what changed?"
story muddier.

Choosing Decision Tree also lines up with the next assignment in the
sequence (5.32 Training a Decision Tree Model) and with the scenario
question in 5.31 itself, so the same numbers can be re-used in the
video walkthrough.

## 6. File map

| File | Purpose |
| ---- | ------- |
| `src/bias_variance_analysis.py` | Reusable helpers (behavior, diagnosis, learning curve, complexity sweep) |
| `notebooks/14_bias_variance_analysis.ipynb` | Full assignment workflow — 10 sections |
| `notebooks/plots/biasvar_learning_curve_baseline.png` | Train vs. CV accuracy against training-set size for the unconstrained tree |
| `notebooks/plots/biasvar_complexity_sweep.png` | Train vs. CV accuracy against `max_depth`, with the CV peak highlighted |
| `notebooks/plots/biasvar_before_after.png` | Before vs. after intervention across train / test / gap / CV std |
| `BIAS_VARIANCE_GUIDE.md` | This document |

## 7. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.bias_variance_analysis import (
    evaluate_model_behavior,
    diagnose_bias_variance,
    compute_learning_curve,
    complexity_sweep,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

def make_tree(max_depth=None):
    return Pipeline([
        ('preprocess', ColumnTransformer([
            ('num', StandardScaler(), Config.NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore'),
                    Config.CATEGORICAL_FEATURES),
        ])),
        ('clf', DecisionTreeClassifier(max_depth=max_depth,
                                       random_state=Config.RANDOM_STATE)),
    ])

baseline = evaluate_model_behavior(make_tree(),
                                   X_train, X_test, y_train, y_test)
print(diagnose_bias_variance(baseline).verdict)  # -> 'high_variance'

# Pick depth from a CV sweep, NOT from the test set
sweep = complexity_sweep(make_tree, X_train, y_train,
                         param_name='clf__max_depth',
                         param_values=[1, 2, 3, 4, 5, 6, 8, 10, 15, None])

best_depth = int(sweep.loc[sweep['val_mean'].idxmax(), 'param_value'])
intervened = evaluate_model_behavior(make_tree(max_depth=best_depth),
                                     X_train, X_test, y_train, y_test)
print(diagnose_bias_variance(intervened).verdict)  # -> 'balanced'
```

## 8. When to revisit the thresholds

The defaults (`threshold_gap=0.05`, `threshold_low=0.75`) are tuned for
the GradeLens dataset's size and class distribution. For very small
test sets (n < 50) the gap threshold should be relaxed — a 5-point
swing on 50 samples is just 2-3 misclassifications. For larger sets
(n > 1000) the threshold can be tightened.

The `threshold_low` value is a sanity check, not a statistic. It is
calibrated against the project's baseline (`DummyClassifier` accuracy
≈ 0.60); below 0.75, an apparent "balanced" model is unlikely to be
meaningfully better than the baseline.
