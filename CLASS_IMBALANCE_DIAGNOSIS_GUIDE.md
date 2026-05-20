# Class Imbalance Diagnosis Guide

This guide accompanies `notebooks/21_class_imbalance_diagnosis.ipynb`
and `src/imbalance_diagnostics.py`. It explains the diagnostic
workflow added to the GradeLens project for understanding class
imbalance — the lesson's "diagnosis before treatment" principle.

**Scope**: diagnosis only. Mitigation strategies (class weights,
resampling, threshold optimisation) are explicitly out of scope —
those belong to assignment 5.39.

## 1. Why a dedicated module

GradeLens has a 3-class imbalanced target: `Average` 60.6%, `High`
22.8%, `At-Risk` 16.6%. The minority class `At-Risk` is also the
*most important* class — these are the students an educator
needs to flag for support. Standard "report accuracy and call it
done" evaluation will silently hide poor minority performance.

This module formalises the lesson's diagnostic checklist into
reusable helpers so the workflow is consistent across future
imbalanced problems in this project.

| Helper | Purpose |
| ------ | ------- |
| `analyze_distribution(y)` | Returns counts, proportions, majority/minority classes, and the lesson's mild / moderate / severe / extreme severity bucket. |
| `severity_label(min_proportion)` | The pure-function severity classifier. |
| `majority_baseline(...)` | Trains `DummyClassifier(strategy='most_frequent')` and returns all the metrics the lesson requires for comparison: accuracy, macro F1, per-class precision/recall/F1, confusion matrix. |
| `evaluate_imbalance_aware(...)` | Full evaluation for a real model: accuracy, macro precision/recall/F1, per-class report, confusion matrix, and (for binary) ROC-AUC + PR-AUC + positive-class metrics + 5-fold stratified CV macro-F1. |
| `threshold_sweep(...)` | Sweeps the classification threshold from 0.05 to 0.95 and reports precision/recall/F1/accuracy at each. |
| `synthesize_extreme_imbalance(...)` | Generates a synthetic binary dataset at any minority fraction so the lesson's extreme-imbalance claims can be empirically demonstrated. |
| `stratified_vs_random_cv(...)` | Runs both `StratifiedKFold` and `KFold` on the same data and returns per-fold scores so the stability gap can be inspected. |
| `pr_and_roc_curves(...)` | Computes ROC and PR curves + AUCs for the side-by-side comparison plot the lesson recommends for extreme imbalance. |

## 2. The diagnostic workflow

Per the lesson's "Practical Checklist Before Modeling":

1. **Check class distribution.** Counts and proportions. Classify
   severity using `severity_label()`. On GradeLens this is
   **moderate** (16.6% minority).
2. **Compute the majority-class baseline.** `majority_baseline()`
   returns the floor that every real model must clear meaningfully
   on the minority class. On GradeLens this is 60% accuracy, 0%
   minority recall, 0.25 macro F1.
3. **Use stratified everything.** Splits and CV. The project's
   `DataSplitter` is already stratified; for CV, use
   `StratifiedKFold` (or pass `cv=int` to `cross_val_score`, which
   defaults to stratified for classification in sklearn).
4. **Run a confusion matrix and per-class report.** Mandatory, not
   optional. The headline accuracy is the *least* informative
   metric on an imbalanced problem.
5. **For binary problems with imbalance, prefer PR-AUC over
   ROC-AUC.** Document both when reporting; lead with PR-AUC.

## 3. Observed results

### GradeLens (3-class, moderate imbalance)

| Metric | Baseline | Standard LR | Improvement |
| ------ | -------- | ----------- | ----------- |
| Accuracy | 0.60 | **0.96** | +0.36 |
| Macro F1 | 0.25 | **0.96** | +0.71 |
| At-Risk precision | 0.00 | **1.00** | +1.00 |
| At-Risk recall | 0.00 | **0.94** | +0.94 |
| At-Risk F1 | 0.00 | **0.97** | +0.97 |
| CV macro-F1 (5-fold, stratified) | — | 0.9261 ± 0.0255 | — |

A plain Logistic Regression on GradeLens — *with no class-weight
fixes and no threshold tuning* — already handles the moderate
imbalance well because the feature signal is strong. The strong
case for further mitigation (class weights, threshold tuning) is
in the synthetic extreme-imbalance regime below.

### Synthetic extreme imbalance (95/5, severe)

| Metric | Baseline (always majority) | Standard LR |
| ------ | -------------------------- | ----------- |
| Accuracy | 0.9500 | 0.9860 |
| Macro F1 | 0.4872 | 0.9219 |
| Positive precision | 0.0000 | 0.9091 |
| Positive recall | 0.0000 | **0.8000** |
| Positive F1 | 0.0000 | 0.8511 |
| ROC-AUC | — | 0.9941 |
| PR-AUC | — | 0.9212 |

The **0.073 gap between ROC-AUC (0.9941) and PR-AUC (0.9212)** is
exactly the divergence the lesson predicts: ROC-AUC looks
optimistic because FPR is suppressed by the huge TN count;
PR-AUC ignores TN entirely and reports a more honest
minority-class quality. On extreme imbalance, lead with PR-AUC.

### Threshold sweep on the synthetic data

| Threshold | Precision | Recall | F1 |
| --------- | --------- | ------ | -- |
| 0.05 | 0.50 | 0.98 | 0.66 |
| 0.20 | 0.77 | 0.88 | 0.82 |
| **0.35** (F1-optimal) | **0.90** | **0.86** | **0.88** |
| 0.50 (default) | 0.91 | 0.80 | 0.85 |
| 0.90 | 1.00 | 0.48 | 0.65 |

The default 0.5 threshold is **not** the F1-optimum on this
imbalanced data — the optimum is around 0.30-0.35. The lesson
treats threshold tuning as a primary first-line mitigation; this
table is the empirical justification.

### Stratified vs random CV stability

On the 5,000-row × 5% synthetic dataset:

| CV strategy | Fold scores | Mean ± std |
| ----------- | ----------- | ---------- |
| StratifiedKFold | [0.91, 0.94, 0.94, 0.87, 0.90] | 0.912 ± 0.026 |
| KFold (random) | [0.91, 0.91, 0.95, 0.91, 0.90] | 0.918 ± 0.017 |

On this dataset size, **random KFold is actually slightly more
stable** because 250 positives / 5 folds = 50 positives per fold
on average is plenty for the per-fold metric. The lesson's "fold
F1 swings of 0.3+" require either smaller absolute positive
counts or more extreme imbalance.

The guide is honest about this: stratification's value is a
**structural guarantee** that random folds can't get unlucky —
on this dataset random was fine, but on a 500-row × 2% dataset
random can land a fold with zero positives, at which point the
F1 for that fold is 0 by construction. Always default to
stratified for imbalanced problems.

## 4. File map

| File | Purpose |
| ---- | ------- |
| `src/imbalance_diagnostics.py` | All eight reusable helpers + the `DistributionSummary` dataclass |
| `notebooks/21_class_imbalance_diagnosis.ipynb` | 10-section walkthrough mapping Parts 1-4 of the assignment + 5 scenario answers |
| `notebooks/plots/imbalance_class_distribution.png` | Bar chart of training-set class counts + percentages |
| `notebooks/plots/imbalance_baseline_confusion.png` | Majority-class baseline confusion matrix |
| `notebooks/plots/imbalance_std_model_confusion.png` | Standard Logistic Regression confusion matrix |
| `notebooks/plots/imbalance_roc_vs_pr.png` | Side-by-side ROC and PR curves on the synthetic 95/5 dataset |
| `notebooks/plots/imbalance_threshold_sweep.png` | Precision / Recall / F1 vs threshold on synthetic 95/5 |

## 5. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.imbalance_diagnostics import (
    analyze_distribution, majority_baseline,
    evaluate_imbalance_aware,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

# Step 1: diagnose
dist = analyze_distribution(y_train)
print(f"Severity: {dist.severity}, "
      f"minority class {dist.minority_class!r} at "
      f"{dist.minority_proportion:.1%}")

# Step 2: baseline
baseline = majority_baseline(
    X_train, X_test, y_train, y_test,
    positive_class=dist.minority_class,
)
print(f"Baseline At-Risk recall: "
      f"{baseline['positive_class_recall']:.4f}")

# Step 3: real model + full evaluation
my_pipeline = build_pipeline_however_you_want(...)
result = evaluate_imbalance_aware(
    my_pipeline, X_train, X_test, y_train, y_test,
    positive_class=dist.minority_class,
)
print(result['classification_report'])
```

## 6. Reading rules

1. **Always start with `analyze_distribution`.** Before any
   modeling. The severity bucket determines what metrics matter.
2. **Always compute `majority_baseline`.** It's the floor.
   "85% accuracy" means nothing if the baseline gets 85%; it
   means a lot if the baseline gets 60%.
3. **Always inspect the per-class classification report.**
   Headline accuracy is the *least* informative metric on
   imbalanced problems.
4. **Default to stratified everything.** Splits AND CV. Even when
   random would have worked, stratified is the structural
   guarantee against fold accidents.
5. **On extreme imbalance, lead with PR-AUC, not ROC-AUC.**
   ROC-AUC is biased optimistic when TN is huge.
6. **Don't fix what you haven't diagnosed.** This module is
   diagnosis only. Class weights, resampling, threshold
   optimisation — those are interventions, and they should be
   chosen *based on* the diagnostic findings.
