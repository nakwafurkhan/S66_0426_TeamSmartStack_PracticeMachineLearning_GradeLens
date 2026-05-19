# Creating a Baseline Model Using Simple Heuristics Guide

## Table of Contents
1. [What Is a Baseline Model?](#what-is-a-baseline-model)
2. [Why Baselines Matter](#why-baselines-matter)
3. [Types of Baselines](#types-of-baselines)
4. [Classification Baselines](#classification-baselines)
5. [Regression Baselines](#regression-baselines)
6. [How to Compare Baseline and Model](#how-to-compare-baseline-and-model)
7. [When Is a Baseline Good Enough?](#when-is-a-baseline-good-enough)
8. [Common Mistakes](#common-mistakes)

---

## What Is a Baseline Model?

A baseline model is a simple, naive, or heuristic-based predictive strategy used as a reference point.

### The Core Question
**If we used the simplest possible logic, how well would we do?**

Baselines are intentionally unsophisticated:
- Predict the most frequent class
- Predict random labels from the training distribution
- Predict the mean or median of the target
- Apply a single business rule

A baseline does not try to learn rich patterns. It sets the minimum performance threshold that any serious model must beat.

---

## Why Baselines Matter

### 1. They Provide a Performance Floor
Without a baseline, model scores exist in a vacuum. A raw accuracy number means little unless you know what the trivial solution gets.

### 2. They Expose Class Imbalance
A 95% accuracy score can be meaningless if a majority-class baseline already gets 94% accuracy.

### 3. They Can Reveal Data Leakage
If a baseline looks suspiciously strong, the evaluation pipeline may be contaminated.

### 4. They Prevent Over-Engineering
If a simple business rule already performs well, complex modeling may not be justified.

### 5. They Quantify Improvement
Saying "we improved F1 by 12 points over baseline" is far more meaningful than saying "we got 91% accuracy."

---

## Types of Baselines

### Classification Baselines
- Majority class baseline
- Stratified random baseline
- Uniform random baseline
- Simple heuristic rule

### Regression Baselines
- Mean baseline
- Median baseline

### Business Rule Baselines
Sometimes domain knowledge produces a simple rule that is already strong enough to be useful.

Example:
```python
# Predict churn if tenure is very short
return 1 if tenure_months < 3 else 0
```

Heuristics must be derived from training data or domain knowledge, not from test-set observations.

---

## Classification Baselines

### 1. Majority Class Baseline
Predict the most frequent class in the training data for every example.

```python
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
preds = baseline.predict(X_test)
```

### Why It Matters
If 80% of customers do not churn, a model that always predicts "No Churn" gets 80% accuracy without learning anything useful.

### Interpretation
A majority baseline is usually the first bar any classification model should beat.

---

### 2. Stratified Random Baseline
Predict classes randomly, but preserve the training class distribution.

```python
baseline = DummyClassifier(strategy="stratified")
```

### When to Use
Useful as a sanity check. If a model cannot beat stratified random guessing, the pipeline is broken or the signal is very weak.

---

### 3. Uniform Random Baseline
Predict classes with equal probability regardless of frequency.

```python
baseline = DummyClassifier(strategy="uniform")
```

### When to Use
Useful in balanced datasets or as a rough lower bound.

---

### 4. Heuristic Baseline
Use a simple rule based on domain knowledge.

Example:
```python
def heuristic_predict(frame):
    return (frame["tenure"] < 3).astype(int)
```

### Why It Can Be Valuable
A good heuristic can be hard to beat. If your model cannot exceed a well-chosen rule, the issue may be data quality or feature design rather than model choice.

---

## Regression Baselines

### 1. Mean Baseline
Predict the training-set mean for every example.

```python
from sklearn.dummy import DummyRegressor

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
preds = baseline.predict(X_test)
```

### 2. Median Baseline
Predict the training-set median for every example.

```python
baseline = DummyRegressor(strategy="median")
```

### When to Prefer Median
Use the median when the target is skewed or has outliers. The median is more robust than the mean.

---

## How to Compare Baseline and Model

### Use the Same Split
Always evaluate baseline and model on the same train/test split.

### Use the Same Metrics
Do not compare baseline accuracy to model F1 or baseline MSE to model RMSE.

### Example Pattern
```python
baseline.fit(X_train, y_train)
model.fit(X_train, y_train)

baseline_preds = baseline.predict(X_test)
model_preds = model.predict(X_test)

print(accuracy_score(y_test, baseline_preds))
print(accuracy_score(y_test, model_preds))
```

### Classification Metrics
- Accuracy: useful for balanced classes
- Precision: useful when false positives are costly
- Recall: useful when false negatives are costly
- F1-score: useful for imbalanced classes

### Regression Metrics
- MSE: punishes large errors heavily
- MAE: robust and easy to interpret
- R²: variance explained; 0 means baseline-level performance

---

## When Is a Baseline Good Enough?

A baseline can be good enough when:
- The data is weak or noisy
- Class imbalance is severe
- The improvement from a complex model is tiny
- The baseline rule already has strong business value

### Questions to Ask
- Is the improvement statistically meaningful?
- Does it matter to the business?
- Is the gain stable across splits?
- Does the model improve the minority class that matters?

If the answer is mostly no, more complexity may not be justified.

---

## Common Mistakes

### Mistake 1: Skipping the Baseline
Without a baseline, a model score has no context.

### Mistake 2: Fitting on the Full Dataset
Always split first. Fitting the baseline on all data can leak information from the test set.

### Mistake 3: Comparing Different Metrics
Accuracy and F1 are not interchangeable. Keep the comparison consistent.

### Mistake 4: Using Test Data to Design a Heuristic
A heuristic derived from test-set patterns is a form of leakage.

### Mistake 5: Ignoring the Confusion Matrix
A model can look good on accuracy while doing a terrible job on the minority class.

---

## Best Practices

- Split first
- Build a simple baseline before a complex model
- Record baseline metrics alongside model metrics
- Use the same test set for baseline and model
- Inspect class-wise metrics, not just aggregate scores
- Recompute baselines when the dataset changes
- Use the baseline as a gate before model promotion

---

## Example Workflow

1. Split the dataset into train and test
2. Fit the baseline on training data only
3. Evaluate on test data
4. Fit the real model on the same training data
5. Compare metrics side by side
6. Document whether the model meaningfully beats the baseline

---

## Reflection
A baseline model is a reality check. It tells you whether your model is actually learning anything useful, or merely looking clever on paper.

Build simple first. Measure honestly. Improve deliberately.

---

## Related Materials
- `src/baseline_models.py`
- `notebooks/07_baseline_model_using_simple_heuristics.ipynb`
- `NORMALIZING_NUMERICAL_FEATURES_GUIDE.md`
- `FEATURE_TYPE_SELECTION_GUIDE.md`
- `DATA_SPLITTING_GUIDE.md`

---

**Last Updated**: 2024
