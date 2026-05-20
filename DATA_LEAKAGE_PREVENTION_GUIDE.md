# Data Leakage Prevention Guide

This guide accompanies `notebooks/20_leakage_demonstration_and_fix.ipynb`
and `src/leakage_demonstration.py`. Where the existing
`DATA_LEAKAGE_GUIDE.md` (already in the repo) describes leakage
conceptually, this module **demonstrates four distinct leakage
scenarios empirically** on the GradeLens dataset.

## 1. Why a dedicated module

PR #35 added `src/pipeline_workflow.py` to teach the **structural**
correctness of pipelines. This module is its complement: it
**empirically demonstrates the mechanism** by running each leakage
scenario in both leaky and pipeline-safe versions side-by-side, on
identical CV splits, with the same model.

The point is not to set a new accuracy record. The point is to
**make the leakage gap visible** where the lesson predicts it
will be visible — and to be honest where the dataset is too clean
for the gap to express itself.

| Helper | Purpose |
| ------ | ------- |
| `TargetEncoder` (custom) | Small sklearn-compatible target encoder. Built from scratch to avoid the `category-encoders` sklearn-version conflict; replaces each category with the mean of `y` per category. |
| `inject_post_event_target_leak` | Adds a noisy copy of `y` as a column, simulating a feature created after the outcome event. |
| `run_post_event_target_leak_scenario` | Type-1 leak: with vs without the leaky feature. |
| `run_target_encoding_scenario` | Type-2: TargetEncoder fitted on full dataset vs inside Pipeline. |
| `run_feature_selection_scenario` | Type-2: SelectKBest on full dataset (with 8 added noise features) vs inside Pipeline. |
| `run_scaling_scenario` | Type-2: StandardScaler on full dataset vs inside Pipeline. |
| `collect_scenarios` | Runs all four and returns `ScenarioResult` objects. |
| `scenarios_to_dataframe` | Renders the four scenarios into a tidy comparison DataFrame. |

## 2. Why a custom TargetEncoder

The standard `category_encoders.TargetEncoder` has an sklearn
version conflict with this project's pinned sklearn — its `_get_tags`
shim raises `AttributeError`. Rather than pin a different sklearn
version (which would cascade through every other PR's helpers), we
implement a small 30-line `TargetEncoder` that follows the same
contract: `fit(X, y)` learns the per-category mean of `y` codes;
`transform(X)` replaces categories with those means; unknown
categories at transform time fall back to the global mean.

It is sklearn-compatible (inherits from `BaseEstimator` and
`TransformerMixin`), so it composes inside `Pipeline` and
`ColumnTransformer` the same way every other transformer does.

## 3. Why a synthetic post-event feature

Type-1 (target) leakage is the dramatic case the lesson uses to
introduce the concept. GradeLens has no natural post-event feature
— every feature in the dataset (`Attendance_Percent`,
`Peer_Score_Given`, etc.) is legitimately available at prediction
time.

To demonstrate Type-1 leakage we inject a synthetic column
`post_event_outcome_proxy` that is literally `y + small_noise`.
The model trained with this feature included gets 99% CV accuracy
— exactly the artificial inflation the lesson warns about. In
"production" (i.e. when we drop the feature) the model returns to
its honest 93% baseline.

The pipeline cannot prevent this. The problem is *which features
exist*, not *how they're computed*. Domain knowledge is the only
fix — which is why the lesson says target leakage is "conceptually
obvious once you look for it, but requires domain knowledge to
detect."

## 4. Observed results on GradeLens

| Scenario | Leaky CV | Safe CV | Δ CV | Leaky test | Safe test | Δ Test |
| -------- | -------- | ------- | ---- | ---------- | --------- | ------ |
| **Type-1 post-event** | **0.9933** | **0.9261** | **+0.0672** | 0.99 | 0.96 | +0.03 |
| Target encoding before split | 0.9177 | 0.9177 | 0.0000 | 0.96 | 0.96 | 0.00 |
| SelectKBest before split | 0.9177 | 0.9177 | 0.0000 | 0.97 | 0.97 | 0.00 |
| Scaling before split | 0.9287 | 0.9261 | +0.0026 | 0.96 | 0.96 | 0.00 |

What this teaches:

- **Type-1 leakage is dramatic and easy to spot if you measure
  for it.** The "Train ≈ CV ≈ Test, all very high" pattern is
  the canonical signature. We measured it directly.
- **Type-2 preprocessing leakage on clean datasets is small.**
  GradeLens's strong-signal features and low-cardinality
  categorical make the leak's effect on the metric small. This
  is exactly the lesson's "leakage magnitude varies by problem"
  warning.
- **The Pipeline still prevents Type-2 leakage** — we just can't
  *verify* the prevention via the metric. That's why the lesson's
  framing is "structural guarantee," not "measurable inflation."

## 5. The detection methodology

The lesson teaches a quick diagnostic: look at the **train/CV/test
gap pattern**.

| Pattern | Diagnosis |
| ------- | --------- |
| Train > CV ≈ Test | Healthy. Normal overfitting; CV agrees with test. |
| Train ≈ CV ≈ Test, all very high | **Suspected target leakage.** Investigate features. |
| Test >> CV | **Test-set leakage.** Preprocessing was fit on full data. |
| CV mean high, CV std very low | **Suspected leakage.** Real models have some fold-to-fold variation. |

Applied to our scenarios:

| Model | Train | CV | Test | Pattern → Diagnosis |
| ----- | ----- | -- | ---- | ------------------- |
| Leaky (with post-event) | 0.998 | 0.993 ± 0.006 | 0.99 | **All three very high and very close → target leakage** |
| Safe (post-event dropped) | 0.940 | 0.926 ± 0.029 | 0.96 | Train > CV ≈ Test → healthy |

The leaky model's pattern is itself a flag. A well-built realistic
model should not produce three nearly-identical near-perfect
scores; that's the lesson's smell test.

## 6. File map

| File | Purpose |
| ---- | ------- |
| `src/leakage_demonstration.py` | All four scenarios + `TargetEncoder` + `ScenarioResult` |
| `notebooks/20_leakage_demonstration_and_fix.ipynb` | 11-section walkthrough |
| `notebooks/plots/leakage_scenarios_comparison.png` | Two-panel comparison: CV scores leaky vs safe, and inflation gaps |

## 7. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.leakage_demonstration import (
    collect_scenarios, scenarios_to_dataframe,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

results = collect_scenarios(
    X_train, X_test, y_train, y_test,
    Config.NUMERICAL_FEATURES, Config.CATEGORICAL_FEATURES,
)
print(scenarios_to_dataframe(results))
```

## 8. Reading rules

1. **Two distinct leak types, two distinct fixes.** Type-1 (target
   leak) is a feature problem; the fix is to drop the feature.
   Type-2 (preprocessing leak) is an ordering problem; the fix is
   the Pipeline.
2. **Pipelines don't fix Type-1.** Domain knowledge does. The
   notebook is explicit about this.
3. **Honest about magnitude.** On a clean small dataset like
   GradeLens, Type-2 inflations are small. The Pipeline's value
   is structural, not metric-based. Don't try to "prove" the
   Pipeline by measuring inflation — it's not always measurable.
4. **The detection pattern is the smell test.** If train ≈ CV ≈
   test ≈ 0.99 on a non-trivial problem, investigate features for
   post-event proxies. That's a stronger signal than any single
   metric.
5. **Leak surfaces compound.** A pipeline with scaler + imputer +
   encoder + feature-selection + target-encoding has five leak
   surfaces. Each one independently small; the cumulative effect
   can be large.
