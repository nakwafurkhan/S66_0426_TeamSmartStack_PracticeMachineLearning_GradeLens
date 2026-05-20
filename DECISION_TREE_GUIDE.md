# Decision Tree Classification Guide

This guide accompanies `notebooks/15_training_decision_tree_model.ipynb`
and `src/decision_tree.py`. It explains the choices behind the Decision
Tree model added to the GradeLens project and serves as a reference for
training, tuning, and interpreting Decision Trees on this dataset.

## 1. Why Decision Trees on GradeLens

Decision Trees offer something the other models in this project don't:
**directly readable rules**. On a domain like academic performance
prediction, where teachers and academic counsellors must understand
*why* a student is flagged, a model you can print as a flowchart is
strictly more useful than a high-accuracy black box.

Concrete properties that matter here:

- **No feature scaling** — splits are based on rank order. The fact
  that `Attendance_Percent` lives on 0-100 and `Peer_Score_Given` on
  0-5 doesn't matter to the tree (it does matter for KNN — see
  `KNN_MODEL_GUIDE.md`).
- **Non-linear partitions** — the tree can capture interactions like
  "low attendance AND low peer score → at-risk" without any feature
  engineering.
- **Interpretable predictions** — every prediction traces a root-to-leaf
  path of plain-English rules.
- **Mixed feature types** — numerical features and one-hot categorical
  features coexist naturally.

The tree is not intended to dethrone the Random Forest in `main.py` —
ensembles will always beat a single tree by averaging out variance.
This module adds Decision Tree as a transparent, debuggable model that
complements the rest of the pipeline.

## 2. Pipeline structure (leakage-safe)

```
ColumnTransformer
  ├── passthrough on numerical features
  └── OneHotEncoder on Department
→ DecisionTreeClassifier
```

Helper: `src.decision_tree.build_tree_pipeline(numerical_cols, categorical_cols, ...)`.

Notes:

- **Numerical features are passed through** (no scaling) because trees
  don't care about magnitude — only relative order.
- **Department is one-hot encoded** so the tree doesn't spuriously
  treat the encoded integers as ordinal. `handle_unknown='ignore'`
  protects against unseen categories at prediction time.
- The classifier step is named `'clf'` so `GridSearchCV` can address
  its hyperparameters as `clf__max_depth` / `clf__min_samples_leaf`.

## 3. Why a joint grid over `max_depth × min_samples_leaf`

Each hyperparameter controls a different aspect of complexity:

- `max_depth` caps how *deep* the tree can grow (how many sequential
  questions it can ask).
- `min_samples_leaf` caps how *small* a leaf can get (how confident
  the tree has to be before committing to a region).

These interact. A tree with `max_depth=10` and `min_samples_leaf=1` can
still grow many tiny leaves; the same `max_depth=10` with
`min_samples_leaf=20` cannot. Tuning each in isolation under-explores
the complexity surface.

We search:

| Hyperparameter | Values |
| -------------- | ------ |
| `max_depth` | 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, None |
| `min_samples_leaf` | 1, 2, 5, 10, 20 |

That's 60 cells × 5 CV folds × ~1 ms per tree fit = milliseconds
total on this dataset. The cost of joint tuning is negligible; the
visibility gain (a heatmap that shows which corners of the surface are
viable) is substantial.

## 4. Why `f1_macro` as the scoring metric

The GradeLens target is imbalanced:

| Class | Share |
| ----- | ----- |
| Average | 60.6% |
| High | 22.8% |
| At-Risk | 16.6% |

A model that always predicts `Average` already gets ~60% accuracy.
Optimising on accuracy lets the search converge toward depth values
that protect the majority class at the expense of recall on `At-Risk`
— exactly the class educators most want flagged.

Macro-F1 weights every class equally, so a model that drops `At-Risk`
recall is penalised just as much as one that drops `Average` recall.
That makes the chosen `max_depth` honest about the imbalanced
objective.

## 5. Observed results on GradeLens

| Model                                | Train | Test | Train-test gap | CV mean ± std | Test macro-F1 |
| ------------------------------------ | ----- | ---- | -------------- | ------------- | ------------- |
| Baseline (unconstrained)             | 1.000 | 0.920 | +0.080         | 0.885 ± 0.034 | 0.9054 |
| Tuned (`max_depth=6`, `min_samples_leaf=1`) | 0.965 | 0.930 | +0.035 | 0.915 ± 0.037 | 0.9188 |

Per-class on the test set (tuned model):

| Class    | Precision | Recall | F1 | Support |
| -------- | --------- | ------ | -- | ------- |
| At-Risk  | 1.00 | 0.82 | 0.90 | 17 |
| Average  | 0.91 | 0.98 | 0.94 | 60 |
| High     | 0.95 | 0.87 | 0.91 | 23 |
| Macro avg | 0.95 | 0.89 | 0.92 | 100 |

The intervention is unambiguously beneficial:

- **Test accuracy** went up (0.920 → 0.930).
- **Train-test gap** collapsed (0.080 → 0.035 — a 56% reduction).
- **Macro F1** improved by ~1.3 points on the test set and ~3 points
  on CV (the more robust signal).

## 6. Feature importance and domain sense-check

The fitted tree relies on:

| Feature              | Importance |
| -------------------- | ---------- |
| `Assignments_Avg`    | 66.4% |
| `Peer_Score_Received` | 16.2% |
| `Attendance_Percent` | 14.5% |
| `Peer_Score_Given`   | 2.1% |
| `Department_*` (sum) | 0.8% |

This is *exactly* the ranking a domain expert would predict:

- **Assignments_Avg dominates** — it is the closest proxy to academic
  performance and the strongest signal of the target.
- **Peer_Score_Received and Attendance_Percent both meaningful** —
  engagement and behavioural signals correlate with performance.
- **Peer_Score_Given low** — what a student gives in peer review is
  about their grading style, not their academic standing.
- **Department indicators ≈ 0%** — exactly what we want. Department is
  a fixed enrolment fact, not a behaviour. If the tree had leaned
  heavily on Department it would have suggested either confounded
  grading or a missing covariate that Department was acting as a
  proxy for.

When you see `Assignments_Avg` carrying 66% of the importance, the
right interpretation is **"the model is dominated by the most direct
proxy for the target"**, not **"assignments cause performance"**. The
distinction matters for downstream uses — if you removed
`Assignments_Avg` from the feature set the model would still need to
work, and would likely lean harder on `Attendance_Percent` and the
peer scores.

## 7. File map

| File | Purpose |
| ---- | ------- |
| `src/decision_tree.py` | `build_tree_pipeline`, `evaluate_tree`, `tune_tree`, `feature_importances`, `majority_class_baseline_accuracy` |
| `notebooks/15_training_decision_tree_model.ipynb` | Full assignment walkthrough — 10 sections |
| `notebooks/plots/dt_depth_vs_f1.png` | 1-D depth sweep with best `min_samples_leaf` at each depth |
| `notebooks/plots/dt_joint_heatmap.png` | 2-D grid of CV macro-F1 over `max_depth × min_samples_leaf` |
| `notebooks/plots/dt_baseline_vs_tuned.png` | Before vs. after intervention bar chart |
| `notebooks/plots/dt_tree_visualization.png` | Top levels of the tuned tree as a flowchart |
| `notebooks/plots/dt_feature_importance.png` | Feature importance bar chart |
| `notebooks/plots/dt_confusion_matrix.png` | Confusion matrix on the test set |

## 8. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.decision_tree import (
    build_tree_pipeline, tune_tree, evaluate_tree, feature_importances,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

pipeline = build_tree_pipeline(Config.NUMERICAL_FEATURES,
                               Config.CATEGORICAL_FEATURES)
best_pipeline, results = tune_tree(pipeline, X_train, y_train,
                                   scoring='f1_macro')
metrics = evaluate_tree(best_pipeline, X_train, X_test, y_train, y_test)
print(metrics['classification_report'])
print(feature_importances(metrics['fitted']))
```

## 9. When to revisit defaults

- **For a larger dataset** (say > 50k rows), increase the upper bound
  of `max_depth_values` — the optimal depth typically rises with
  sample size because each leaf can summarise more samples without
  becoming noisy.
- **For a deployed model where At-Risk recall is the priority**,
  consider switching the GridSearchCV scoring to a custom callable
  that weights `At-Risk` recall directly, or set
  `class_weight='balanced'` on the `DecisionTreeClassifier`.
- **If you want to ensemble**, start from this Decision Tree and move
  to `RandomForestClassifier` — same data preprocessing, same
  hyperparameter intuition, much more robust to variance.
