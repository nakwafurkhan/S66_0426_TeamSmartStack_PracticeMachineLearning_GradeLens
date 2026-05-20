# K-Nearest Neighbours (KNN) Classification Guide

This guide accompanies `notebooks/13_training_knn_classification_model.ipynb`
and `src/knn_model.py`. It explains the choices behind the KNN model
added to the GradeLens project: predicting a student's
`Performance_Category` (`High`, `Average`, `At-Risk`) from attendance,
peer scores, assignment averages, and department.

## 1. Why KNN here

KNN is an **instance-based, non-parametric** classifier. It memorises the
training set and answers each query by polling the K closest training
points. It encodes a single, transparent assumption:

> Similar inputs should produce similar outputs.

On the GradeLens dataset this is a defensible assumption — students with
similar attendance, peer reviews, and assignment averages plausibly fall
in the same performance band — and KNN is small enough that every
prediction is fully explainable by pointing to the K training students
that drove it.

This module is **not** intended to replace the Random Forest classifier
in `main.py`. It serves as a transparent, distance-based "baseline-plus"
that gives us a second view of the data and confirms that the learned
signal is genuinely local.

## 2. Pipeline structure (leakage-safe)

```
ColumnTransformer
  ├── StandardScaler on numerical features
  └── OneHotEncoder on categorical features
→ KNeighborsClassifier
```

Helper: `src.knn_model.build_knn_pipeline(numerical_cols, categorical_cols)`.

### Why scaling is non-negotiable

KNN's only mechanism for "similarity" is distance in feature space. In
this dataset the numerical features live on very different ranges:

| Feature              | Range  |
| -------------------- | ------ |
| `Attendance_Percent` | 0–100  |
| `Assignments_Avg`    | 0–100  |
| `Peer_Score_Given`   | 0–5    |
| `Peer_Score_Received`| 0–5    |

A one-unit difference in `Attendance_Percent` contributes ~400× more to
the squared Euclidean distance than a one-unit difference in either peer
score. Without scaling, the peer-review signal effectively disappears.
`StandardScaler` puts every numerical feature on a (mean=0, std=1)
footing so each feature gets a fair contribution.

### Why scaling lives inside the Pipeline

Fitting the scaler on the full dataset — or on the concatenation of
train+test — leaks information about the test distribution into the
training process. By making the scaler the first step of an sklearn
`Pipeline`, `pipeline.fit(X_train, y_train)` fits the scaler on
`X_train` only, and `pipeline.predict(X_test)` reuses the same fitted
scaler. `GridSearchCV` inherits this safety — each CV fold re-fits the
scaler on its own training slice.

### Categorical handling

`Department` is one-hot encoded inside the `ColumnTransformer`. We use
`handle_unknown="ignore"` so an unseen department at prediction time
becomes an all-zero indicator row instead of raising. The one-hot
columns end up on a `{0, 1}` scale, which is naturally compatible with
the standard-scaled numerical features.

## 3. Hyperparameter selection

Helper: `src.knn_model.tune_knn(pipeline, X_train, y_train,
k_values=range(1, 31), cv=5, scoring='f1_macro')`.

### Choosing the search space

We sweep K from 1 to 30. On a training set of 400 students this comfortably
spans the underfitting / overfitting regimes — K=1 is pure memorisation,
K=30 averages over ~7.5% of the training set.

### Choosing the scoring metric

We optimise **macro-F1**, not accuracy. The target is imbalanced
(`Average` is ~60% of the data) so a model that always predicts
`Average` already gets 60% accuracy — which would dominate K-selection
toward larger K simply because the majority-class prediction stabilises
faster. Macro-F1 forces the search to value performance on the minority
classes (`At-Risk`, `High`) equally.

### Cross-validation discipline

`GridSearchCV` uses **5-fold stratified CV on the training set only**.
The test set is never consulted during K-selection. This is the only
honest way to choose K — using the test set to pick a hyperparameter
turns the test set into a second validation set and stops being a
held-out estimate of generalisation.

### Interpreting the K-vs-F1 plot

The notebook produces a plot of train macro-F1 and CV macro-F1 against K:

- **Left edge (small K)** — train F1 close to 1.0, CV F1 lower. The
  train-CV gap is overfitting.
- **Right edge (large K)** — both curves drop together. The
  neighbourhood is so wide the model under-fits.
- **Peak of the CV curve** — the K we ship.

Plotting both curves is non-negotiable for KNN: it makes the
bias–variance trade-off visible and gives an honest answer to the
question "is the model overfitting or underfitting?"

## 4. Evaluation

Helper: `src.knn_model.evaluate_knn(model, X_test, y_test)`.

We report, on the held-out test set:

- Accuracy
- Macro-averaged precision, recall, F1
- Per-class classification report
- Confusion matrix

The per-class breakdown matters far more than the headline accuracy. On
an imbalanced 3-class problem, accuracy can be propped up by the
majority class. The per-class F1 in the notebook (At-Risk ≈ 0.97,
Average ≈ 0.96, High ≈ 0.91) is the real signal that the model is
genuinely useful for flagging at-risk students.

## 5. Baseline comparison

Helper: `src.knn_model.majority_class_baseline(X_train, y_train, X_test, y_test)`.

The baseline is `DummyClassifier(strategy="most_frequent")`, which
predicts `Average` for every student. On the test set its accuracy
is ~0.60 and its macro-F1 is ~0.25. KNN's macro-F1 of ~0.95 represents
a +0.70 improvement — a clear and decisive win on the metric that
matters for imbalanced classification.

## 6. Is KNN appropriate for GradeLens?

Yes, in this size/dimensionality regime:

- **Sample size**: 500 rows. Inference cost is trivial.
- **Dimensionality**: 4 numerical + a handful of one-hot indicators for
  Department. Well below the ~20-feature threshold where the curse of
  dimensionality starts to bite.
- **Local structure**: similar input features → similar performance
  category is a plausible assumption for this domain.
- **Interpretability**: every prediction is explainable by pointing to
  the K nearest students in the training set, which is useful feedback
  for educators.

### When KNN would stop being appropriate

- **More features** (~60+ informative + irrelevant). At that point
  Euclidean distance loses discriminative power and even the "nearest"
  training point isn't meaningfully closer than the average point.
  Dimensionality reduction (feature selection, PCA) becomes mandatory,
  and a tree-based model usually wins outright.
- **Larger dataset** (millions of rows). KNN inference is O(N · d) per
  query. Production latency budgets typically cannot absorb that;
  approximate-nearest-neighbour indices (e.g. `faiss`, `annoy`, `scann`)
  are required to stay sub-linear.
- **Extrapolation needs**. KNN's predictions are bounded by the labels
  already in the training set — if the grading policy changes mid-year,
  the model must be retrained on fresh labels.

## 7. File map

| File                                                                     | Purpose                                                                |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `src/knn_model.py`                                                       | Reusable pipeline builder, K-tuner, evaluator, baseline helper         |
| `notebooks/13_training_knn_classification_model.ipynb`                   | Full walkthrough: data → pipeline → K-tuning → evaluation → comparison |
| `notebooks/plots/knn_k_vs_f1.png`                                        | Train vs. CV macro-F1 against K (bias–variance diagnostic)             |
| `notebooks/plots/knn_confusion_matrix.png`                               | Confusion matrix at best K                                             |
| `notebooks/plots/knn_vs_baseline.png`                                    | KNN vs. majority-class baseline across all four metrics                |

## 8. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.knn_model import (
    build_knn_pipeline,
    tune_knn,
    evaluate_knn,
    majority_class_baseline,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]

splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

pipeline = build_knn_pipeline(Config.NUMERICAL_FEATURES,
                              Config.CATEGORICAL_FEATURES)
best_pipeline, cv_results = tune_knn(pipeline, X_train, y_train,
                                     k_values=range(1, 31),
                                     scoring='f1_macro')

knn_metrics = evaluate_knn(best_pipeline, X_test, y_test)
baseline    = majority_class_baseline(X_train, y_train, X_test, y_test)
```
