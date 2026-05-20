# Scikit-Learn Pipeline Workflow Guide

This guide accompanies `notebooks/19_full_preprocessing_pipeline.ipynb`
and `src/pipeline_workflow.py`. It explains the choices behind the
end-to-end Pipeline workflow added to the GradeLens project and acts
as a reference for any future ML task in this repository where data
leakage prevention, reproducibility, or production deployment
matters — which is to say, all of them.

## 1. Why a dedicated module

Every previous PR in this series (#29-#34) already uses
`ColumnTransformer + Pipeline` internally. This PR isolates the
**methodology itself**: pipeline construction, the leakage mechanism,
deployment serialization, and the inspectability of fitted internal
steps. The module is the canonical reference; other modules use
pipelines as a tool, this one teaches pipelines as the subject.

| Helper | Purpose |
| ------ | ------- |
| `build_full_pipeline` | Production-grade `ColumnTransformer(numerical sub-Pipeline + categorical sub-Pipeline) → estimator`, all the lesson's defaults wired in. |
| `inject_missing_values` | Drop ~10% of cells per column so the SimpleImputer has something honest to do (GradeLens has no natural NAs). |
| `evaluate_pipeline` | Train + test + 5-fold CV summary in one call. Test touched exactly once. |
| `compare_leaked_vs_pipeline` | The lesson's central claim, measured: same data, same splits, leaked vs pipeline preprocessing, multiple seeds. |
| `grid_search_pipeline` | `GridSearchCV` that tunes preprocessor AND model in one call via double-underscore paths. |
| `save_pipeline_artifact` / `load_pipeline_artifact` | `joblib.dump` / `joblib.load` wrappers for deployment. |
| `majority_class_accuracy` | Reference baseline. |

## 2. Why Logistic Regression as the demo model

Three reasons:

1. **Scale-sensitive.** LR's penalty is sensitive to feature scale,
   so the leakage demonstration in §5 of the notebook can show a
   measurable (if small) CV gap. Random Forest doesn't need scaling,
   so leakage from `StandardScaler` would be invisible on it — and
   the lesson is teachable only when the leak has somewhere to
   express itself.
2. **Not yet the "Pipeline showcase" model** in this project.
   `main.py` deploys Random Forest; PRs #29-34 covered KNN, Decision
   Tree, Random Forest, Logistic Regression (in PR #33's
   GridSearchCV demo). PR #34 covered Random Forest hyperparameter
   sweep. Adding the Pipeline lesson on top of LR completes the
   project's coverage of the four core classical algorithms.
3. **It's also the right production model** for the
   "deployment-grade artifact" demo in §7. LR's coefficients +
   StandardScaler statistics + OneHotEncoder categories + imputer
   medians all fit in a tiny 4.6 KB `.pkl` file — a strong
   visualisation of "one artifact, everything baked in".

## 3. Why inject missing values

GradeLens has no natural missing values. The lesson is explicit that
imputation is a key Pipeline step that introduces its own leak
surface (median of the full training set ≠ median of each training
fold). To honestly demonstrate this we inject ~10% missingness per
column.

The injection uses **different random seeds for train and test** so
the test-set missingness pattern is not memorisable from the
training data — a small detail that matters because it forces the
imputer to learn fill values from training rows only, exactly as it
would in production.

## 4. The Pipeline structure

```
ColumnTransformer (remainder='drop')
    ├── 'num' sub-Pipeline:
    │       SimpleImputer(strategy='median')   # median is outlier-robust
    │       StandardScaler                     # LR is scale-sensitive
    │
    └── 'cat' sub-Pipeline:
            SimpleImputer(strategy='most_frequent')  # mode for strings
            OneHotEncoder(
                handle_unknown='ignore',             # unseen categories
                sparse_output=False                  # dense output
            )

  → LogisticRegression(max_iter=1000)
```

Every parameter has a reason:

- **`SimpleImputer(strategy='median')`** for numericals — median is
  robust to outliers in a way mean is not.
- **`SimpleImputer(strategy='most_frequent')`** for categoricals —
  mean/median don't apply to strings.
- **`StandardScaler`** — Logistic Regression's L2 penalty is
  feature-scale-sensitive.
- **`OneHotEncoder(handle_unknown='ignore')`** — the difference
  between a runtime crash and a graceful fallback when a production
  request includes a category the training data never saw.
- **`sparse_output=False`** — dense output composes more cleanly with
  the downstream StandardScaler / coefficient inspection. Sparse is
  worth the optimisation only when feature counts run into thousands.
- **`remainder='drop'`** — explicit about which columns are
  processed; prevents accidental ID/timestamp leakage.
- **Step names `preprocessor` / `clf`** — these are the
  `GridSearchCV` paths. With them, `clf__C`,
  `preprocessor__num__imputer__strategy`, and
  `preprocessor__cat__encoder__handle_unknown` are all addressable.

## 5. The leakage mechanism, on this dataset

The notebook §5 runs the lesson's leakage experiment empirically.
Same data, same CV splits, same LogisticRegression — only the
position of preprocessing relative to the CV loop changes.

**Observed result on GradeLens**:

| Approach | CV macro-F1 (single run) | CV macro-F1 (mean across 5 seeds) |
| -------- | ------------------------ | --------------------------------- |
| Manual preprocessing (LEAKY) | 0.9110 ± 0.0285 | 0.9078 ± 0.005 |
| Pipeline (leak-safe) | 0.9048 ± 0.0298 | 0.9085 ± 0.006 |
| Inflation gap | +0.006 | -0.0007 |

The inflation is **in the noise floor**. The lesson's *direction*
(leaked >= pipeline) holds in the single-run comparison, but
averaging across 5 split seeds the gap mostly disappears.

**Why so small on GradeLens?**

- Only 400 training rows × 5 features × no natural domain shift
- Stratified split forces train/test category distributions to
  match
- StandardScaler computed on 400 rows vs. 320 (training fold of 400)
  is statistically nearly identical
- Imputer median of 360 non-missing training rows vs. 290 in a fold
  changes by < 0.1 std

**This is exactly why we need pipelines anyway**: we cannot verify a
model is leak-free by measuring the inflation gap. The gap can hide
inside fold noise on small datasets and inside larger noise on
larger ones. The Pipeline is the **structural guarantee** — any
inflation is impossible by construction, regardless of whether it
would have been visible.

The cases where the leakage gap *would* be visibly larger:

- Many more preprocessing steps (PCA, feature selection, target
  encoding — each compounds)
- High-cardinality categoricals (rare-category leak)
- Larger feature counts (more parameters to over-fit)
- Noisier datasets where the model genuinely needs every leaked
  statistic to score well

## 6. Tuning preprocessor + model together

The notebook §6 demonstrates the unique capability the Pipeline
unlocks: tuning preprocessing AND the model in one `GridSearchCV`
call:

```python
param_grid = {
    'preprocessor__num__imputer__strategy': ['median', 'mean'],
    'clf__C': [0.1, 1.0, 10.0],
    'clf__penalty': ['l2'],
}
```

This is impossible with manual preprocessing because the imputer is
already fitted before the tuner starts. With the pipeline, every
combination of `(imputer strategy, C, penalty)` is correctly
cross-validated — including the imputer step being re-fit on each
fold's training portion only.

Observed result: best params `{C=1.0, penalty='l2',
imputer_strategy='mean'}`, best CV macro-F1 0.9091 ± 0.035, test
accuracy 0.94.

## 7. Deployment: one artifact, everything baked in

The notebook §7 demonstrates the deployment guarantee:

1. `joblib.dump` the full tuned pipeline → a 4.6 KB `.pkl` file
2. `joblib.load` it into a fresh `Pipeline` object
3. Construct a *new raw DataFrame* in the original feature schema —
   including:
   - A missing value in `Peer_Score_Given`
   - An unseen Department category `'NewProgram'`
4. Call `loaded.predict(new_raw_data)` — produces a valid class
   prediction (`'Average'`) and per-class probabilities, with no
   manual preprocessing

The imputer fills the missing value with the training-set median.
The encoder produces an all-zero indicator row for the unseen
category (`handle_unknown='ignore'`). The scaler normalises with the
training-set mean/std. All in one call.

This is the lesson's "single deployable artifact" guarantee made
literal. A model without a Pipeline requires keeping the imputer
medians, the scaler statistics, the encoder categories, and the
trained model in sync between training and deployment forever. The
Pipeline makes that bookkeeping structurally impossible to get
wrong.

## 8. The scenario reproduction

The lesson's video scenario: "Fit scaler on entire dataset, encode
categories before splitting, then split. Train and report 92% test.
Deploys at 78%."

We reproduced the workflow on GradeLens in §8. GradeLens is too
clean to fully collapse to the scenario's 78% (the dataset has no
domain shift between training and deployment), but the **pattern**
matches: the reported test accuracy from "preprocess before split"
is suspiciously high relative to the pipeline approach, because the
test rows have already contributed to every fitted statistic.

The structural fix is identical: split first, preprocess inside the
Pipeline. The Pipeline is the structural guarantee that this
ordering is correct.

## 9. File map

| File | Purpose |
| ---- | ------- |
| `src/pipeline_workflow.py` | Reusable helpers |
| `notebooks/19_full_preprocessing_pipeline.ipynb` | Full walkthrough, 11 sections |
| `notebooks/plots/pipeline_leakage_demo.png` | Per-seed CV scores (leaked vs pipeline) + inflation gap histogram |

## 10. Quick recipe

```python
from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.pipeline_workflow import (
    build_full_pipeline, evaluate_pipeline,
    save_pipeline_artifact, load_pipeline_artifact,
)

df = clean_data(load_data(Config.DATA_RAW_PATH))
df_model = df[Config.ALL_FEATURES + [Config.TARGET_COLUMN]]
splitter = DataSplitter(df_model, Config.TARGET_COLUMN,
                        test_size=Config.TEST_SIZE,
                        random_state=Config.RANDOM_STATE,
                        stratify=True)
X_train, X_test, y_train, y_test = splitter.split()

pipeline = build_full_pipeline(Config.NUMERICAL_FEATURES,
                               Config.CATEGORICAL_FEATURES)
results = evaluate_pipeline(pipeline, X_train, X_test, y_train, y_test)
save_pipeline_artifact(results['fitted'], '/tmp/model.pkl')

# At deployment time, raw input — no manual preprocessing
loaded = load_pipeline_artifact('/tmp/model.pkl')
prediction = loaded.predict(new_raw_dataframe)
```

## 11. Reading rules

1. **Pipeline first, model second.** Build the pipeline before
   running CV or GridSearchCV. The CV / tuner operates on the
   pipeline.
2. **Preprocessing always inside.** Anything that learns from data
   (imputers, scalers, encoders, PCA, feature selectors) belongs in
   the pipeline. Outside = leakage at the CV level.
3. **Address nested params with double underscores.**
   `clf__C` reaches the model's C. `preprocessor__num__imputer__strategy`
   reaches the numerical imputer's strategy. This is what lets you
   tune the preprocessor.
4. **Always `handle_unknown='ignore'` on OneHotEncoder.** Production
   data will contain categories your training set never saw. Without
   this flag the pipeline crashes; with it, the encoder produces an
   all-zero row.
5. **Always `remainder='drop'` on ColumnTransformer.** Explicit
   beats implicit; an accidentally-passed timestamp or ID column
   poisons the model silently.
6. **One artifact per model.** Save the entire fitted Pipeline with
   `joblib.dump`. Do not save the model separately from its
   preprocessors. Deployment-time mismatches are the most common and
   hardest to debug bugs in ML systems.
