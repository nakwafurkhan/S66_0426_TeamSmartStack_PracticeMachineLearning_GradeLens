# Scaling Numerical Features Using StandardScaler Guide

## Table of Contents
1. [Why Scaling Is Necessary](#why-scaling-is-necessary)
2. [What StandardScaler Does](#what-standardscaler-does)
3. [Which Models Need Scaling](#which-models-need-scaling)
4. [Correct Workflow](#correct-workflow)
5. [Scaling Only Numerical Features](#scaling-only-numerical-features)
6. [Using ColumnTransformer](#using-columntransformer)
7. [Common Mistakes](#common-mistakes)
8. [Saving the Scaler](#saving-the-scaler)

---

## Why Scaling Is Necessary

### The Core Problem
Machine learning models often behave badly when numerical features live on very different scales.

Example:
- Attendance_Percent: 0 to 100
- Peer_Score_Given: 0 to 10
- TotalCharges: 0 to 10,000+

If these features are fed directly into scale-sensitive models, larger-magnitude variables can dominate the optimization process even when they are not more important.

### What Scaling Fixes
- Prevents large-value features from overpowering smaller ones
- Makes optimization smoother for gradient-based models
- Improves distance-based model behavior
- Makes coefficients easier to compare in linear models
- Reduces numerical instability

### The Key Principle
**Scaling is not decoration. It is a mathematical requirement for certain algorithms to function properly.**

---

## What StandardScaler Does

StandardScaler standardizes each feature independently using:

$$\text{Scaled Value} = \frac{x - \mu}{\sigma}$$

Where:
- $x$ is the original value
- $\mu$ is the feature mean
- $\sigma$ is the feature standard deviation

### Result
After scaling:
- Mean is approximately 0
- Standard deviation is approximately 1
- Each feature becomes dimensionless and comparable

### Intuition
A value of 1.0 means one standard deviation above the mean. A value of -1.0 means one standard deviation below the mean.

---

## Which Models Need Scaling

### Usually Benefit from Scaling
- Logistic Regression
- Linear Regression with regularization
- Support Vector Machines
- k-Nearest Neighbors
- Neural Networks
- PCA

### Usually Do Not Require Scaling
- Decision Trees
- Random Forest
- Gradient Boosting

Tree-based methods split on thresholds, so they are mostly scale-invariant. Even then, scaling can still help with consistency in mixed pipelines.

---

## Correct Workflow

### Sacred Rule
**Split first. Fit StandardScaler on training data only. Transform test data using the fitted scaler.**

### Wrong Way
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # WRONG: uses full dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

### Why It Is Wrong
- Test data statistics influenced the transformation
- The model indirectly sees information from the holdout set
- Evaluation becomes less honest

### Right Way
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Why It Is Right
- Training data is used to learn the scaler parameters
- Test data is only transformed, never fitted
- The train-test boundary stays clean

---

## Scaling Only Numerical Features

### What to Scale
Only numerical features should be standardized.

Typical examples from this dataset:
- `Attendance_Percent`
- `Peer_Score_Given`
- `Peer_Score_Received`
- `Assignments_Avg`

### What Not to Scale
- Categorical features
- Target column
- Raw IDs
- One-hot encoded columns

### Selective Scaling Pattern
```python
X_train_num = X_train[NUMERICAL_FEATURES]
X_test_num = X_test[NUMERICAL_FEATURES]

scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train_num)
X_test_num_scaled = scaler.transform(X_test_num)
```

### Why Categorical Features Stay Separate
Categorical values are labels, not quantities. Scaling them introduces meaningless distances and can distort interpretation.

---

## Using ColumnTransformer

### Recommended Production Pattern
Combine scaling and encoding in a single preprocessing object.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERICAL_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
    ]
)

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression())
])
```

### Why This Is Better
- Clear separation of concerns
- Repeatable training and inference
- Lower leakage risk
- Easier deployment
- Less manual preprocessing code

---

## Common Mistakes

### Mistake 1: Scaling Before Splitting
```python
# WRONG
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

### Mistake 2: Calling fit_transform on Train and Test
```python
# WRONG
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)
```

### Mistake 3: Scaling Categorical Features
```python
# WRONG
scaler.fit_transform(df[["Department"]])
```

### Mistake 4: Forgetting to Save the Scaler
If you deploy a model without saving the fitted scaler, inference will not match training.

### Mistake 5: Refitting During Inference
Never call fit on new production data. Use transform only.

---

## Saving the Scaler

### Why Saving Matters
The fitted scaler contains training statistics. These must be reused exactly in production.

### Save
```python
import joblib
joblib.dump(scaler, "models/standard_scaler.pkl")
```

### Load
```python
scaler = joblib.load("models/standard_scaler.pkl")
X_new_scaled = scaler.transform(X_new)
```

### Production Rule
**If the scaler changes between training and inference, the model no longer sees the same feature space.**

---

## Verification

After scaling, check:
- Means are approximately 0
- Standard deviations are approximately 1
- Categorical columns were not transformed by StandardScaler

```python
print(X_train_scaled.mean(axis=0))
print(X_train_scaled.std(axis=0))
```

Small floating-point deviations are normal.

---

## Best Practices

- Always split before scaling
- Use pipelines whenever possible
- Scale only numerical features
- Keep categorical features separate
- Save the fitted scaler with the model
- Verify mean and variance after scaling
- Never refit on test or production data
- Document your preprocessing decisions

---

## Reflection
Scaling is not about beautifying numbers. It is about preserving mathematical integrity in optimization-based models.

If your model depends on distances or gradients, scale your features. If your model is tree-based, scaling may not be required. In all cases, respect the train-test boundary.

---

## Related Materials
- `src/scaling_numerical_features.py`
- `src/feature_engineering.py`
- `notebooks/05_scaling_numerical_features_using_standard_scaler.ipynb`
- `FEATURE_TYPE_SELECTION_GUIDE.md`
- `DATA_SPLITTING_GUIDE.md`

---

**Last Updated**: 2024
