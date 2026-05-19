# Normalizing Numerical Features Using MinMaxScaler Guide

## Table of Contents
1. [What Is Normalization?](#what-is-normalization)
2. [Why Normalize Features?](#why-normalize-features)
3. [MinMaxScaler vs StandardScaler](#minmaxscaler-vs-standardscaler)
4. [When to Use MinMaxScaler](#when-to-use-minmaxscaler)
5. [Correct Workflow](#correct-workflow)
6. [Handling Outliers](#handling-outliers)
7. [Using ColumnTransformer](#using-columntransformer)
8. [Saving the Scaler](#saving-the-scaler)

---

## What Is Normalization?

Normalization rescales numerical features into a bounded interval, usually [0, 1]. It keeps the relative spacing between values but compresses them into a consistent numeric range.

### Formula
$$
\text{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}
$$

Where:
- $x$ is the original value
- $x_{min}$ is the minimum value in the training data
- $x_{max}$ is the maximum value in the training data

### What This Means
- Minimum training value becomes 0
- Maximum training value becomes 1
- Other values fall proportionally between them

### Core Idea
Normalization does not change the ordering of values. It changes the scale.

---

## Why Normalize Features?

### The Problem of Different Scales
If one feature ranges from 0 to 1 and another ranges from 0 to 100,000, the larger feature can dominate algorithms that depend on distance, magnitude, or gradients.

### What Normalization Improves
- Distance calculations in kNN and clustering
- Gradient stability in neural networks
- Convergence behavior in optimization-based models
- Bounded input expectations in some algorithms

### What It Does Not Do
Normalization does not create new information. It only changes how existing information is represented numerically.

---

## MinMaxScaler vs StandardScaler

### StandardScaler
- Centers data around mean = 0
- Scales by standard deviation
- Output is unbounded
- Good general-purpose scaling option

### MinMaxScaler
- Scales data into a fixed range, usually [0, 1]
- Preserves the shape of the original distribution
- Highly sensitive to outliers
- Useful when bounded inputs are preferred

### Summary Table

| Aspect | StandardScaler | MinMaxScaler |
|---|---|---|
| Centering | Mean = 0 | No centering by default |
| Range | Unbounded | Bounded |
| Distribution | Re-centered | Shape preserved |
| Outlier Sensitivity | Moderate | High |
| Best Use | General-purpose scaling | Bounded inputs required |

---

## When to Use MinMaxScaler

### Good Use Cases
- k-Nearest Neighbors
- k-Means clustering
- Support Vector Machines with distance-based kernels
- Neural networks
- PCA
- Gradient-based optimization methods

### Usually Not Necessary
- Decision Trees
- Random Forest
- Gradient Boosting
- Other threshold-based tree models

### Practical Rule
If the algorithm depends on distances, gradients, or bounded activations, normalization often helps.

---

## Correct Workflow

### Sacred Rule
**Split first. Fit MinMaxScaler on training data only. Transform test data using the fitted scaler.**

### Wrong Way
```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)  # WRONG: uses full dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

### Why It Is Wrong
- Test data influences the min and max values
- Training transformations leak information from holdout data
- Evaluation becomes artificially optimistic

### Right Way
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Why It Is Right
- Training data alone determines the scaling parameters
- Test data is transformed, not fitted
- The process matches production behavior

### Important Note
Some test values may fall outside [0, 1] if they exceed the training min or max. That is expected and correct.

---

## Handling Outliers

### The Problem
MinMaxScaler is very sensitive to outliers. A single extreme value can compress most of the data into a tiny interval near 0.

### Example
If the data is:
- 100, 200, 300, 400, 500, 600, 700, 800, 900, 50,000

Then the outlier stretches the range so much that most values end up squeezed together.

### What To Do
1. Cap or remove outliers
2. Apply a log transform before normalization
3. Use RobustScaler instead when outliers are severe
4. Fall back to StandardScaler if bounded values are not required

### Example of Capping
```python
upper_limit = X_train['AccountBalance'].quantile(0.95)
X_train['AccountBalance'] = X_train['AccountBalance'].clip(upper=upper_limit)
X_test['AccountBalance'] = X_test['AccountBalance'].clip(upper=upper_limit)
```

### Example of Log Transform
```python
import numpy as np
X_train['AccountBalance_log'] = np.log1p(X_train['AccountBalance'])
X_test['AccountBalance_log'] = np.log1p(X_test['AccountBalance'])
```

---

## Using ColumnTransformer

### Recommended Pattern
Use ColumnTransformer to normalize numerical features and encode categorical features together.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer(
    transformers=[
        ("num", MinMaxScaler(), NUMERICAL_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
    ]
)

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])
```

### Why This Is Better
- No leakage by design
- Cleaner and more reproducible
- Easier to deploy
- Preprocessing is consistent across training and inference

---

## Scaling Only Numerical Features

### What to Normalize
Typical numerical features in this dataset may include:
- Attendance_Percent
- Peer_Score_Given
- Peer_Score_Received
- Assignments_Avg

### What Not to Normalize
- Categorical features
- Target variable
- ID columns
- Raw timestamps

### Selective Normalization Pattern
```python
X_train_num = X_train[NUMERICAL_FEATURES]
X_test_num = X_test[NUMERICAL_FEATURES]

scaler = MinMaxScaler()
X_train_num_scaled = scaler.fit_transform(X_train_num)
X_test_num_scaled = scaler.transform(X_test_num)
```

---

## Verifying Normalization

After normalization, check that the training data has min = 0 and max = 1 for each normalized feature.

```python
print(X_train_num_scaled.min(axis=0))
print(X_train_num_scaled.max(axis=0))
```

### Expected Result
- Minimums approximately 0
- Maximums approximately 1
- Tiny floating-point deviations are normal

### For Test Data
Values may exceed 1.0 or fall below 0.0 if test examples lie outside the training range. Do not refit the scaler.

---

## Saving the Scaler

### Why Save It
The fitted MinMaxScaler contains the min/max values learned from training data. Those must be reused in production.

### Save
```python
import joblib
joblib.dump(scaler, "models/minmax_scaler.pkl")
```

### Load
```python
scaler = joblib.load("models/minmax_scaler.pkl")
X_new_scaled = scaler.transform(X_new)
```

### Production Rule
Never call fit or fit_transform on new data during inference. Use transform only.

---

## Common Mistakes

### Mistake 1: Normalizing Before Splitting
This leaks test statistics into training.

### Mistake 2: Normalizing Categorical Features
Scaling categories makes no semantic sense.

### Mistake 3: Ignoring Outliers
A single extreme value can ruin the usefulness of MinMaxScaler.

### Mistake 4: Refitting on New Data
Inference data must use the exact scaler learned during training.

### Mistake 5: Forgetting to Save the Scaler
Without the fitted scaler, production scaling becomes inconsistent.

---

## Best Practices

- Always split before normalization
- Scale only numerical features
- Use pipelines whenever possible
- Inspect outliers before choosing MinMaxScaler
- Save the fitted scaler with the model
- Document scaling decisions clearly
- Verify the output range after scaling
- Keep the train-test boundary strict

---

## Reflection
Normalization is not about making numbers look nicer. It is about placing features into a consistent bounded range so scale-sensitive algorithms can learn effectively.

Use MinMaxScaler when bounded inputs are helpful and outliers are not extreme. Avoid it when outliers dominate the data or when the model is tree-based and scale-invariant.

Always respect the train-test boundary. Always save the fitted scaler. Always think about what the model will see in production.

---

## Related Materials
- `src/normalizing_numerical_features.py`
- `notebooks/06_normalizing_numerical_features_using_minmax_scaler.ipynb`
- `SCALING_NUMERICAL_FEATURES_GUIDE.md`
- `FEATURE_TYPE_SELECTION_GUIDE.md`
- `DATA_SPLITTING_GUIDE.md`

---

**Last Updated**: 2024
