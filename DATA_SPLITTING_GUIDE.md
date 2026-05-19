# Data Splitting and Leakage Prevention Guide

## Purpose

Before a model can be trusted, it must be evaluated on data it has never seen before. If you train and evaluate on the same dataset, you are not measuring learning—you are measuring memorization.

**Key Principle: Split first. Fit transformations only on training data. Never allow test data statistics to influence preprocessing.**

## Why Data Splitting Is Essential

Machine learning models are designed to **generalize** — to perform well on unseen data.

### The Problem: Evaluating on Training Data
- Model may memorize patterns instead of learning generalizable features
- Overfitting goes undetected
- Performance metrics appear artificially high
- Real-world deployment performance collapses

### The Solution: Train-Test Separation
- **Training Set (70-80%)**: Used to fit model parameters
- **Testing Set (20-30%)**: Used for final evaluation only
- Test set acts as a proxy for production/future data
- If test performance is strong → evidence of generalization
- If it drops compared to training → evidence of overfitting

## Standard Train-Test Split

### Basic Split (Non-Stratified)
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,          # 20% for testing
    random_state=42         # Reproducibility
)
```

### Stratified Split (Recommended for Classification)
```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y              # Preserve class distribution
)
```

**Why stratify?**
- Without stratification: If 10% of data is positive, random split might produce 12% in train, 5% in test
- With stratification: Both train and test maintain the same 10% positive rate
- Essential for imbalanced classification problems

## The Sacred Rule: Split Before Fitting

### ❌ WRONG (Causes Data Leakage)
```python
# Fitting scaler on ENTIRE dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Uses test data statistics!

# Then splitting
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

**Why it's wrong**: Test data statistics influenced the transformation fitting.

### ✓ CORRECT (Prevents Data Leakage)
```python
# Split first
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Then fit transformations ONLY on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)    # Fit on train only
X_test_scaled = scaler.transform(X_test)          # Transform using train params
```

**Why it's right**: Test data never influences transformation fitting.

## Common Data Leakage Mistakes

### Mistake 1: Scaling Before Splitting
```python
# ❌ WRONG
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

### Mistake 2: Feature Selection on Full Dataset
```python
# ❌ WRONG
selected_features = select_k_best(X, y, k=10)
X_train, X_test, y_train, y_test = train_test_split(X[selected_features], y)
```

### Mistake 3: Oversampling Before Splitting
```python
# ❌ WRONG - Minority samples may appear in both sets
X_resampled, y_resampled = SMOTE().fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled)
```

**Correct approach**:
```python
# ✓ CORRECT
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_train_resampled, y_train_resampled = SMOTE().fit_resample(X_train, y_train)
# Only training data is resampled
```

### Mistake 4: Random Splitting for Time-Series Data
```python
# ❌ WRONG - Violates temporal order
X_train, X_test, y_train, y_test = train_test_split(X_time_series, y_time_series)
```

**Correct approach**:
```python
# ✓ CORRECT - Chronological order
df = df.sort_values('date')
split_point = int(len(df) * 0.8)
train_df = df.iloc[:split_point]
test_df = df.iloc[split_point:]
```

### Mistake 5: Using Test Set During Hyperparameter Tuning
```python
# ❌ WRONG - Test set contaminated
best_model = grid_search(model, params, X_train, y_train, cv_data=X_test)
```

**Correct approach**:
```python
# ✓ CORRECT - Only training data used for tuning
X_train, X_test, y_train, y_test = train_test_split(X, y)
best_model = GridSearchCV(model, params, cv=5)
best_model.fit(X_train, y_train)
# Test set used only for final evaluation
```

## Cross-Validation (For Model Selection, Not Final Evaluation)

Cross-validation splits training data into multiple folds:
- Trains and validates multiple times
- Produces more stable performance estimate
- Used for hyperparameter tuning and model selection
- **Does NOT replace the test set**

### Proper Workflow
```python
# 1. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 2. Use cross-validation for hyperparameter tuning (within training data)
clf = GridSearchCV(
    RandomForestClassifier(),
    param_grid={'n_estimators': [50, 100, 200]},
    cv=5  # 5-fold cross-validation on training data
)
clf.fit(X_train, y_train)

# 3. Final evaluation ONLY on held-out test set
test_score = clf.score(X_test, y_test)
```

## Verifying the Split

Always verify your split quality:

```python
# Check shapes
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Check no overlap
train_idx = set(X_train.index)
test_idx = set(X_test.index)
print(f"Overlap: {len(train_idx.intersection(test_idx))}")  # Should be 0

# Check class distribution
print("Train class distribution:")
print(y_train.value_counts(normalize=True))

print("Test class distribution:")
print(y_test.value_counts(normalize=True))
```

## Time-Based Splitting for Temporal Data

For time-series or chronological data, use chronological split:

```python
df = df.sort_values('date')

train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

X_train = train_df.drop(columns=['target', 'date'])
X_test = test_df.drop(columns=['target', 'date'])
y_train = train_df['target']
y_test = test_df['target']
```

**Why chronological?**
- Respects temporal order
- Simulates real-world prediction scenario
- Random splitting would allow future information to influence training

## Using the DataSplitter Class

### Basic Stratified Split
```python
from data_splitting import DataSplitter

splitter = DataSplitter(
    df=df,
    target_column='Performance_Category',
    test_size=0.2,
    random_state=42,
    stratify=True
)

X_train, X_test, y_train, y_test = splitter.split()
splitter.verify_split()
```

### With Leak-Proof Preprocessing
```python
from data_splitting import LeakProofPreprocessor

# First split
X_train, X_test, y_train, y_test = splitter.split()

# Then preprocess
preprocessor = LeakProofPreprocessor()
X_train_processed, X_test_processed = preprocessor.transform_both(
    X_train=X_train,
    X_test=X_test,
    numerical_features=['Attendance_Percent', 'Peer_Score_Given'],
    categorical_features=['Department'],
    scaling_method='standard'
)
```

## Documenting Your Split Strategy

Always document your data splitting approach:

```markdown
## Data Splitting Strategy

- **Dataset Split**: 80% training, 20% testing
- **Split Type**: Stratified (preserves class distribution)
- **Random State**: 42 (for reproducibility)
- **Test Set Protection**: Untouched until final evaluation
- **Preprocessing Approach**: Fit on training data, transform both sets
- **Cross-Validation**: 5-fold K-fold on training data for hyperparameter tuning
- **Final Evaluation**: Performed only on held-out test set

### Verification
- Total samples: 1000
- Training samples: 800
- Testing samples: 200
- Train class distribution: {High: 50%, Average: 35%, At-Risk: 15%}
- Test class distribution: {High: 50%, Average: 35%, At-Risk: 15%}
- No overlap between train and test: ✓
```

## Best Practices Checklist

### Before Splitting
- [ ] Understand your data (run distribution inspection first)
- [ ] Identify target variable
- [ ] Know if data is temporal/sequential
- [ ] Check for missing values

### During Splitting
- [ ] Split BEFORE any fitting
- [ ] Use stratification for classification
- [ ] Use time-based split for temporal data
- [ ] Set fixed random_state for reproducibility
- [ ] Verify split quality (no overlap, balanced distributions)

### After Splitting
- [ ] Fit all transformations on training data ONLY
- [ ] Document split strategy
- [ ] Keep test set completely separate
- [ ] Use training data for hyperparameter tuning (via cross-validation)
- [ ] Reserve test set for final evaluation only

## Common Mistakes Summary

| Mistake | Impact | Solution |
|---------|--------|----------|
| Scaling before split | Test data influences scaling | Scale after split, fit on train only |
| Feature selection on full data | Test features in selection | Select features using training data |
| Oversampling before split | Synthetic samples leak | Oversample only training data |
| Random split for time-series | Future info predicts past | Use chronological split |
| Using test set for tuning | Test contamination | Use only training data for tuning |
| No stratification | Class imbalance distortion | Use stratified split |
| Random state not fixed | Non-reproducible results | Set random_state=42 |

## The Sacred Principle

**A powerful model trained on improperly split data is not a powerful model—it is a misleading one.**

The train-test boundary is sacred. Once contaminated, evaluation becomes meaningless.

Split carefully. Validate the split. Protect the test set.

**Honest evaluation is the foundation of trustworthy machine learning.**

## References

- [scikit-learn train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [scikit-learn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [Data Leakage (Wikipedia)](https://en.wikipedia.org/wiki/Leakage_(machine_learning))
