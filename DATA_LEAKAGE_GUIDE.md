# Data Leakage Detection and Prevention Guide

## Table of Contents
1. [What is Data Leakage?](#what-is-data-leakage)
2. [Why Data Leakage is Dangerous](#why-data-leakage-is-dangerous)
3. [The Core Principle](#the-core-principle)
4. [Five Common Types of Leakage](#five-common-types-of-leakage)
5. [Detection Techniques](#detection-techniques)
6. [Prevention Strategies](#prevention-strategies)
7. [Best Practices](#best-practices)
8. [Checklists](#checklists)

---

## What is Data Leakage?

**Data leakage** occurs when information outside the training dataset influences model training, resulting in overly optimistic performance metrics that fail to generalize to real-world data.

### The Simple Definition
If a model learns from information it would not have access to in a real-world prediction scenario, that is leakage.

### The Dangerous Truth About Leakage
- ✗ Does NOT announce itself with errors
- ✗ Does NOT cause runtime failures
- ✗ Does NOT require anomalous data
- ✓ Produces excellent validation scores
- ✓ Feels like a breakthrough discovery
- ✓ Fails catastrophically in production

Leakage is the silent killer of machine learning projects.

---

## Why Data Leakage is Dangerous

### The Impact on Model Quality
1. **Artificially Inflated Performance** - Model looks better than it actually is
2. **Hidden Generalization Failure** - Cannot predict on truly unseen data
3. **Wasted Resources** - Engineering effort invested in models that won't work
4. **Damaged Trust** - When systems fail in production after working in notebooks

### Real-World Consequences
- Healthcare: Patient outcome predictions fail despite 95% training accuracy
- Finance: Credit risk models deployed, then immediately show poor performance
- E-commerce: Churn prediction system performs perfectly offline but fails online
- Marketing: Campaign response models show >90% accuracy but fail in new markets

### Why It Happens
Data leakage happens because:
1. **Boundary Confusion** - Unclear what information is available at prediction time
2. **Workflow Issues** - Fitting/preprocessing before splitting
3. **Feature Engineering** - Creating features from information that doesn't exist yet
4. **Validation Errors** - Using the same data to fit and evaluate

---

## The Core Principle

### The Sacred Rule
**A model must ONLY learn from information that would be available at the moment a real-world prediction is made. Everything else is leakage.**

### Understanding the Prediction Moment
To identify leakage, you must first answer: **WHEN does prediction happen?**

Examples:
- **Credit Card Fraud**: Prediction happens when transaction is initiated (before it completes)
- **Hospital Readmission**: Prediction happens at discharge (before patient goes home)
- **Student Success**: Prediction happens at enrollment (before semester starts)
- **Customer Churn**: Prediction happens at any point (today's data only)

Once you identify the prediction moment, ask: **What information exists in the database at that exact moment?**

---

## Five Common Types of Leakage

### Type 1: Target Leakage (Most Common)

#### Definition
Using features that are derived from or dependent on the target variable, especially features that only exist because the outcome occurred.

#### Example 1: Churn Prediction
**Dataset includes**:
- Tenure ✓ (known before churn)
- MonthlyCharges ✓ (known before churn)
- **CancellationReason** ✗ (ONLY exists if customer churned)

**Why it's leakage**: CancellationReason doesn't exist in the database until AFTER the customer churns. The model learns: "if CancellationReason field is populated, predict churn=Yes" → perfect training accuracy, useless in production.

#### Example 2: Loan Default Prediction
**Dataset includes**:
- CreditScore ✓
- Income ✓
- **DaysUntilDefault** ✗ (only defined for defaults)

**Why it's leakage**: This field directly encodes when default occurred. It's null when target=0, populated when target=1. Model learns to match nulls to non-defaults.

#### Example 3: Customer Lifetime Value
**Dataset includes**:
- InitialPurchaseAmount ✓
- DaysAsSinceSignup ✓
- **TotalMoneySpent** ✗ (this IS the target in disguise!)

**Why it's leakage**: Using the target variable itself as a feature guarantees leakage.

#### Detection Approach
```python
from data_leakage_detection import DataLeakageDetector

detector = DataLeakageDetector(df, target_column='Churn')
target_leakage = detector.check_target_leakage(threshold=0.95)
```

#### Prevention
- Ask: "Does this feature exist before the outcome occurs?"
- If no, exclude it from training features
- Null patterns can indicate leakage (nulls = negative class)

---

### Type 2: Temporal Leakage

#### Definition
Using information that becomes available AFTER the prediction decision point.

#### Example 1: Hospital Readmission (Future Action)
**Prediction**: At discharge, predict if patient will be readmitted within 30 days

**Dataset includes**:
- Age ✓
- DiagnosisCode ✓
- **FollowUpAppointmentBooked** ✗ (scheduled AFTER discharge)

**Why it's leakage**: Follow-up appointments are scheduled based on readmission risk assessment. The appointment's existence encodes the model's own predictions.

#### Example 2: Marketing Campaign Response
**Prediction**: Before sending campaign, predict if customer will respond

**Dataset includes**:
- CustomerSegment ✓
- PreviousPurchases ✓
- **CampaignEmailClicked** ✗ (only happens after we send email)

**Why it's leakage**: We're predicting whether they'll click, but using whether they clicked as a feature.

#### Example 3: Next Month Sales Forecast
**Prediction**: End of current month, forecast next month sales

**Dataset includes**:
- CurrentMonthDate ✓
- HistoricalTrend ✓
- **NextMonthRevenue** ✗ (literally the target)

**Why it's leakage**: Using future information by definition.

#### Common Indicators
- Feature contains keywords: "next", "future", "upcoming", "after", "following"
- Feature only exists for subset of data
- Feature's values contradict their order in time

#### Detection Approach
```python
detector = DataLeakageDetector(df, target_column='target')
temporal_leakage = detector.check_temporal_leakage(date_column='Date')
```

#### Prevention
- Establish a clear prediction timestamp
- Only include features as they exist at that timestamp
- Be suspicious of any aggregated metrics
- Review feature names for temporal keywords

---

### Type 3: Train-Test Contamination

#### Definition
Test data influences the parameters of preprocessing or feature transformations.

#### Example 1: Scaling Before Split
```python
# ✗ WRONG: Computes statistics using entire dataset (including test data)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Fits using X.mean() and X.std() from ALL data
X_train, X_test = train_test_split(X_scaled, y)

# Test data influenced the scaling transformation
# Training set is scaled using test set statistics
```

**Why it's leakage**: 
- Scaler fitted on ENTIRE dataset including test set
- Test set's mean and std are baked into transformation
- Training data shifted based on test set values
- Model has indirect access to test information

#### Example 2: Feature Scaling Before Splitting
```python
# ✗ WRONG
df['Feature_Normalized'] = (df['Feature'] - df['Feature'].mean()) / df['Feature'].std()
X_train, X_test = train_test_split(df[['Feature_Normalized']], y)
```

**Why it's leakage**: Normalization parameters computed from full dataset.

#### Correct Implementation
```python
# ✓ CORRECT: Fit scaler only on training data
from sklearn.preprocessing import StandardScaler

X_train, X_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)    # Fit on TRAIN ONLY
X_test_scaled = scaler.transform(X_test)          # Transform using TRAIN params

# Scaler parameters calculated using only training data statistics
# Test data transformed using training-derived statistics
# No information leakage
```

#### Common Scenarios
- Scaling/normalization before split
- Encoding categories before split
- Handling missing values before split
- Feature selection before split
- Outlier removal before split

#### Prevention Rules
1. **Always split first**
2. **Compute all statistics on training data only**
3. **Apply those statistics to test data**
4. **Fit = Training data only**
5. **Transform = Both training and test**

#### Code Pattern
```python
# Always follow this pattern:
# 1. Split
X_train, X_test = train_test_split(X, y)

# 2. Fit on train
scaler.fit(X_train)

# 3. Transform both
X_train_transformed = scaler.transform(X_train)
X_test_transformed = scaler.transform(X_test)
```

---

### Type 4: Feature Derived from Target

#### Definition
Creating features that directly encode the target variable or are only computable when the target is known.

#### Example 1: In Healthcare
```python
# ✗ WRONG: Feature only exists when outcome=True
df['DaysToRecovery'] = df.apply(
    lambda row: (row['RecoveryDate'] - row['AdmissionDate']).days 
    if row['Recovered'] else None,
    axis=1
)

# Model learns: null = not recovered, populated = recovered
# This is information leakage because the feature structure encodes the target
```

#### Example 2: In Finance
```python
# ✗ WRONG: Uses post-outcome information
df['MonthsUntilDefault'] = df['DefaultDate'] - df['LoanDate']
# Only populated if DefaultDate exists (for defaulted loans)
```

#### Example 3: In E-commerce
```python
# ✗ WRONG: Aggregation includes future purchases
df['CustomerLifetimeValue'] = df.groupby('CustomerID')['PurchaseAmount'].sum()
# If used before the customer has finished purchasing, this includes future data
```

#### Detection
- Feature is null for one class but populated for another
- Feature structure changes based on target value
- Feature only makes sense for subset of data

#### Prevention
- Exclude features that would not exist at prediction time
- Exclude engineered features based on post-outcome events
- Use only features available before outcome occurs

---

### Type 5: Aggregated/Grouped Leakage

#### Definition
Computing aggregate statistics on the entire dataset before splitting, then using those aggregates as features.

#### Example 1: Regional Churn Rate
```python
# ✗ WRONG: Computed on entire dataset
regional_churn_rate = df.groupby('Region')['Churn'].mean()
df['RegionalChurnRate'] = df['Region'].map(regional_churn_rate)

X_train, X_test = train_test_split(df, y)

# Test set churn rates influenced training feature values
# Test region patterns leaked into training features
```

**Why it's leakage**: 
- Regional rates computed using test data
- Test set's churn distribution baked into training features
- Model indirectly learns from test set

#### Example 2: Customer Segment Risk Score
```python
# ✗ WRONG
segment_risk = df.groupby('Segment')['DefaultRate'].agg(['mean', 'std'])
df['SegmentRiskScore'] = df['Segment'].map(segment_risk['mean'])

X_train, X_test = train_test_split(df, y)
```

#### Correct Implementation
```python
# ✓ CORRECT
X_train, X_test = train_test_split(df, y)

# Compute statistics on training data only
regional_churn_rate = X_train.groupby('Region')['Churn'].mean()

# Apply those statistics to both sets
X_train['RegionalChurnRate'] = X_train['Region'].map(regional_churn_rate)
X_test['RegionalChurnRate'] = X_test['Region'].map(regional_churn_rate)

# Missing test regions get NaN (handle appropriately)
```

#### Prevention
1. Split data first
2. Compute all group statistics on training data only
3. Apply training-computed statistics to test data
4. Handle regions/groups that appear only in test set

---

## Detection Techniques

### Technique 1: The Prediction Moment Test

**Most reliable technique - manual but powerful**

Steps:
1. Close your eyes
2. Imagine the exact moment in real life when prediction must be made
3. Pause and ask: "What data exists in the system at this exact moment?"
4. Go through each feature and ask: "Would this feature exist?"

#### Example Application
```
Scenario: Predict loan default at origination (when loan is requested)

Prediction moment = Customer walks into bank and says "I want a $50,000 loan"

Question for each feature:
- CreditScore: Does it exist? YES ✓ (pulled from credit bureau)
- Income: Does it exist? YES ✓ (provided in application)
- Employment: Does it exist? YES ✓ (from application/background check)
- AccountBalance: Does it exist? YES ✓ (in their account history)
- LoanRepaymentHistor: Does it exist? YES ✓ (historical record)
- PastLatePayments: Does it exist? YES ✓ (on credit report)
- DefaultDate: Does it exist? NO ✗ (won't know for months/years)
- MonthsToDefault: Does it exist? NO ✗ (won't happen for months/years)
- DefaultAmount: Does it exist? NO ✗ (won't know if/when they default)

Action: Use only the YES features
```

### Technique 2: Correlation Analysis

Detect target leakage by identifying impossibly high correlations:

```python
from data_leakage_detection import DataLeakageDetector

detector = DataLeakageDetector(df, target_column='Churn')
leakage_report = detector.check_target_leakage(threshold=0.95)

# Reports features with >95% correlation to target
# These are suspicious and should be investigated
```

### Technique 3: Null Pattern Analysis

Target leakage often creates predictable null patterns:

```python
# Check if nulls correlate with target
for col in df.columns:
    null_by_target = df.groupby('Target')[col].apply(lambda x: x.isnull().mean())
    if null_by_target[1] > 0.5 and null_by_target[0] < 0.1:
        print(f"⚠️ {col}: High nulls when target=1, low when target=0")
        print("   This pattern suggests target leakage")
```

### Technique 4: Feature Availability Timeline

Create a timeline of when each feature becomes available:

```
Feature                 | Available At  | Risk Level
------------------------+---------------+-----------
CreditScore            | Application   | ✓ Safe
Income                 | Application   | ✓ Safe
Employment             | Application   | ✓ Safe
LoanStatus             | During term   | ⚠️ Risky
MonthlyPayments        | After closing | ✗ Leakage
DefaultNotice          | After default | ✗ Leakage
```

### Technique 5: Keyword Scanning

Search for temporal keywords indicating leakage:

```python
temporal_keywords = [
    'next', 'future', 'upcoming', 'after', 'following',
    'subsequent', 'later', 'past', 'before', 'previous',
    'prior', 'post', 'pre', 'eventual', 'final'
]

for col in df.columns:
    col_lower = col.lower()
    for keyword in temporal_keywords:
        if keyword in col_lower:
            print(f"⚠️ {col}: Contains temporal keyword '{keyword}'")
            print("   Investigate if this represents future information")
```

### Technique 6: Model Behavior Inspection

Warning signs during modeling:

```python
# Red flags that suggest leakage
red_flags = {
    'near_perfect_accuracy': accuracy > 0.95,
    'huge_feature_importance': max_importance > 0.5,
    'one_feature_dominates': top_feature_importance > 0.3,
    'production_fails': validation_score - production_score > 0.2,
    'unexplained_success': model_performs_too_well_to_believe,
}

for flag, condition in red_flags.items():
    if condition:
        print(f"🚨 WARNING: {flag}")
        print("   Investigate for data leakage")
```

---

## Prevention Strategies

### Strategy 1: Define Clear Data Boundaries

```python
# Document the prediction moment explicitly
PREDICTION_CONFIG = {
    'prediction_moment': 'Immediately after customer clicks "cancel"',
    'features_available': [
        'Tenure',
        'MonthlyCharges', 
        'InternetService',
        'ContractType'
    ],
    'features_excluded': [
        'CancellationReason',  # Only exists after cancellation
        'ChurnDate',          # Future information
        'IsChurned'           # The target itself
    ]
}
```

### Strategy 2: Implement Proper Splitting Workflow

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Split first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Maintain class distribution
)

# Step 2: Fit only on training data
scaler = StandardScaler()
scaler.fit(X_train)  # FIT

# Step 3: Transform both
X_train = scaler.transform(X_train)  # TRANSFORM
X_test = scaler.transform(X_test)    # TRANSFORM

# Now train model
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Strategy 3: Use Proper Aggregation

```python
def safe_aggregation(df, target_col):
    """Compute aggregations safely without leakage"""
    
    # First split
    from sklearn.model_selection import train_test_split
    
    train_idx, test_idx = train_test_split(
        range(len(df)), 
        test_size=0.2
    )
    
    # Compute statistics on training portion only
    train_stats = df.iloc[train_idx].groupby('Region')['Value'].agg([
        'mean', 'median', 'std'
    ])
    
    # Apply to both
    df['RegionalMean'] = df['Region'].map(train_stats['mean'])
    
    # Handle test regions not in training
    df['RegionalMean'].fillna(df['Value'].mean(), inplace=True)
    
    return df
```

### Strategy 4: Use Cross-Validation Properly

```python
from sklearn.model_selection import cross_validate, StratifiedKFold

# Proper cross-validation
splitter = StratifiedKFold(n_splits=5)
cv_results = cross_validate(
    model, X, y,
    cv=splitter,
    scoring=['accuracy', 'precision', 'recall'],
    return_train_score=False  # Don't report train scores
)

# Cross-validation prevents leakage by ensuring
# each fold is treated as unseen test data
```

---

## Best Practices

### Best Practice 1: Document Feature Definitions

```markdown
# Feature Definitions and Availability

## Available at Prediction Time
- `CreditScore`: Credit score from credit bureau at application time
- `Income`: Annual income reported in application
- `EmploymentLength`: Years at current employer per application

## Not Available at Prediction Time (EXCLUDED)
- `LoanStatus`: Only determined after loan origination
- `MonthlyPayment`: Only known after loan is processed
- `DefaultFlag`: Post-outcome information

## Risk Assessment
Features are verified to exist before outcome occurs.
Timeline verified against real-world system timestamps.
```

### Best Practice 2: Implement Prediction Moment Checks

```python
# In your preprocessing pipeline
class PredictionMomentValidator:
    def __init__(self, prediction_moment):
        self.prediction_moment = prediction_moment
    
    def validate_features(self, df, features):
        """Ensure features exist at prediction moment"""
        # Check if features are available at prediction_moment
        # Raise error if any feature depends on future events
        pass
```

### Best Practice 3: Use Code Review for Leakage Detection

**Code review checklist**:
- [ ] Is data split before fitting anything?
- [ ] Are all statistical computations done on training data only?
- [ ] Are test transformations using training-derived parameters?
- [ ] Could any feature only exist if the outcome already occurred?
- [ ] Are there null patterns correlating with the target?
- [ ] Would all features exist in real-world production?

### Best Practice 4: Monitor for Production Drift

```python
# Compare performance metrics
metrics = {
    'training_accuracy': 0.95,
    'validation_accuracy': 0.93,
    'production_accuracy': 0.62,  # ← HUGE RED FLAG
}

# If production drops significantly from validation, suspect leakage
if metrics['production_accuracy'] < 0.7 * metrics['validation_accuracy']:
    print("🚨 WARNING: Massive performance drop in production")
    print("   Potential data leakage in training pipeline")
```

---

## Checklists

### Pre-Training Checklist

- [ ] Defined when prediction must be made in real-world system
- [ ] Listed all features available at that prediction moment
- [ ] Identified features that would NOT exist (and excluded them)
- [ ] Reviewed all feature names for temporal keywords
- [ ] Checked for suspicious null patterns
- [ ] Verified no features encode the target directly

### Splitting & Preprocessing Checklist

- [ ] Data split into train/test BEFORE fitting anything
- [ ] All scalers/encoders fitted on training data ONLY
- [ ] Test data transformed using training-derived parameters
- [ ] No feature engineering done on full dataset
- [ ] No aggregations computed on full dataset
- [ ] No outlier removal done on full dataset

### Feature Engineering Checklist

- [ ] Every new feature documented with definition
- [ ] Timeline verified (does feature exist at prediction time?)
- [ ] Source of feature data identified
- [ ] Computation method ensures no leakage
- [ ] Dependencies on target variable checked
- [ ] Null patterns analyzed for correlation with target

### Validation Checklist

- [ ] Using proper cross-validation (not random split)
- [ ] Evaluation metrics interpreted correctly
- [ ] Suspiciously high accuracy investigated
- [ ] Feature importance reviewed for leakage indicators
- [ ] Production-like validation performed
- [ ] Model behavior monitored after deployment

### Deployment Checklist

- [ ] Model performance aligned with validation
- [ ] Features available in production system
- [ ] Feature computation order correct
- [ ] No lookback into future data
- [ ] Monitoring in place for performance drift
- [ ] Fallback plan if accuracy drops

---

## Summary

### The Core Principle (Again)
**Only use information that exists at prediction time. Nothing more.**

### Three Sacred Rules
1. **Split First** → Divide before fitting
2. **Fit on Train Only** → Training statistics only
3. **Apply to Test** → Use training parameters

### Most Common Mistakes
1. Computing statistics on entire dataset
2. Including post-outcome features
3. Using target-derived features
4. Aggregating before splitting
5. Justifying "because it improves accuracy"

### Your Safeguard
**The Prediction Moment Test**: Imagine the exact moment predictions happen in real life. Only use data that exists at that moment.

---

## References & Related Materials

- `src/data_leakage_detection.py` - Automated detection module
- `notebooks/03_data_leakage_detection_and_prevention.ipynb` - Interactive examples
- `src/data_splitting.py` - Proper splitting implementation
- `DATA_SPLITTING_GUIDE.md` - Detailed splitting documentation

---

**Last Updated**: 2024
**Maintained By**: ML Best Practices Team
