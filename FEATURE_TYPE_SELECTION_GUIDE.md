# Selecting Numerical and Categorical Features Guide

## Table of Contents
1. [Why Feature Type Selection Matters](#why-feature-type-selection-matters)
2. [Understanding Numerical Features](#understanding-numerical-features)
3. [Understanding Categorical Features](#understanding-categorical-features)
4. [Practical Selection Process](#practical-selection-process)
5. [Handling Edge Cases](#handling-edge-cases)
6. [Real-World Example](#real-world-example)
7. [Common Mistakes](#common-mistakes)
8. [Validation Checklist](#validation-checklist)

---

## Why Feature Type Selection Matters

### The Silent Problem
Feature type selection is often treated as mechanical—just look at the column and assign a type. But this approach leads to systematic failures in real ML projects.

**Many modeling failures do not happen because of algorithm choice. They happen because features were misclassified, preprocessed incorrectly, or treated uniformly when they required different handling.**

### Impact on Your Pipeline

| Decision | Impact | Consequence |
|----------|--------|-------------|
| Categorical as Numerical | Artificial ordering | Model learns false relationships |
| Numerical as Categorical | Lost magnitude | Binning loses fine-grained information |
| Scaling when not needed | Distorted meaning | Poor interpretation |
| Including IDs | Spurious patterns | Overfitting to identifiers |
| Including post-outcome data | Data leakage | High validation, low production |

### What Correct Classification Enables
✓ Appropriate preprocessing strategies
✓ Correct encoding methods
✓ Proper scaling decisions
✓ Stable and reproducible pipelines
✓ Honest model evaluation
✓ Reliable production systems

---

## Understanding Numerical Features

### Definition
Numerical features represent quantities that have **magnitude** and **meaningful mathematical relationships**.

### Types of Numerical Features

#### Continuous Numerical
Can take any value within a range with decimal precision.

**Examples**:
- Age: 23.4, 45.7, 61.2 years
- Salary: $52,000, $87,500, $120,000
- Temperature: 18.5°C, 25.3°C, -2.1°C

**Key Property**: Fine-grained continuous variation matters.

#### Discrete Numerical
Integer counts with no decimal values.

**Examples**:
- Number of purchases: 0, 1, 2, 3...
- Years of experience: 1, 5, 10, 15...
- Page views in session: 1, 5, 23, 100

**Key Property**: Counting is meaningful, magnitude relationships exist.

#### Derived Numerical
Calculated from other data with mathematical meaning.

**Examples**:
- Ratio: Debt-to-Income Ratio = Total Debt / Annual Income
- Rate: Conversion Rate = Conversions / Total Visitors
- Duration: Days Since Signup = Today - Signup Date

**Key Property**: The ratio or calculation carries business meaning.

### The Core Principle
**Arithmetic operations make sense for numerical features.**

If Customer A earns $60,000 and Customer B earns $30,000:
- A earns twice as much ✓ (meaningful comparison)
- The $30,000 difference represents economic distance ✓ (meaningful)

### Preprocessing Implications
Numerical features often require:
- **Scaling** (StandardScaler, MinMaxScaler) to normalize ranges
- **Outlier handling** (removing or capping extreme values)
- **Imputation** (using mean or median for missing values)
- **Transformation** (log, square root) for skewed distributions

---

## Understanding Categorical Features

### Definition
Categorical features represent **labels** or **categories** rather than quantities. They classify data into discrete groups.

### Types of Categorical Features

#### Nominal Categorical
No inherent order or ranking among categories.

**Examples**:
- Gender: Male, Female, Other
- Color: Red, Blue, Green, Yellow
- Payment Method: Credit Card, Bank Transfer, PayPal
- Product Category: Electronics, Clothing, Food

**Key Property**: Order is arbitrary. No category is "greater" than another.

#### Ordinal Categorical
Natural ranking or ordering among categories.

**Examples**:
- Education Level: High School < Bachelor < Master < PhD
- Satisfaction Rating: Very Dissatisfied < Dissatisfied < Neutral < Satisfied < Very Satisfied
- Performance Grade: F < D < C < B < A
- Delivery Speed: Slow < Standard < Fast < Overnight

**Key Property**: Order carries meaning and should be preserved.

### The Core Principle
**Arithmetic operations do NOT make sense for categorical features.**

If we encode Gender: Male=0, Female=1, this does NOT mean:
- Female is "greater" than Male ✗
- Female is "twice" something ✗
- The numbers represent magnitude ✗

The numbers are merely **placeholders** for categories.

### Preprocessing Implications
Categorical features typically require:
- **Encoding** (One-Hot, Label Encoding, Target Encoding)
- **Imputation** (using mode/most frequent value)
- **Handling high-cardinality** (grouping or special encoding)
- **Ordinal encoding** (for ordinal features) to preserve order

---

## Practical Selection Process

### Step 1: Define Target First

ALWAYS identify and remove the target column before selecting features.

```python
# Step 1: Define target
TARGET_COLUMN = "Churn"

# Step 2: Remove from consideration immediately
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# This prevents accidental target leakage
```

### Step 2: Inspect the Dataset

Use exploratory tools to understand your data:

```python
# Understand structure
df.info()           # Data types and non-null counts
df.describe()       # Summary statistics
df.dtypes           # Data types
df.head()           # First few rows
df.nunique()        # Unique values per column
```

### Step 3: Identify ID and Timestamp Columns

These should ALWAYS be excluded:

```python
# IDs should never be features
EXCLUDED_COLUMNS = [
    "CustomerID",
    "TransactionID",
    "UserID",
]

# Raw timestamps need feature engineering
# Never use raw datetime directly - extract:
# - DayOfWeek
# - Month
# - Hour
# - IsWeekend
# - DaysSinceSignup
```

### Step 4: Separate Numerical Features

Look for columns where arithmetic relationships make sense:

```python
NUMERICAL_FEATURES = [
    "tenure",              # Months as customer - continuous
    "MonthlyCharges",      # Dollar amount - continuous
    "TotalCharges",        # Sum of charges - continuous
    "YearsExperience",     # Count of years - discrete
    "NumberOfPurchases",   # Count - discrete
]
```

**Ask for each**: "If I add or subtract values, does the result make business sense?"

### Step 5: Separate Categorical Features

Look for columns representing categories:

```python
CATEGORICAL_FEATURES = [
    "Gender",              # Male/Female - nominal
    "Contract",            # Month-to-month/One year/Two year - nominal
    "PaymentMethod",       # Credit Card/Bank Transfer/Mailed check - nominal
    "InternetService",     # DSL/Fiber/No - nominal
]
```

**Ask for each**: "Does this classify data into distinct groups without magnitude?"

### Step 6: Validate and Document

Document your reasoning:

```python
# Reasoning examples:
FEATURE_REASONING = {
    "tenure": "Time duration in months - arithmetic relationships meaningful",
    "Contract": "Service contract type - categorical classification",
    "MonthlyCharges": "Numerical amount - meaningful to scale and compare",
}
```

---

## Handling Edge Cases

### Edge Case 1: Binary Columns (0/1)

Binary columns create ambiguity:

```python
# Example: SeniorCitizen = 0 or 1
# Data type: integer (looks numerical)
# Meaning: categorical (binary classification)
```

**Decision Approach**:

Option A: Treat as Categorical
```python
# Benefits: Explicit encoding, clear semantics
# Use: One-hot or label encoding
# Preprocessing: No scaling
CATEGORICAL_FEATURES.append("SeniorCitizen")
```

Option B: Treat as Numerical
```python
# Benefits: No scaling needed (already 0/1), simpler pipeline
# Preprocessing: No scaling, just use as-is
NUMERICAL_FEATURES.append("SeniorCitizen")
```

**Recommendation**: Document your choice and be consistent across projects.

---

### Edge Case 2: High-Cardinality Categorical Features

Columns with many unique values require strategic handling:

```python
# Example: ZipCode with 5000 unique values
# Problem: One-hot encoding → 5000 new columns (explosion!)

# Solutions:
# 1. Target Encoding: Replace each ZipCode with mean target value
# 2. Frequency Encoding: Replace with frequency of appearance
# 3. Ordinal Encoding: Assign numbers by frequency
# 4. Grouping: Aggregate into broader regions

# NEVER blindly apply one-hot encoding to high-cardinality features
```

**Strategy**:
- < 5 unique values → One-hot encoding
- 5-20 unique values → One-hot or target encoding
- 20-100 unique values → Target encoding or frequency encoding
- \> 100 unique values → Never one-hot; use target/frequency/grouping

---

### Edge Case 3: Ordinal Categorical Features

Features with inherent ordering need special handling:

```python
# Example: EducationLevel
# Values: High School, Bachelor, Master, PhD
# Order: High School < Bachelor < Master < PhD

# WRONG: One-hot encoding
# Loses the ordering relationship
education_dummies = pd.get_dummies(df['EducationLevel'])
# Produces: EducationLevel_Bachelor, EducationLevel_HighSchool, etc.
# Model loses "PhD > Master > Bachelor > High School" information

# CORRECT: Ordinal encoding
education_mapping = {
    'High School': 0,
    'Bachelor': 1,
    'Master': 2,
    'PhD': 3
}
df['EducationLevel_encoded'] = df['EducationLevel'].map(education_mapping)
# Now model sees 3 > 2 > 1 > 0, preserving order
```

**Detection**: Look for features with natural ranking:
- Level, Rating, Rank, Grade, Tier, Satisfaction
- Small, Medium, Large
- Low, Medium, High
- Junior, Senior, Lead

---

### Edge Case 4: Raw Timestamp Columns

Never use raw timestamps directly:

```python
# ✗ WRONG
NUMERICAL_FEATURES.append("OrderDate")

# ✓ CORRECT: Extract meaningful features
df['OrderDate'] = pd.to_datetime(df['OrderDate'])
df['DayOfWeek'] = df['OrderDate'].dt.dayofweek      # 0-6
df['Month'] = df['OrderDate'].dt.month              # 1-12
df['Hour'] = df['OrderDate'].dt.hour                # 0-23
df['IsWeekend'] = df['DayOfWeek'].isin([5, 6])      # Boolean
df['DaysSinceSomeDate'] = (today - df['OrderDate']).dt.days

CATEGORICAL_FEATURES.extend(['DayOfWeek', 'Month', 'Hour'])
NUMERICAL_FEATURES.append('DaysSinceSomeDate')
```

---

### Edge Case 5: Mixed-Type Columns

Some columns look numerical but are actually categorical codes:

```python
# Example: Region codes = 1, 2, 3, 4, 5
# Data type: integer (looks numerical!)
# Actual meaning: Region 1, 2, 3, 4, 5 (categories)

# Check:
# - Unique values << expected range? (5 values, but goes 1-5)
# - Would arithmetic make sense? (Region 1 + Region 2 = Region 3?) NO!
# - Is the number just a label? (Region 3 not "3× more" than Region 1) YES!

# Decision: Treat as CATEGORICAL
CATEGORICAL_FEATURES.append("Region")
```

---

## Real-World Example

### Telco Customer Churn Dataset

**Scenario**: Predict customer churn (Yes/No)

#### Step 1: Define Target
```python
TARGET_COLUMN = "Churn"
```

#### Step 2: Inspect
```
- 7043 customers
- 21 columns
- Mix of numeric, object types
- Churn: 26.5% positive class
```

#### Step 3: Classification

**Numerical Features**:
- `tenure` - Months as customer (0-72)
- `MonthlyCharges` - Monthly service charge ($18-119)
- `TotalCharges` - Total charges (can be calculated)

**Reasoning**: Both represent continuous money amounts and durations. Arithmetic makes sense (higher charges related to more services).

---

**Categorical Features**:
- `gender` - Male/Female
- `Partner` - Yes/No
- `Dependents` - Yes/No
- `Contract` - Month-to-month / One year / Two year
- `PaymentMethod` - Credit card / Bank transfer / Mailed check
- `InternetService` - DSL / Fiber optic / No
- `OnlineBackup` - Yes/No/No internet service

**Reasoning**: These represent categories where order (except where implicit in ordinal data) is arbitrary. Arithmetic doesn't apply.

---

**Excluded Columns**:
- `CustomerID` - Identifier, no predictive value

---

#### Step 4: Edge Cases
- `SeniorCitizen` (0/1) → Treated as categorical
- `PhoneService`, `StreamingTV` (Yes/No) → Categorical

---

#### Step 5: Configuration
```python
TARGET_COLUMN = "Churn"

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "OnlineBackup",
    "OnlineSecurity",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

EXCLUDED_COLUMNS = ["CustomerID"]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Validation
assert TARGET_COLUMN not in ALL_FEATURES
assert len(set(ALL_FEATURES)) == len(ALL_FEATURES)  # No duplicates
```

---

## Common Mistakes

### Mistake 1: Treating Categorical as Numerical

**Wrong Approach**:
```python
# Encoding: Month-to-month=0, One year=1, Two year=2
contract_encoded = {"Month-to-month": 0, "One year": 1, "Two year": 2}
df['Contract_encoded'] = df['Contract'].map(contract_encoded)

# Now model thinks: Two year (2) is 2× One year (1) - FALSE!
```

**Impact**: Model learns false ordinal relationships where none exist.

---

### Mistake 2: Treating Numerical as Categorical

**Wrong Approach**:
```python
# Binning age into categorical bins
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 50, 100], 
                        labels=['Young', 'Middle', 'Senior'])

# Now model loses the difference between 29 and 30 (different groups)
# Also loses the difference between 50 and 100 (same group - Senior)
```

**Impact**: Loss of fine-grained magnitude information.

---

### Mistake 3: Forgetting to Remove Target

**Wrong Approach**:
```python
NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"  # ← TARGET INCLUDED!
]
```

**Impact**: Data leakage—model trains on the target itself!

---

### Mistake 4: Including ID Columns

**Wrong Approach**:
```python
CATEGORICAL_FEATURES = [
    "CustomerID",  # ← Should be excluded
    "gender",
    "Contract"
]
```

**Impact**: Model overfits to customer IDs, learns spurious patterns.

---

### Mistake 5: Not Handling High-Cardinality

**Wrong Approach**:
```python
# ZipCode has 5000 unique values
CATEGORICAL_FEATURES = ["ZipCode"]

# Then later:
X = pd.get_dummies(X)  # Creates 5000 new columns!
# Curse of dimensionality, overfitting
```

**Impact**: Dimensionality explosion, overfitting, slow training.

---

### Mistake 6: Ignoring Ordinal Relationships

**Wrong Approach**:
```python
# SatisfactionRating: Very Dissatisfied, Dissatisfied, Neutral, Satisfied, Very Satisfied
CATEGORICAL_FEATURES = ["SatisfactionRating"]

# Later: One-hot encode
X = pd.get_dummies(X)  # No ordering preserved!
```

**Impact**: Lost information about satisfaction ordering.

---

## Validation Checklist

Before proceeding to preprocessing and modeling:

### ✓ Target Isolation
- [ ] Target column clearly identified
- [ ] Target removed from feature set
- [ ] No target leakage possible

### ✓ Feature Classification
- [ ] All columns classified (numerical, categorical, or excluded)
- [ ] No unclassified columns remaining
- [ ] Reasoning documented for each feature

### ✓ Edge Case Handling
- [ ] Binary columns decided (numerical or categorical)
- [ ] High-cardinality features flagged and strategy defined
- [ ] Ordinal features identified and approach decided
- [ ] Raw timestamps feature-engineered or excluded

### ✓ Leakage Prevention
- [ ] All features available at prediction time
- [ ] No ID columns included
- [ ] No post-outcome columns included
- [ ] No computed aggregations on full data

### ✓ Data Quality
- [ ] Missing value patterns reviewed
- [ ] No columns with >50% missing excluded
- [ ] Outliers in numerical features identified
- [ ] Class imbalance in categorical reviewed

### ✓ Documentation
- [ ] Feature reasoning documented
- [ ] Edge case decisions recorded
- [ ] Encoding strategies defined
- [ ] Scaling strategy decided

### ✓ Consistency
- [ ] Same features across train/test
- [ ] Same encoding rules across splits
- [ ] Same scaling across splits
- [ ] Preprocessing order validated

---

## Summary

### The Core Principle
**Every feature must answer two questions:**
1. Does this represent real information available at prediction time?
2. Does its type reflect how the model should interpret it?

### Three Sacred Rules
1. **Classify by meaning, not just data type**
2. **Document your reasoning for each feature**
3. **Handle edge cases explicitly**

### Key Differences

| Aspect | Numerical | Categorical |
|--------|-----------|-------------|
| **Meaning** | Quantities with magnitude | Labels/groups |
| **Arithmetic** | Makes sense | Doesn't make sense |
| **Examples** | Age, Salary, Count | Gender, Color, Category |
| **Preprocessing** | Scaling, transformation | Encoding, grouping |
| **Information Loss** | Binning loses magnitude | Not encoding ordinal loses order |

### Before Moving Forward
✓ Features clearly separated
✓ Edge cases handled
✓ Leakage checked
✓ Documentation complete
✓ Validation passed

Only then proceed to preprocessing and modeling.

---

## Related Materials

- `src/feature_type_selection.py` - Automated feature selection module
- `notebooks/04_feature_type_selection.ipynb` - Interactive examples
- `FEATURE_INSPECTION_GUIDE.md` - Feature distribution analysis
- `DATA_SPLITTING_GUIDE.md` - Proper train-test splitting
- `DATA_LEAKAGE_GUIDE.md` - Leakage prevention

---

**Last Updated**: 2024
**Maintained By**: ML Best Practices Team
