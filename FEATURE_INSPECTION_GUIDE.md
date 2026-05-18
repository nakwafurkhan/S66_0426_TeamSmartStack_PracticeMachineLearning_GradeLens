# Feature Distribution Inspection Guide

## Purpose

Before training any machine learning model, you must understand what your data actually looks like. Feature distribution inspection is foundational risk management for your ML pipeline.

**Key Principle: You do not model data you do not understand. Inspect first. Model second.**

## Why It Matters

Machine learning algorithms make assumptions about data — some explicit, some implicit:

- **Linear models** assume approximate linearity and are sensitive to outliers
- **Distance-based models** (KNN, SVM) are sensitive to scale
- **Tree-based models** are robust to skew but can still be influenced by extreme values
- **Neural networks** benefit from normalized inputs

If you do not inspect distributions, you risk:
- Feeding highly skewed variables into linear models
- Allowing extreme outliers to dominate loss functions
- Treating ordinal categories as nominal
- Ignoring rare classes that distort evaluation
- Scaling variables inappropriately
- Missing data quality issues entirely

## What to Inspect

### Numerical Features
- Minimum and maximum values
- Mean and median
- Standard deviation
- Percentiles (25th, 50th, 75th, 95th, 99th)
- Presence of extreme values
- Skewness (asymmetry)
- Kurtosis (tail heaviness)

### Categorical Features
- Number of unique categories
- Category frequency distribution
- Rare levels (< 5% of data)
- Inconsistent labeling (e.g., "Yes", "yes", "YES")
- Severe imbalance (one category dominates)

### Relationships
- How distributions differ across target classes
- Whether features have predictive signal
- Data quality issues (impossible values, excessive zeros, multi-modal patterns)

## Using the Distribution Inspector Module

### Option 1: Use the notebook (recommended for exploration)

```bash
jupyter notebook notebooks/01_feature_distribution_inspection.ipynb
```

This notebook provides comprehensive visualization and documentation of all aspects of feature distributions.

### Option 2: Use the DistributionInspector class in code

```python
from src.distribution_inspection import DistributionInspector, inspect_data
from src.config import Config
from src.data_loader import load_data

# Load data
df = load_data(Config.DATA_RAW_PATH)

# Option A: Full automatic inspection
inspector = inspect_data(df, target_column='Performance_Category', output_dir='notebooks/plots')

# Option B: Manual step-by-step inspection
inspector = DistributionInspector(df, target_column='Performance_Category')

# Run individual analyses
inspector.dataset_overview()
inspector.numerical_summary_statistics()
inspector.outlier_analysis()
inspector.categorical_analysis()
inspector.target_distribution()
inspector.feature_target_comparison()
inspector.data_quality_checks()

# Generate visualizations
inspector.plot_numerical_distributions(output_dir='notebooks/plots')
inspector.plot_categorical_distributions(output_dir='notebooks/plots')
inspector.plot_feature_target_relationship(output_dir='notebooks/plots')

# Generate report
report = inspector.generate_report(save_to_file='notebooks/plots/distribution_report.txt')
```

## Key Statistics to Understand

### Skewness
- **Skewness ≈ 0**: Symmetric distribution
- **Skewness > 0.5**: Right-skewed (long right tail)
- **Skewness < -0.5**: Left-skewed (long left tail)
- **|Skewness| > 1.0**: Highly skewed (transformation recommended)

### Outliers (IQR Method)
- **Lower bound** = Q1 - 1.5 × IQR
- **Upper bound** = Q3 + 1.5 × IQR
- Values beyond these bounds are flagged as outliers
- Extreme outliers (>3 × IQR) may distort model learning

### Feature Imbalance
- **<5% minority class**: Rare category (may need grouping)
- **>80% dominant class**: Severe imbalance
- **60-80% dominant class**: Moderate imbalance

## Transformation Guidelines

### When to Transform
- **Log transformation**: For right-skewed numerical data (positive skew)
- **Square root transformation**: For moderate skew
- **Box-Cox transformation**: Automatically finds optimal transformation
- **Standardization**: For distance-based models (mean=0, std=1)
- **Normalization**: For bounded models (0-1 range)

### Example: Log Transformation
```python
import numpy as np

# For right-skewed features
df['TotalCharges_log'] = np.log1p(df['TotalCharges'])

# Verify improvement
print(f"Original skewness: {df['TotalCharges'].skew():.4f}")
print(f"Log-transformed skewness: {df['TotalCharges_log'].skew():.4f}")
```

## Common Data Quality Issues

### 1. Impossible Values
- Age = -5
- MonthlyCharges = 0 when business rules specify minimum > 10
- Tenure = 500 years

**Action**: Investigate root cause, may indicate data corruption

### 2. Excessive Zeros
- If 95% of values are zero, feature behaves as binary
- May indicate sparse data or encoding errors

**Action**: Consider recoding or feature engineering

### 3. Multi-modal Distributions
- Multiple peaks suggest different subgroups in data
- May indicate mixed populations or aggregation errors

**Action**: Investigate subgroups, may need stratified modeling

### 4. Rare Categories
- Categories with <5% frequency can cause:
  - Unstable model behavior
  - Overfitting
  - Inflated dimensionality after one-hot encoding

**Action**: Group into "Other" category or drop if justified

## Systematic Inspection Workflow

1. **Load dataset** - Verify structure and shape
2. **Print shape and data types** - Understand basic properties
3. **Separate numerical and categorical columns** - Target different analyses
4. **Generate summary statistics** - Mean, median, std, percentiles
5. **Plot histograms** - Visualize distribution shape
6. **Plot boxplots** - Identify outliers
7. **Print value counts** - Categorical distributions
8. **Compare by target class** - Feature importance signals
9. **Identify skewness and outliers** - Transformation candidates
10. **Document observations** - Traceability for preprocessing

## Documentation Template

```markdown
## Feature Distribution Analysis

### Numerical Features

- `TotalCharges`: Highly right-skewed (skewness=1.8), extreme outliers present above 8000. Log transformation recommended.
- `tenure`: Moderately left-skewed (skewness=-0.3), no extreme outliers. No transformation required.
- `MonthlyCharges`: Approximately symmetric (skewness=0.1).

### Categorical Features

- `Contract`: Month-to-month dominates (55%), two-year contracts rare (10%). Consider grouping 1-year contracts with month-to-month.
- `PaymentMethod`: Electronic check most common (35%). No severe imbalance.
- No inconsistent labeling detected.

### Target Comparison

- Churned customers have median MonthlyCharges of $X vs $Y for retained (significant difference).
- Tenure significantly lower for churned customers (median X months vs Y months).
- Contract type shows clear separation: churned customers predominantly on month-to-month.

### Recommended Actions

1. Apply log transformation to TotalCharges
2. Investigate and handle outliers in TotalCharges (cap at 95th percentile or remove)
3. Group rare contract types
4. Standardize all numerical features for distance-based models
```

## Common Mistakes to Avoid

### ❌ Mistake 1: Skipping Visualization
Relying only on summary statistics hides skewness and multi-modality.

**✓ Solution**: Always create histograms and boxplots

### ❌ Mistake 2: Ignoring Outliers
Outliers can dominate loss functions and distort learning.

**✓ Solution**: Identify, understand, and decide handling strategy

### ❌ Mistake 3: Transforming Without Justification
Applying log transforms automatically reduces interpretability unnecessarily.

**✓ Solution**: Transform only when distribution analysis shows it's needed

### ❌ Mistake 4: Ignoring Categorical Imbalance
Severe imbalance may require special modeling strategies.

**✓ Solution**: Document imbalance and address during model training

### ❌ Mistake 5: Inspecting After Splitting Incorrectly
Use training set statistics only, avoid data leakage.

**✓ Solution**: Inspect full data before split, apply transformations after split

## Outputs

The inspection workflow generates:

1. **Console output**: Detailed statistics and observations
2. **Visualizations**:
   - `numerical_distributions_histogram.png`: Distribution shapes
   - `numerical_distributions_boxplot.png`: Outlier visualization
   - `categorical_distributions.png`: Categorical frequencies
   - `feature_target_numerical.png`: Numerical features by target
   - `feature_target_categorical.png`: Categorical features by target
3. **Text report**: Structured summary of findings

## Before You Model

Before training your first model:

✓ Inspect every numerical feature visually
✓ Check for skewness and outliers
✓ Analyze categorical feature frequencies
✓ Compare distributions across target classes
✓ Identify transformation needs
✓ Document all insights
✓ Make preprocessing decisions intentionally

**Remember**: The best ML practitioners are those who understand their data deeply before modeling.

## References

- **Skewness & Kurtosis**: https://en.wikipedia.org/wiki/Skewness
- **Outlier Detection**: https://en.wikipedia.org/wiki/Outlier
- **Data Transformation**: https://en.wikipedia.org/wiki/Data_transformation_(statistics)
- **Exploratory Data Analysis**: https://en.wikipedia.org/wiki/Exploratory_data_analysis
