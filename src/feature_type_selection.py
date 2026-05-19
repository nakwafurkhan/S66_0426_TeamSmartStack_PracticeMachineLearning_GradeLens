"""
Feature Type Selection Module

This module provides tools for correctly identifying and separating numerical
and categorical features before modeling begins.

Key Principle:
    Feature type selection is not cosmetic. It determines preprocessing strategy,
    encoding approach, scaling decisions, and ultimately model correctness.

Classes:
    FeatureTypeSelector: Main class for feature type identification
    FeatureValidator: Validation and consistency checking
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Set
import warnings


class FeatureTypeSelector:
    """
    Systematically identify and categorize numerical and categorical features.
    
    This class helps distinguish between different feature types and handles
    edge cases (binary columns, high-cardinality features, ordinal features).
    
    Attributes:
        df: Input DataFrame
        target_column: Target variable name
        numerical_features: List of numerical feature names
        categorical_features: List of categorical feature names
        excluded_columns: Columns explicitly excluded from features
    """
    
    def __init__(self, df: pd.DataFrame, target_column: str):
        """
        Initialize the feature type selector.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
        """
        self.df = df.copy()
        self.target_column = target_column
        self.numerical_features = []
        self.categorical_features = []
        self.excluded_columns = []
        self.edge_cases = {}
        self.reasoning = {}
        
    def auto_detect_features(self, 
                           numerical_threshold: int = 20,
                           max_cardinality: int = 50) -> Dict:
        """
        Automatically detect feature types with manual override support.
        
        Args:
            numerical_threshold: Min unique values to consider as numerical
            max_cardinality: Max unique values before high-cardinality warning
            
        Returns:
            Dictionary with detected feature types and recommendations
        """
        # Remove target immediately
        working_df = self.df.drop(columns=[self.target_column])
        
        numerical = []
        categorical = []
        warnings_list = []
        
        for col in working_df.columns:
            col_type = working_df[col].dtype
            unique_count = working_df[col].nunique()
            
            # Check for ID-like columns
            if col.lower() in ['id', 'customerid', 'transactionid', 'userid']:
                self.excluded_columns.append(col)
                self.reasoning[col] = "ID column - excludes from features"
                continue
            
            # Numeric data types
            if col_type in ['int64', 'float64']:
                # Binary columns - technically categorical but often treated as numerical
                if unique_count == 2:
                    self.edge_cases[col] = {
                        'type': 'binary',
                        'values': sorted(working_df[col].unique()),
                        'recommendation': 'Can treat as numerical or categorical - document choice'
                    }
                    numerical.append(col)
                    self.reasoning[col] = "Binary numerical (0/1) - treated as numerical"
                
                # Low cardinality numeric - might be categorical
                elif unique_count < 10:
                    self.edge_cases[col] = {
                        'type': 'low_cardinality_numeric',
                        'unique_values': unique_count,
                        'recommendation': 'Verify if codes represent categories'
                    }
                    numerical.append(col)
                    self.reasoning[col] = "Numeric with low cardinality - check if truly numerical"
                
                else:
                    numerical.append(col)
                    self.reasoning[col] = "Numerical (continuous or count data)"
            
            # Object/string data types - usually categorical
            elif col_type == 'object':
                # High-cardinality warning
                if unique_count > max_cardinality:
                    warnings_list.append(
                        f"⚠️ {col}: High-cardinality categorical ({unique_count} unique values). "
                        f"Consider target encoding, frequency encoding, or grouping."
                    )
                
                categorical.append(col)
                self.reasoning[col] = f"Categorical (object type, {unique_count} unique values)"
            
            # Category data type
            elif col_type == 'category':
                categorical.append(col)
                self.reasoning[col] = "Categorical (pandas category type)"
            
            # Boolean data type
            elif col_type == 'bool':
                self.edge_cases[col] = {
                    'type': 'boolean',
                    'recommendation': 'Treat as binary numerical (False=0, True=1)'
                }
                categorical.append(col)
                self.reasoning[col] = "Boolean - treated as categorical"
            
            # Datetime - requires feature engineering
            elif col_type in ['datetime64[ns]', 'datetime64']:
                self.excluded_columns.append(col)
                self.reasoning[col] = "Raw datetime - requires feature engineering (derive DayOfWeek, Month, etc)"
                warnings_list.append(
                    f"⚠️ {col}: Raw timestamp detected. Derive features like DayOfWeek, Month, "
                    f"DaysSinceSignup before including."
                )
        
        self.numerical_features = numerical
        self.categorical_features = categorical
        
        return {
            'numerical_features': numerical,
            'categorical_features': categorical,
            'excluded_columns': self.excluded_columns,
            'edge_cases': self.edge_cases,
            'warnings': warnings_list,
            'feature_count': {
                'numerical': len(numerical),
                'categorical': len(categorical),
                'excluded': len(self.excluded_columns),
                'total': len(numerical) + len(categorical) + len(self.excluded_columns)
            }
        }
    
    def validate_selection(self) -> Dict[str, any]:
        """
        Validate feature selection for common mistakes.
        
        Returns:
            Validation report with issues and recommendations
        """
        issues = []
        warnings_list = []
        
        # Check 1: Target not in features
        all_features = self.numerical_features + self.categorical_features
        if self.target_column in all_features:
            issues.append(f"ERROR: Target column '{self.target_column}' in features!")
        
        # Check 2: No duplicate features
        if len(set(all_features)) != len(all_features):
            duplicates = [x for x in all_features if all_features.count(x) > 1]
            issues.append(f"ERROR: Duplicate features detected: {duplicates}")
        
        # Check 3: Feature coverage
        excluded_set = set(self.excluded_columns)
        all_df_cols = set(self.df.columns) - {self.target_column}
        feature_set = set(all_features)
        missing = all_df_cols - feature_set - excluded_set
        
        if missing:
            warnings_list.append(
                f"⚠️ Columns not classified: {missing}. "
                f"Explicitly exclude or categorize them."
            )
        
        # Check 4: Outliers in cardinality
        for col in self.numerical_features:
            unique = self.df[col].nunique()
            if unique < 3:
                warnings_list.append(
                    f"⚠️ {col}: Only {unique} unique values. Verify truly numerical."
                )
        
        # Check 5: Missing values patterns
        for col in self.numerical_features + self.categorical_features:
            missing_pct = self.df[col].isnull().sum() / len(self.df) * 100
            if missing_pct > 50:
                issues.append(
                    f"⚠️ {col}: {missing_pct:.1f}% missing. Consider excluding."
                )
        
        # Check 6: Ordinal features documentation
        ordinal_candidates = []
        for col in self.categorical_features:
            if col.lower() in ['level', 'rating', 'rank', 'grade', 'tier', 'satisfaction']:
                ordinal_candidates.append(col)
        
        if ordinal_candidates:
            warnings_list.append(
                f"ℹ️ Potential ordinal features (with ranking): {ordinal_candidates}. "
                f"Consider ordinal encoding instead of one-hot encoding."
            )
        
        return {
            'is_valid': len(issues) == 0,
            'errors': issues,
            'warnings': warnings_list,
            'all_features': self.numerical_features + self.categorical_features,
            'feature_summary': {
                'numerical': len(self.numerical_features),
                'categorical': len(self.categorical_features),
                'excluded': len(self.excluded_columns),
                'total_features': len(self.numerical_features) + len(self.categorical_features)
            }
        }
    
    def analyze_numerical_features(self) -> Dict[str, Dict]:
        """
        Detailed analysis of numerical features.
        
        Returns:
            Analysis report for each numerical feature
        """
        analysis = {}
        
        for col in self.numerical_features:
            data = self.df[col]
            
            analysis[col] = {
                'dtype': data.dtype,
                'unique_values': data.nunique(),
                'missing_pct': data.isnull().sum() / len(data) * 100,
                'statistics': {
                    'mean': data.mean(),
                    'median': data.median(),
                    'std': data.std(),
                    'min': data.min(),
                    'max': data.max(),
                    'q25': data.quantile(0.25),
                    'q75': data.quantile(0.75),
                },
                'requires_scaling': data.std() > 0 and (data.max() - data.min()) > 1,
                'skewness': data.skew(),
                'has_outliers': self._detect_outliers(data)
            }
        
        return analysis
    
    def analyze_categorical_features(self) -> Dict[str, Dict]:
        """
        Detailed analysis of categorical features.
        
        Returns:
            Analysis report for each categorical feature
        """
        analysis = {}
        
        for col in self.categorical_features:
            data = self.df[col]
            value_counts = data.value_counts()
            
            analysis[col] = {
                'dtype': data.dtype,
                'unique_values': data.nunique(),
                'missing_pct': data.isnull().sum() / len(data) * 100,
                'value_counts': value_counts.to_dict(),
                'class_imbalance_ratio': value_counts.max() / value_counts.min() if value_counts.min() > 0 else np.inf,
                'most_common': value_counts.index[0],
                'most_common_pct': value_counts.iloc[0] / len(data) * 100,
                'cardinality_level': 'low' if data.nunique() < 5 else 'medium' if data.nunique() < 20 else 'high',
                'encoding_strategy': self._recommend_encoding(col, data)
            }
        
        return analysis
    
    def generate_feature_config(self) -> str:
        """
        Generate Python code for feature configuration.
        
        Returns:
            Python code snippet for config file
        """
        code = "# Feature Configuration\n"
        code += "# Generated automatically - review and adjust as needed\n\n"
        
        code += f"TARGET_COLUMN = '{self.target_column}'\n\n"
        
        code += "NUMERICAL_FEATURES = [\n"
        for feat in self.numerical_features:
            code += f"    '{feat}',\n"
        code += "]\n\n"
        
        code += "CATEGORICAL_FEATURES = [\n"
        for feat in self.categorical_features:
            code += f"    '{feat}',\n"
        code += "]\n\n"
        
        if self.excluded_columns:
            code += "EXCLUDED_COLUMNS = [\n"
            for feat in self.excluded_columns:
                code += f"    '{feat}',\n"
            code += "]\n\n"
        
        code += "ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES\n\n"
        
        code += "# Validation\n"
        code += f"assert TARGET_COLUMN not in ALL_FEATURES, 'Target in features!'\n"
        code += f"assert len(set(ALL_FEATURES)) == len(ALL_FEATURES), 'Duplicate features!'\n"
        
        return code
    
    def print_summary(self) -> None:
        """Print a formatted summary of feature selection."""
        print("\n" + "="*70)
        print("FEATURE TYPE SELECTION SUMMARY")
        print("="*70)
        
        print(f"\n✓ Target Column: {self.target_column}")
        
        print(f"\n📊 NUMERICAL FEATURES ({len(self.numerical_features)}):")
        for feat in self.numerical_features:
            reason = self.reasoning.get(feat, "")
            print(f"  • {feat}: {reason}")
        
        print(f"\n📝 CATEGORICAL FEATURES ({len(self.categorical_features)}):")
        for feat in self.categorical_features:
            reason = self.reasoning.get(feat, "")
            print(f"  • {feat}: {reason}")
        
        if self.excluded_columns:
            print(f"\n🚫 EXCLUDED COLUMNS ({len(self.excluded_columns)}):")
            for feat in self.excluded_columns:
                reason = self.reasoning.get(feat, "")
                print(f"  • {feat}: {reason}")
        
        if self.edge_cases:
            print(f"\n⚠️ EDGE CASES ({len(self.edge_cases)}):")
            for col, info in self.edge_cases.items():
                print(f"  • {col} ({info['type']})")
                print(f"    → {info.get('recommendation', 'Requires manual decision')}")
        
        print("\n" + "="*70)
    
    def _detect_outliers(self, series: pd.Series) -> bool:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return outliers > 0
    
    def _recommend_encoding(self, col: str, series: pd.Series) -> str:
        """Recommend encoding strategy for categorical feature."""
        unique_count = series.nunique()
        
        if unique_count == 2:
            return "Binary encoding or label encoding"
        elif unique_count < 5:
            return "One-hot encoding"
        elif unique_count < 20:
            return "One-hot encoding or target encoding"
        else:
            return "Target encoding or frequency encoding (avoid one-hot due to dimensionality)"


class FeatureValidator:
    """
    Validate feature selection against best practices and common mistakes.
    
    This class ensures features are correctly selected before modeling.
    """
    
    def __init__(self, numerical_features: List[str], 
                 categorical_features: List[str],
                 target_column: str,
                 df: pd.DataFrame = None):
        """
        Initialize validator.
        
        Args:
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            target_column: Target variable name
            df: Optional DataFrame for detailed validation
        """
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.target_column = target_column
        self.df = df
        self.errors = []
        self.warnings = []
    
    def validate_all(self) -> bool:
        """
        Run all validation checks.
        
        Returns:
            True if all checks pass
        """
        self._check_target_isolation()
        self._check_no_duplicates()
        self._check_no_ids()
        self._check_completeness()
        
        if self.df is not None:
            self._check_missing_values()
            self._check_feature_availability()
        
        return len(self.errors) == 0
    
    def _check_target_isolation(self) -> None:
        """Ensure target is not in features."""
        all_features = self.numerical_features + self.categorical_features
        if self.target_column in all_features:
            self.errors.append(f"❌ Target '{self.target_column}' found in features!")
    
    def _check_no_duplicates(self) -> None:
        """Check for duplicate features."""
        all_features = self.numerical_features + self.categorical_features
        duplicates = [x for x in all_features if all_features.count(x) > 1]
        if duplicates:
            self.errors.append(f"❌ Duplicate features: {duplicates}")
    
    def _check_no_ids(self) -> None:
        """Check for ID columns in features."""
        all_features = self.numerical_features + self.categorical_features
        id_cols = [f for f in all_features if 'id' in f.lower()]
        if id_cols:
            self.warnings.append(f"⚠️ Potential ID columns in features: {id_cols}")
    
    def _check_completeness(self) -> None:
        """Check that all appropriate columns are classified."""
        if self.df is None:
            return
        
        all_features = set(self.numerical_features + self.categorical_features)
        all_cols = set(self.df.columns) - {self.target_column}
        unclassified = all_cols - all_features
        
        if unclassified:
            self.warnings.append(
                f"⚠️ Unclassified columns: {unclassified}. "
                f"Explicitly exclude or categorize."
            )
    
    def _check_missing_values(self) -> None:
        """Check for excessive missing values."""
        if self.df is None:
            return
        
        all_features = self.numerical_features + self.categorical_features
        for col in all_features:
            if col not in self.df.columns:
                continue
            
            missing_pct = self.df[col].isnull().sum() / len(self.df) * 100
            if missing_pct > 50:
                self.errors.append(
                    f"❌ {col}: {missing_pct:.1f}% missing. Consider excluding."
                )
            elif missing_pct > 20:
                self.warnings.append(
                    f"⚠️ {col}: {missing_pct:.1f}% missing. Plan imputation strategy."
                )
    
    def _check_feature_availability(self) -> None:
        """Check features for post-outcome characteristics."""
        if self.df is None:
            return
        
        warning_keywords = ['future', 'next', 'after', 'outcome', 'result', 'post']
        
        all_features = self.numerical_features + self.categorical_features
        for col in all_features:
            col_lower = col.lower()
            for keyword in warning_keywords:
                if keyword in col_lower:
                    self.warnings.append(
                        f"⚠️ {col}: Contains keyword '{keyword}'. "
                        f"Verify this is available at prediction time."
                    )
    
    def print_report(self) -> None:
        """Print validation report."""
        print("\n" + "="*70)
        print("FEATURE SELECTION VALIDATION REPORT")
        print("="*70)
        
        if not self.errors and not self.warnings:
            print("\n✅ All validation checks passed!")
        
        if self.errors:
            print(f"\n❌ ERRORS ({len(self.errors)}):")
            for error in self.errors:
                print(f"  {error}")
        
        if self.warnings:
            print(f"\n⚠️ WARNINGS ({len(self.warnings)}):")
            for warning in self.warnings:
                print(f"  {warning}")
        
        print("\n" + "="*70)


def quick_feature_selection(df: pd.DataFrame, target_column: str) -> Tuple[List, List]:
    """
    Quick feature type selection with automatic detection.
    
    Args:
        df: Input DataFrame
        target_column: Target column name
        
    Returns:
        Tuple of (numerical_features, categorical_features)
    """
    selector = FeatureTypeSelector(df, target_column)
    result = selector.auto_detect_features()
    selector.print_summary()
    
    return result['numerical_features'], result['categorical_features']
