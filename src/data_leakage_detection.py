"""
Data Leakage Detection and Prevention Module

This module provides utilities to identify, detect, and prevent data leakage
in machine learning pipelines. Data leakage occurs when a model uses information
during training that would not be available at prediction time in the real world.

Key Principle: A model must only learn from information available at the moment
a real-world prediction is made. Anything beyond that boundary is leakage.

Types of Leakage:
1. Target Leakage: Features derived from or dependent on the target variable
2. Temporal Leakage: Using future information not available at prediction time
3. Train-Test Contamination: Test set information influencing training
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class DataLeakageDetector:
    """
    Detects potential data leakage issues in datasets and preprocessing pipelines.
    
    Attributes:
        df (pd.DataFrame): Dataset to analyze
        target_column (str): Name of target variable
        feature_columns (List[str]): Names of feature columns
    """
    
    def __init__(self, df: pd.DataFrame, target_column: str):
        """
        Initialize the leakage detector.
        
        Args:
            df: Input DataFrame
            target_column: Name of target variable
        """
        self.df = df
        self.target_column = target_column
        self.feature_columns = [col for col in df.columns if col != target_column]
        self.leakage_warnings = []
    
    def check_target_leakage(self, threshold: float = 0.95) -> Dict[str, Any]:
        """
        Detect features that may be directly derived from the target.
        
        Looks for features with suspiciously high correlation with target
        or patterns that suggest target-dependency.
        
        Args:
            threshold: Correlation threshold for flagging (default 0.95)
            
        Returns:
            Dictionary with potential target leakage issues
        """
        print("=" * 80)
        print("TARGET LEAKAGE DETECTION")
        print("=" * 80)
        
        suspicious_features = {}
        
        # Check for high correlations with target
        print("\n1. Checking for suspiciously high correlations with target:")
        
        for col in self.feature_columns:
            if self.df[col].dtype in ['int64', 'float64']:
                correlation = self.df[col].corr(self.df[self.target_column])
                abs_corr = abs(correlation)
                
                if abs_corr > threshold:
                    print(f"  ⚠️ {col}: correlation = {correlation:.4f}")
                    suspicious_features[col] = {
                        'correlation': correlation,
                        'issue': 'Suspiciously high correlation with target'
                    }
        
        if len(suspicious_features) == 0:
            print("  ✓ No suspiciously high correlations detected")
        else:
            print(f"\n  Found {len(suspicious_features)} potentially leaked features")
        
        # Check for features with null patterns matching target
        print("\n2. Checking for null patterns dependent on target:")
        
        null_dependent = {}
        for col in self.feature_columns:
            null_rate_by_target = self.df.groupby(self.target_column)[col].apply(lambda x: x.isnull().sum() / len(x))
            
            # If null patterns differ significantly across target classes
            if null_rate_by_target.max() - null_rate_by_target.min() > 0.5:
                print(f"  ⚠️ {col}: Null pattern differs by target class")
                print(f"     Null rates by target: {dict(null_rate_by_target)}")
                null_dependent[col] = {
                    'null_rates': null_rate_by_target.to_dict(),
                    'issue': 'Feature null pattern depends on target (target leakage indicator)'
                }
                suspicious_features[col] = null_dependent[col]
        
        if len(null_dependent) == 0:
            print("  ✓ No suspicious null patterns detected")
        
        return suspicious_features
    
    def check_temporal_leakage(self, date_column: Optional[str] = None) -> Dict[str, Any]:
        """
        Detect features that represent future information.
        
        Args:
            date_column: Optional date column for temporal ordering
            
        Returns:
            Dictionary with potential temporal leakage issues
        """
        print("\n" + "=" * 80)
        print("TEMPORAL LEAKAGE DETECTION")
        print("=" * 80)
        
        issues = {}
        
        print("\n1. Features that may represent future information:")
        print("   Review features for time-dependent information:")
        
        future_keywords = [
            'future', 'next', 'upcoming', 'after', 'forecast',
            'prediction', 'expected', 'projected', 'will', 'target'
        ]
        
        for col in self.feature_columns:
            col_lower = col.lower()
            for keyword in future_keywords:
                if keyword in col_lower:
                    print(f"  ⚠️ {col}: Contains keyword '{keyword}' - may be future information")
                    issues[col] = {
                        'keyword': keyword,
                        'issue': 'Feature name suggests future information (temporal leakage risk)'
                    }
                    break
        
        if len(issues) == 0:
            print("  ✓ No obvious temporal leakage patterns detected")
        
        print("\n2. Time-Series Consideration:")
        if date_column:
            print(f"  ⚠️ Dataset has date column: {date_column}")
            print(f"     Must use time-based splitting (train on past, test on future)")
        else:
            print(f"  ℹ️ No date column detected - ensure data is not temporal")
        
        return issues
    
    def check_feature_availability(self) -> Dict[str, str]:
        """
        Manual checklist for feature availability at prediction time.
        
        Returns:
            Dictionary of feature availability assessments
        """
        print("\n" + "=" * 80)
        print("FEATURE AVAILABILITY AT PREDICTION TIME")
        print("=" * 80)
        
        print("\nFor each feature, ask:")
        print("  - Would this data exist when we need to make a prediction?")
        print("  - Or is this data created/updated after the outcome is known?")
        print("\nFeature Checklist:")
        
        availability = {}
        for col in self.feature_columns:
            print(f"\n  {col}:")
            print(f"    - Type: {self.df[col].dtype}")
            print(f"    - Missing: {self.df[col].isnull().sum()} ({100*self.df[col].isnull().sum()/len(self.df):.1f}%)")
            print(f"    - Unique: {self.df[col].nunique()}")
            print(f"    → Would this exist at prediction time? [Review manually]")
            availability[col] = "REQUIRES_MANUAL_REVIEW"
        
        return availability
    
    def check_impossibly_good_performance(self) -> Dict[str, Any]:
        """
        Flag warning signs of potential leakage based on data characteristics.
        
        Returns:
            Dictionary with warning signs
        """
        print("\n" + "=" * 80)
        print("LEAKAGE WARNING SIGNS")
        print("=" * 80)
        
        warnings_dict = {}
        
        # Very low variance
        print("\n1. Features with suspiciously low variance:")
        for col in self.feature_columns:
            if self.df[col].dtype in ['int64', 'float64']:
                variance = self.df[col].var()
                if variance < 0.01 and variance > 0:
                    print(f"  ⚠️ {col}: Variance = {variance:.6f} (may indicate encoding of outcome)")
                    warnings_dict[col] = 'Low variance'
        
        # Very high variance
        print("\n2. Features with suspiciously high variance:")
        for col in self.feature_columns:
            if self.df[col].dtype in ['int64', 'float64']:
                cv = self.df[col].std() / (abs(self.df[col].mean()) + 1e-8)
                if cv > 10:
                    print(f"  ⚠️ {col}: Coefficient of Variation = {cv:.2f}")
        
        # Perfect prediction indicators
        print("\n3. Feature-target relationships:")
        perfect_predictors = []
        for col in self.feature_columns:
            if self.df[col].dtype in ['int64', 'float64']:
                corr = abs(self.df[col].corr(self.df[self.target_column]))
                if corr > 0.99:
                    perfect_predictors.append(col)
                    print(f"  ⚠️ {col}: |Correlation| = {corr:.4f} (almost perfect predictor)")
        
        if len(perfect_predictors) > 0:
            print(f"\n  🚨 WARNING: {len(perfect_predictors)} features are near-perfect predictors")
            print(f"     This is a major red flag for data leakage!")
        
        return warnings_dict
    
    def generate_leakage_report(self, save_to_file: Optional[str] = None) -> str:
        """
        Generate comprehensive data leakage detection report.
        
        Args:
            save_to_file: Optional path to save report
            
        Returns:
            Report text
        """
        print("\n" + "=" * 80)
        print("GENERATING COMPREHENSIVE LEAKAGE REPORT")
        print("=" * 80)
        
        report = []
        report.append("=" * 80)
        report.append("DATA LEAKAGE DETECTION REPORT")
        report.append("=" * 80)
        
        report.append(f"\nDataset: {len(self.df)} rows × {len(self.df.columns)} columns")
        report.append(f"Target: {self.target_column}")
        report.append(f"Features: {len(self.feature_columns)}")
        
        # Run all checks
        target_leakage = self.check_target_leakage()
        temporal_leakage = self.check_temporal_leakage()
        feature_avail = self.check_feature_availability()
        warnings_signs = self.check_impossibly_good_performance()
        
        report.append("\n" + "=" * 80)
        report.append("SUMMARY OF FINDINGS")
        report.append("=" * 80)
        
        if len(target_leakage) > 0:
            report.append(f"\n⚠️ TARGET LEAKAGE: {len(target_leakage)} potential issues found")
            for feat, info in target_leakage.items():
                report.append(f"   - {feat}: {info['issue']}")
        
        if len(temporal_leakage) > 0:
            report.append(f"\n⚠️ TEMPORAL LEAKAGE: {len(temporal_leakage)} potential issues found")
            for feat, info in temporal_leakage.items():
                report.append(f"   - {feat}: {info['issue']}")
        
        report.append("\n" + "=" * 80)
        report.append("RECOMMENDATIONS")
        report.append("=" * 80)
        report.append("""
1. Review ALL flagged features manually
2. For each feature, apply the "Prediction Moment Test":
   - When would the prediction be made in real life?
   - Does this feature exist at that moment?
   - Or is it created/available only after outcome is known?
3. Remove any features that fail the prediction moment test
4. Document assumptions about feature availability
5. Ensure train-test split happens BEFORE all preprocessing
6. Fit transformations only on training data
7. Perform sanity checks on test set predictions
""")
        
        if len(target_leakage) == 0 and len(temporal_leakage) == 0:
            report.append("\n✓ No obvious data leakage detected")
            report.append("   However, manual review is still recommended")
        else:
            report.append("\n🚨 DATA LEAKAGE LIKELY")
            report.append("   Take immediate action to remove leaked features")
        
        report_text = "\n".join(report)
        
        if save_to_file:
            with open(save_to_file, 'w') as f:
                f.write(report_text)
            print(f"\n✓ Report saved to {save_to_file}")
        
        return report_text
    
    def prediction_moment_test(self, features_to_review: List[str]) -> Dict[str, bool]:
        """
        Interactive prediction moment test for features.
        
        Helps determine if features would exist at prediction time.
        
        Args:
            features_to_review: List of features to test
            
        Returns:
            Dictionary with pass/fail for each feature
        """
        print("\n" + "=" * 80)
        print("PREDICTION MOMENT TEST")
        print("=" * 80)
        print("""
This test helps identify data leakage by asking a simple question:

At the exact moment when we need to make a prediction in production,
would this data actually exist in our system?

If the answer is NO, it is leakage and must be removed.
""")
        
        results = {}
        
        for feature in features_to_review:
            print(f"\n{feature}:")
            print(f"  Description: {self.df[feature].dtype} feature")
            print(f"  Sample values: {self.df[feature].head(3).tolist()}")
            print(f"\n  Question: At prediction time, would {feature} be available?")
            print(f"  If unsure, assume NO - be conservative.")
            print(f"  [In real workflow, answer YES/NO; here: REQUIRES_REVIEW]")
            results[feature] = "REQUIRES_MANUAL_REVIEW"
        
        return results


class LeakagePreventionChecklist:
    """
    Best practices checklist for preventing data leakage.
    """
    
    @staticmethod
    def print_checklist():
        """Print a comprehensive leakage prevention checklist."""
        print("\n" + "=" * 80)
        print("DATA LEAKAGE PREVENTION CHECKLIST")
        print("=" * 80)
        
        checklist = """
BEFORE DATA SPLITTING
□ Understand the prediction problem clearly
□ Define exactly when predictions will be made
□ List all information available at that moment
□ Identify what information is unavailable (future, post-outcome)
□ Remove any features that encode the outcome

DATA SPLITTING
□ Split data BEFORE any fitting/preprocessing
□ Use stratified split for classification
□ Use time-based split for temporal data
□ Never use test set statistics for anything
□ Document your split strategy

PREPROCESSING
□ Fit all transformations on training data ONLY
□ Apply fitted transformations to test data
□ Fit feature selection on training data ONLY
□ Fit encoding on training data ONLY
□ Handle missing values based on training data patterns

FEATURE ENGINEERING
□ Create features from training data statistics only
□ Apply feature transformations consistently
□ Document feature availability assumptions
□ Review each feature with prediction moment test
□ Remove post-outcome derived features

CROSS-VALIDATION
□ Use cross-validation only within training data
□ Never touch test set during hyperparameter tuning
□ Fit transformations within each fold independently
□ Evaluate final model ONLY on held-out test set

VALIDATION
□ Check for suspiciously perfect performance
□ Compare train and test performance
□ Look for large performance gaps (possible leakage)
□ Perform sanity checks on feature importance
□ Test on truly unseen data if possible

DEPLOYMENT
□ Test predictions on truly held-out data
□ Monitor performance in production
□ Compare to validation performance
□ If deployment performance is much worse, investigate leakage
□ Document all feature assumptions for future maintenance
"""
        print(checklist)


def identify_leakage_types(df: pd.DataFrame, target_column: str) -> Dict[str, List[str]]:
    """
    Categorize potential leakage issues by type.
    
    Args:
        df: DataFrame to analyze
        target_column: Target variable name
        
    Returns:
        Dictionary categorized by leakage type
    """
    detector = DataLeakageDetector(df, target_column)
    
    target_leakage = detector.check_target_leakage(threshold=0.9)
    temporal_leakage = detector.check_temporal_leakage()
    
    return {
        'target_leakage': list(target_leakage.keys()),
        'temporal_leakage': list(temporal_leakage.keys())
    }


def quick_leakage_check(df: pd.DataFrame, target_column: str) -> bool:
    """
    Quick check for obvious data leakage.
    
    Args:
        df: DataFrame to check
        target_column: Target variable name
        
    Returns:
        True if potential leakage detected, False otherwise
    """
    detector = DataLeakageDetector(df, target_column)
    
    print("\n" + "=" * 80)
    print("QUICK LEAKAGE CHECK")
    print("=" * 80)
    
    target_leakage = detector.check_target_leakage(threshold=0.95)
    
    if len(target_leakage) > 0:
        print(f"\n🚨 POTENTIAL LEAKAGE DETECTED")
        print(f"   {len(target_leakage)} features show signs of leakage")
        return True
    else:
        print(f"\n✓ No obvious leakage patterns detected")
        print(f"   Manual review still recommended")
        return False
