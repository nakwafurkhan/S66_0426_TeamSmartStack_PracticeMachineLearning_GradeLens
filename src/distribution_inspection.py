"""
Feature Distribution Inspection Module

This module provides systematic analysis of feature distributions before modeling.
It implements the discipline of inspecting data column-by-column to understand:
- Numerical feature distributions (skewness, outliers, range)
- Categorical feature distributions (unique values, imbalance)
- Relationships between features and target variable
- Data quality issues (impossible values, excessive zeros, etc.)

Purpose: Prevent models from learning patterns in dirty or misunderstood data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class DistributionInspector:
    """
    Systematic inspector for feature distributions.
    
    Attributes:
        df (pd.DataFrame): Dataset to inspect
        target_column (str): Name of target column for comparison analysis
        numerical_features (List[str]): Numerical columns
        categorical_features (List[str]): Categorical columns
    """
    
    def __init__(self, df: pd.DataFrame, target_column: str):
        """
        Initialize the inspector.
        
        Args:
            df: Input DataFrame
            target_column: Name of target variable
        """
        self.df = df
        self.target_column = target_column
        self.numerical_features = df.select_dtypes(
            include=['int64', 'float64']
        ).columns.tolist()
        self.categorical_features = df.select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        # Remove target from feature lists
        if self.target_column in self.numerical_features:
            self.numerical_features.remove(self.target_column)
        if self.target_column in self.categorical_features:
            self.categorical_features.remove(self.target_column)
    
    def dataset_overview(self) -> None:
        """Print basic dataset overview."""
        print("=" * 80)
        print("DATASET OVERVIEW")
        print("=" * 80)
        print(f"Shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        print(f"\nData Types:\n{self.df.dtypes}")
        print(f"\nMissing Values:\n{self.df.isnull().sum()}")
        print(f"\nNumerical Features ({len(self.numerical_features)}): {self.numerical_features}")
        print(f"Categorical Features ({len(self.categorical_features)}): {self.categorical_features}")
        print(f"Target Column: {self.target_column}")
        print("=" * 80)
    
    def numerical_summary_statistics(self) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics for numerical features.
        
        Returns:
            DataFrame with detailed statistical summaries
        """
        print("\n" + "=" * 80)
        print("NUMERICAL FEATURES - SUMMARY STATISTICS")
        print("=" * 80)
        
        # Standard describe
        summary = self.df[self.numerical_features].describe()
        print("\nBasic Statistics:")
        print(summary)
        
        # Additional percentiles
        print("\nAdditional Percentiles (for outlier detection):")
        percentiles = self.df[self.numerical_features].quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        print(percentiles)
        
        # Skewness and kurtosis
        print("\nSkewness (asymmetry measure):")
        skewness = self.df[self.numerical_features].skew()
        print(skewness)
        print("\nInterpretation:")
        print("  Skewness near 0: Symmetric distribution")
        print("  Positive skew: Right-skewed (long right tail)")
        print("  Negative skew: Left-skewed (long left tail)")
        print("  |Skewness| > 1: Highly skewed (consider transformation)")
        
        print("\nKurtosis (tail heaviness):")
        kurtosis = self.df[self.numerical_features].kurtosis()
        print(kurtosis)
        
        return summary
    
    def outlier_analysis(self) -> Dict[str, Dict]:
        """
        Detect and report outliers using IQR method.
        
        Returns:
            Dictionary with outlier statistics per feature
        """
        print("\n" + "=" * 80)
        print("OUTLIER ANALYSIS (IQR Method: 1.5 × IQR)")
        print("=" * 80)
        
        outliers_dict = {}
        
        for col in self.numerical_features:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Find outliers
            is_outlier = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            n_outliers = is_outlier.sum()
            pct_outliers = 100 * n_outliers / len(self.df)
            
            outliers_dict[col] = {
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'n_outliers': n_outliers,
                'pct_outliers': pct_outliers,
                'min_outlier': self.df[is_outlier][col].min() if n_outliers > 0 else None,
                'max_outlier': self.df[is_outlier][col].max() if n_outliers > 0 else None
            }
            
            print(f"\n{col}:")
            print(f"  Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
            print(f"  Outliers: {n_outliers} ({pct_outliers:.2f}%)")
            if n_outliers > 0:
                print(f"  Range: [{outliers_dict[col]['min_outlier']:.2f}, {outliers_dict[col]['max_outlier']:.2f}]")
                print(f"  Action: Consider capping, transformation, or removal")
        
        return outliers_dict
    
    def categorical_analysis(self) -> Dict[str, pd.Series]:
        """
        Analyze categorical feature distributions.
        
        Returns:
            Dictionary with value counts for each categorical feature
        """
        print("\n" + "=" * 80)
        print("CATEGORICAL FEATURES - DISTRIBUTION ANALYSIS")
        print("=" * 80)
        
        cat_dict = {}
        
        for col in self.categorical_features:
            print(f"\n{col}:")
            value_counts = self.df[col].value_counts()
            value_counts_pct = self.df[col].value_counts(normalize=True) * 100
            
            # Combine counts and percentages
            summary = pd.DataFrame({
                'Count': value_counts,
                'Percentage': value_counts_pct
            })
            print(summary)
            
            # Check for imbalance
            dominant_pct = value_counts_pct.iloc[0] if len(value_counts_pct) > 0 else 0
            print(f"\n  Unique Values: {self.df[col].nunique()}")
            print(f"  Dominant Category: {value_counts.index[0]} ({dominant_pct:.1f}%)")
            
            if dominant_pct > 80:
                print(f"  ⚠️ WARNING: Severe imbalance detected!")
            
            # Check for rare categories
            rare_cats = (value_counts_pct < 5).sum()
            if rare_cats > 0:
                print(f"  ⚠️ {rare_cats} rare categories (<5%): {list(value_counts[value_counts < len(self.df) * 0.05].index)}")
            
            cat_dict[col] = value_counts
        
        return cat_dict
    
    def target_distribution(self) -> None:
        """Analyze target variable distribution."""
        print("\n" + "=" * 80)
        print("TARGET VARIABLE DISTRIBUTION")
        print("=" * 80)
        
        if self.df[self.target_column].dtype in ['int64', 'float64']:
            print(f"\n{self.target_column} (Numerical):")
            print(self.df[self.target_column].describe())
        else:
            print(f"\n{self.target_column} (Categorical):")
            print(self.df[self.target_column].value_counts())
            print(f"\nPercentages:")
            print(self.df[self.target_column].value_counts(normalize=True) * 100)
    
    def feature_target_comparison(self) -> Dict:
        """
        Compare feature distributions across target classes.
        
        Returns:
            Dictionary with comparison statistics
        """
        print("\n" + "=" * 80)
        print("FEATURE DISTRIBUTIONS BY TARGET CLASS")
        print("=" * 80)
        
        comparison_dict = {}
        
        # Numerical features by target
        print("\nNumerical Features:")
        for col in self.numerical_features:
            print(f"\n{col}:")
            grouped = self.df.groupby(self.target_column)[col].describe()
            print(grouped)
            comparison_dict[col] = grouped
        
        # Categorical features by target
        if self.categorical_features:
            print("\n" + "-" * 80)
            print("Categorical Features:")
            for col in self.categorical_features:
                print(f"\n{col}:")
                crosstab = pd.crosstab(
                    self.df[col], 
                    self.df[self.target_column], 
                    margins=True
                )
                print(crosstab)
        
        return comparison_dict
    
    def data_quality_checks(self) -> Dict:
        """
        Check for common data quality issues.
        
        Returns:
            Dictionary of issues found
        """
        print("\n" + "=" * 80)
        print("DATA QUALITY CHECKS")
        print("=" * 80)
        
        issues = {}
        
        # Check for impossible values
        print("\n1. Impossible Values:")
        impossible_found = False
        for col in self.numerical_features:
            if (self.df[col] < 0).any():
                print(f"  ⚠️ {col}: Contains negative values")
                issues[f'{col}_negative'] = True
                impossible_found = True
        
        if not impossible_found:
            print("  ✓ No obvious impossible values detected")
        
        # Check for excessive zeros
        print("\n2. Excessive Zeros:")
        zeros_found = False
        for col in self.numerical_features:
            zero_pct = 100 * (self.df[col] == 0).sum() / len(self.df)
            if zero_pct > 50:
                print(f"  ⚠️ {col}: {zero_pct:.1f}% zeros (may act as binary feature)")
                issues[f'{col}_excessive_zeros'] = zero_pct
                zeros_found = True
        
        if not zeros_found:
            print("  ✓ No excessive zeros detected")
        
        # Check for constant features
        print("\n3. Constant/Low-Variance Features:")
        const_found = False
        for col in self.numerical_features + self.categorical_features:
            if self.df[col].nunique() == 1:
                print(f"  ⚠️ {col}: Only one unique value (constant)")
                issues[f'{col}_constant'] = True
                const_found = True
        
        if not const_found:
            print("  ✓ No constant features detected")
        
        # Check for missing values
        print("\n4. Missing Values:")
        missing = self.df.isnull().sum()
        if (missing > 0).any():
            print(f"  ⚠️ Missing values found:")
            print(missing[missing > 0])
        else:
            print("  ✓ No missing values detected")
        
        return issues
    
    def generate_report(self, save_to_file: Optional[str] = None) -> str:
        """
        Generate comprehensive inspection report.
        
        Args:
            save_to_file: Optional path to save report
            
        Returns:
            Report text
        """
        report = []
        report.append("=" * 80)
        report.append("FEATURE DISTRIBUTION INSPECTION REPORT")
        report.append("=" * 80)
        
        report.append(f"\nDataset: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        report.append(f"Target Variable: {self.target_column}")
        report.append(f"Numerical Features: {len(self.numerical_features)}")
        report.append(f"Categorical Features: {len(self.categorical_features)}")
        
        # Recommendations based on analysis
        report.append("\n" + "=" * 80)
        report.append("KEY OBSERVATIONS & RECOMMENDATIONS")
        report.append("=" * 80)
        
        # Check for transformations needed
        skewness = self.df[self.numerical_features].skew()
        highly_skewed = skewness[abs(skewness) > 1]
        
        if len(highly_skewed) > 0:
            report.append("\n⚠️ Highly Skewed Features (|skewness| > 1):")
            for feat, skew in highly_skewed.items():
                report.append(f"   - {feat}: {skew:.2f} → Consider log/sqrt/Box-Cox transformation")
        
        report.append("\n✓ Analysis Complete")
        report.append("Before modeling, ensure:")
        report.append("  1. All feature distributions are understood")
        report.append("  2. Outliers are handled (cap, transform, or remove)")
        report.append("  3. Categorical imbalance is addressed")
        report.append("  4. Features requiring transformation are identified")
        report.append("  5. Data quality issues are resolved")
        
        report_text = "\n".join(report)
        
        if save_to_file:
            with open(save_to_file, 'w') as f:
                f.write(report_text)
            print(f"\nReport saved to {save_to_file}")
        
        return report_text
    
    def plot_numerical_distributions(
        self, 
        output_dir: Optional[str] = None,
        bins: int = 30
    ) -> None:
        """
        Create histograms and boxplots for numerical features.
        
        Args:
            output_dir: Optional directory to save plots
            bins: Number of histogram bins
        """
        n_features = len(self.numerical_features)
        
        # Histograms
        fig, axes = plt.subplots(n_features, 1, figsize=(12, 4*n_features))
        if n_features == 1:
            axes = [axes]
        
        for idx, col in enumerate(self.numerical_features):
            axes[idx].hist(self.df[col], bins=bins, edgecolor='black', alpha=0.7, color='skyblue')
            axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
            axes[idx].axvline(self.df[col].mean(), color='red', linestyle='--', label=f'Mean: {self.df[col].mean():.2f}')
            axes[idx].axvline(self.df[col].median(), color='green', linestyle='--', label=f'Median: {self.df[col].median():.2f}')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if output_dir:
            plt.savefig(f'{output_dir}/numerical_distributions_histogram.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        # Boxplots
        fig, axes = plt.subplots(1, n_features, figsize=(4*n_features, 5))
        if n_features == 1:
            axes = [axes]
        
        for idx, col in enumerate(self.numerical_features):
            axes[idx].boxplot(self.df[col], vert=True)
            axes[idx].set_title(f'Boxplot of {col}', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel(col)
            axes[idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if output_dir:
            plt.savefig(f'{output_dir}/numerical_distributions_boxplot.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    def plot_categorical_distributions(self, output_dir: Optional[str] = None) -> None:
        """
        Create bar plots for categorical features.
        
        Args:
            output_dir: Optional directory to save plots
        """
        n_features = len(self.categorical_features)
        if n_features == 0:
            print("No categorical features to plot.")
            return
        
        fig, axes = plt.subplots(n_features, 1, figsize=(10, 4*n_features))
        if n_features == 1:
            axes = [axes]
        
        for idx, col in enumerate(self.categorical_features):
            value_counts = self.df[col].value_counts()
            axes[idx].bar(range(len(value_counts)), value_counts.values, color='lightcoral', edgecolor='black')
            axes[idx].set_xticks(range(len(value_counts)))
            axes[idx].set_xticklabels(value_counts.index, rotation=45, ha='right')
            axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Count')
            axes[idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if output_dir:
            plt.savefig(f'{output_dir}/categorical_distributions.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    def plot_feature_target_relationship(self, output_dir: Optional[str] = None) -> None:
        """
        Visualize relationships between features and target.
        
        Args:
            output_dir: Optional directory to save plots
        """
        # Numerical features vs target
        if self.numerical_features:
            n_features = len(self.numerical_features)
            fig, axes = plt.subplots(n_features, 1, figsize=(12, 4*n_features))
            if n_features == 1:
                axes = [axes]
            
            for idx, col in enumerate(self.numerical_features):
                sns.boxplot(x=self.target_column, y=col, data=self.df, ax=axes[idx], palette='Set2')
                axes[idx].set_title(f'{col} by {self.target_column}', fontsize=12, fontweight='bold')
                axes[idx].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            if output_dir:
                plt.savefig(f'{output_dir}/feature_target_numerical.png', dpi=100, bbox_inches='tight')
            plt.show()
        
        # Categorical features vs target
        if self.categorical_features:
            n_features = len(self.categorical_features)
            fig, axes = plt.subplots(n_features, 1, figsize=(10, 4*n_features))
            if n_features == 1:
                axes = [axes]
            
            for idx, col in enumerate(self.categorical_features):
                crosstab = pd.crosstab(self.df[col], self.df[self.target_column], normalize='index') * 100
                crosstab.plot(kind='bar', ax=axes[idx], stacked=False)
                axes[idx].set_title(f'{col} vs {self.target_column}', fontsize=12, fontweight='bold')
                axes[idx].set_ylabel('Percentage (%)')
                axes[idx].legend(title=self.target_column)
                axes[idx].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            if output_dir:
                plt.savefig(f'{output_dir}/feature_target_categorical.png', dpi=100, bbox_inches='tight')
            plt.show()
    
    def run_full_inspection(self, output_dir: Optional[str] = None) -> None:
        """
        Execute complete inspection workflow.
        
        Args:
            output_dir: Optional directory to save outputs
        """
        print("\n\n" + "=" * 80)
        print("STARTING COMPREHENSIVE FEATURE DISTRIBUTION INSPECTION")
        print("=" * 80)
        
        # Run all analyses
        self.dataset_overview()
        self.numerical_summary_statistics()
        self.outlier_analysis()
        self.categorical_analysis()
        self.target_distribution()
        self.feature_target_comparison()
        self.data_quality_checks()
        self.generate_report(save_to_file=f'{output_dir}/distribution_report.txt' if output_dir else None)
        
        # Create visualizations
        self.plot_numerical_distributions(output_dir=output_dir)
        self.plot_categorical_distributions(output_dir=output_dir)
        self.plot_feature_target_relationship(output_dir=output_dir)
        
        print("\n" + "=" * 80)
        print("INSPECTION COMPLETE")
        print("=" * 80)


def inspect_data(
    df: pd.DataFrame, 
    target_column: str,
    output_dir: Optional[str] = None
) -> DistributionInspector:
    """
    Convenience function to run full distribution inspection.
    
    Args:
        df: DataFrame to inspect
        target_column: Target variable name
        output_dir: Optional output directory for plots and report
        
    Returns:
        DistributionInspector instance
    """
    inspector = DistributionInspector(df, target_column)
    inspector.run_full_inspection(output_dir=output_dir)
    return inspector
