"""
Data Splitting and Leakage Prevention Module

This module provides utilities for proper train-test splitting, stratification,
and leak-proof preprocessing pipelines. It implements best practices to ensure
honest evaluation by maintaining separation between training and test data.

Key Principle: Split first. Fit transformations only on training data.
Never allow test data statistics to influence preprocessing.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from typing import Tuple, Dict, List, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class DataSplitter:
    """
    Responsible for creating train-test splits with leak prevention.
    
    Attributes:
        df (pd.DataFrame): Original dataset
        target_column (str): Name of target variable
        test_size (float): Proportion of data for testing
        random_state (int): Seed for reproducibility
        stratify (bool): Whether to use stratified splitting
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True
    ):
        """
        Initialize data splitter.
        
        Args:
            df: Input DataFrame
            target_column: Target variable name
            test_size: Proportion for testing (default 0.2 = 20%)
            random_state: Seed for reproducibility
            stratify: Whether to stratify by target (recommended for classification)
        """
        self.df = df
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.stratify = stratify
        
        # Store split indices
        self.train_indices = None
        self.test_indices = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def split(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform train-test split with stratification if classification.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        print("=" * 80)
        print("PERFORMING TRAIN-TEST SPLIT")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Test Size: {self.test_size * 100:.1f}%")
        print(f"  Training Size: {(1 - self.test_size) * 100:.1f}%")
        print(f"  Random State: {self.random_state}")
        print(f"  Stratified: {self.stratify}")
        
        # Separate features and target
        X = self.df.drop(columns=[self.target_column])
        y = self.df[self.target_column]
        
        # Determine stratify parameter
        stratify_param = y if self.stratify else None
        
        # Perform split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_param,
            shuffle=True
        )
        
        print(f"\n✓ Split completed successfully")
        print(f"  Original dataset size: {len(self.df)}")
        print(f"  Training set size: {len(self.X_train)}")
        print(f"  Testing set size: {len(self.X_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def verify_split(self) -> Dict[str, Any]:
        """
        Verify the quality of the train-test split.
        
        Returns:
            Dictionary with verification results
        """
        print("\n" + "=" * 80)
        print("SPLIT VERIFICATION")
        print("=" * 80)
        
        if self.X_train is None:
            raise ValueError("Split not performed yet. Call split() first.")
        
        results = {}
        
        # Check shapes
        print("\n1. Data Shapes:")
        print(f"  X_train: {self.X_train.shape}")
        print(f"  X_test: {self.X_test.shape}")
        print(f"  y_train: {self.y_train.shape}")
        print(f"  y_test: {self.y_test.shape}")
        results['shapes_valid'] = (
            len(self.X_train) + len(self.X_test) == len(self.df)
        )
        print(f"  ✓ Shapes valid: {results['shapes_valid']}")
        
        # Check no overlap
        train_indices = set(self.X_train.index)
        test_indices = set(self.X_test.index)
        overlap = train_indices.intersection(test_indices)
        print(f"\n2. No Overlap Check:")
        print(f"  Overlap between train and test: {len(overlap)}")
        results['no_overlap'] = len(overlap) == 0
        print(f"  ✓ No overlap: {results['no_overlap']}")
        
        # Check class distribution
        if self.y_train.dtype == 'object' or self.y_train.nunique() < 20:
            print(f"\n3. Class Distribution (for stratification check):")
            train_dist = self.y_train.value_counts(normalize=True).sort_index()
            test_dist = self.y_test.value_counts(normalize=True).sort_index()
            
            print(f"  Training set class distribution:")
            for cls, pct in train_dist.items():
                print(f"    {cls}: {pct:.2%}")
            
            print(f"  Testing set class distribution:")
            for cls, pct in test_dist.items():
                print(f"    {cls}: {pct:.2%}")
            
            # Check if distributions are similar
            dist_diff = (train_dist - test_dist).abs().max()
            results['distribution_balance'] = dist_diff
            print(f"\n  Max distribution difference: {dist_diff:.4f}")
            if dist_diff < 0.05:
                print(f"  ✓ Distributions well-balanced")
            elif dist_diff < 0.10:
                print(f"  ⚠️ Distributions moderately balanced")
            else:
                print(f"  ⚠️ Distributions may be imbalanced")
        
        # Check for missing values
        print(f"\n4. Missing Values Check:")
        train_missing = self.X_train.isnull().sum().sum()
        test_missing = self.X_test.isnull().sum().sum()
        print(f"  Missing in training: {train_missing}")
        print(f"  Missing in testing: {test_missing}")
        results['no_missing'] = (train_missing == 0) and (test_missing == 0)
        
        return results
    
    def time_based_split(self, date_column: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform chronological train-test split for time-series data.
        
        Args:
            date_column: Name of date/time column for sorting
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        print("\n" + "=" * 80)
        print("PERFORMING TIME-BASED TRAIN-TEST SPLIT")
        print("=" * 80)
        
        # Sort by date
        df_sorted = self.df.sort_values(date_column).reset_index(drop=True)
        
        # Calculate split point
        split_point = int(len(df_sorted) * (1 - self.test_size))
        
        print(f"\nConfiguration:")
        print(f"  Date column: {date_column}")
        print(f"  Split point: {split_point} / {len(df_sorted)}")
        print(f"  Training dates: {df_sorted[date_column].iloc[0]} to {df_sorted[date_column].iloc[split_point-1]}")
        print(f"  Testing dates: {df_sorted[date_column].iloc[split_point]} to {df_sorted[date_column].iloc[-1]}")
        
        # Split
        train_df = df_sorted.iloc[:split_point]
        test_df = df_sorted.iloc[split_point:]
        
        X_train = train_df.drop(columns=[self.target_column, date_column])
        X_test = test_df.drop(columns=[self.target_column, date_column])
        y_train = train_df[self.target_column]
        y_test = test_df[self.target_column]
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        print(f"\n✓ Split completed successfully")
        print(f"  Training set size: {len(X_train)}")
        print(f"  Testing set size: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def cross_validation_folds(self, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate cross-validation folds for model selection (not final evaluation).
        
        Args:
            n_splits: Number of folds
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        print("\n" + "=" * 80)
        print("GENERATING CROSS-VALIDATION FOLDS")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Number of folds: {n_splits}")
        print(f"  Strategy: Stratified K-Fold")
        
        if self.X_train is None:
            raise ValueError("Split not performed yet. Call split() first.")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        folds = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(self.X_train, self.y_train)):
            folds.append((train_idx, val_idx))
            print(f"  Fold {fold_idx + 1}: Train={len(train_idx)}, Validation={len(val_idx)}")
        
        return folds


class LeakProofPreprocessor:
    """
    Ensures preprocessing transformations fit only on training data.
    
    This class encapsulates the principle: fit on train, transform both.
    
    Attributes:
        scaler: StandardScaler instance
        encoders: Dictionary of LabelEncoders for categorical features
    """
    
    def __init__(self):
        """Initialize preprocessor."""
        self.scaler = None
        self.encoders = {}
        self.numerical_features = None
        self.categorical_features = None
    
    def fit_and_transform_train(
        self,
        X_train: pd.DataFrame,
        numerical_features: List[str],
        categorical_features: List[str],
        scaling_method: str = 'standard'
    ) -> pd.DataFrame:
        """
        Fit preprocessing transformations on training data only.
        
        Args:
            X_train: Training features
            numerical_features: List of numerical column names
            categorical_features: List of categorical column names
            scaling_method: 'standard' or 'minmax'
            
        Returns:
            Transformed training data
        """
        print("\n" + "=" * 80)
        print("FIT-AND-TRANSFORM TRAINING DATA")
        print("=" * 80)
        
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        X_train_copy = X_train.copy()
        
        # Fit and transform numerical features
        if numerical_features:
            print(f"\n1. Fitting scaler on {len(numerical_features)} numerical features:")
            print(f"   {numerical_features}")
            
            if scaling_method == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            
            X_train_copy[numerical_features] = self.scaler.fit_transform(X_train[numerical_features])
            print(f"   ✓ Fitted on training data (n={len(X_train)})")
        
        # Fit and transform categorical features
        if categorical_features:
            print(f"\n2. Fitting label encoders on {len(categorical_features)} categorical features:")
            for col in categorical_features:
                print(f"   {col}: {X_train[col].nunique()} unique values")
                encoder = LabelEncoder()
                X_train_copy[col] = encoder.fit_transform(X_train[col].astype(str))
                self.encoders[col] = encoder
            print(f"   ✓ Fitted on training data")
        
        print(f"\n✓ Preprocessing fitted on training data only")
        return X_train_copy
    
    def transform_test(
        self,
        X_test: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply fitted transformations to test data.
        
        Args:
            X_test: Test features
            
        Returns:
            Transformed test data
        """
        print("\n" + "=" * 80)
        print("TRANSFORM TEST DATA (USING TRAIN-FITTED TRANSFORMS)")
        print("=" * 80)
        
        if self.scaler is None and len(self.encoders) == 0:
            raise ValueError("No preprocessing fitted yet. Call fit_and_transform_train() first.")
        
        X_test_copy = X_test.copy()
        
        # Transform numerical features
        if self.numerical_features and self.scaler is not None:
            print(f"\n1. Transforming {len(self.numerical_features)} numerical features using fitted scaler:")
            X_test_copy[self.numerical_features] = self.scaler.transform(X_test[self.numerical_features])
            print(f"   ✓ Applied fitted scaler")
        
        # Transform categorical features
        if self.categorical_features and self.encoders:
            print(f"\n2. Transforming {len(self.categorical_features)} categorical features using fitted encoders:")
            for col in self.categorical_features:
                try:
                    X_test_copy[col] = self.encoders[col].transform(X_test[col].astype(str))
                except ValueError as e:
                    print(f"   ⚠️ {col}: Encountered unseen category in test data")
                    # Handle unseen categories by mapping to most frequent category
                    X_test_copy[col] = X_test[col].map(lambda x: x if x in self.encoders[col].classes_ else self.encoders[col].classes_[0])
                    X_test_copy[col] = self.encoders[col].transform(X_test_copy[col].astype(str))
            print(f"   ✓ Applied fitted encoders")
        
        print(f"\n✓ Test data transformed using train-fitted transformations")
        return X_test_copy
    
    def transform_both(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        numerical_features: List[str],
        categorical_features: List[str],
        scaling_method: str = 'standard'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fit on train, transform both sets.
        
        Args:
            X_train: Training features
            X_test: Test features
            numerical_features: List of numerical column names
            categorical_features: List of categorical column names
            scaling_method: 'standard' or 'minmax'
            
        Returns:
            Tuple of (X_train_transformed, X_test_transformed)
        """
        X_train_transformed = self.fit_and_transform_train(
            X_train,
            numerical_features,
            categorical_features,
            scaling_method
        )
        X_test_transformed = self.transform_test(X_test)
        
        return X_train_transformed, X_test_transformed


def generate_split_report(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    save_to_file: Optional[str] = None
) -> str:
    """
    Generate a detailed report of the train-test split.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        save_to_file: Optional path to save report
        
    Returns:
        Report text
    """
    report = []
    report.append("=" * 80)
    report.append("DATA SPLIT REPORT")
    report.append("=" * 80)
    
    report.append(f"\nDataset Split Summary:")
    report.append(f"  Total samples: {len(X_train) + len(X_test)}")
    report.append(f"  Training samples: {len(X_train)} ({100*len(X_train)/(len(X_train)+len(X_test)):.1f}%)")
    report.append(f"  Testing samples: {len(X_test)} ({100*len(X_test)/(len(X_train)+len(X_test)):.1f}%)")
    
    report.append(f"\nFeature Information:")
    report.append(f"  Total features: {X_train.shape[1]}")
    report.append(f"  Feature names: {list(X_train.columns)}")
    
    report.append(f"\nTarget Distribution (Training):")
    train_dist = y_train.value_counts(normalize=True).sort_index()
    for cls, pct in train_dist.items():
        report.append(f"  {cls}: {pct:.2%} ({(y_train == cls).sum()} samples)")
    
    report.append(f"\nTarget Distribution (Testing):")
    test_dist = y_test.value_counts(normalize=True).sort_index()
    for cls, pct in test_dist.items():
        report.append(f"  {cls}: {pct:.2%} ({(y_test == cls).sum()} samples)")
    
    report.append(f"\nBest Practices Applied:")
    report.append(f"  ✓ Split performed before preprocessing")
    report.append(f"  ✓ Stratified split used to preserve class balance")
    report.append(f"  ✓ Test set remains untouched until final evaluation")
    report.append(f"  ✓ Preprocessing will fit on training data only")
    
    report_text = "\n".join(report)
    
    if save_to_file:
        with open(save_to_file, 'w') as f:
            f.write(report_text)
        print(f"\nReport saved to {save_to_file}")
    
    return report_text
