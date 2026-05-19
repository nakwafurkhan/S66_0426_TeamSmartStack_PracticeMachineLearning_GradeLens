"""
Linear Regression Training Module

This module provides utilities for training, evaluating, and comparing Linear Regression models.
It demonstrates a simple, interpretable baseline for regression tasks that complements
the classification-focused Random Forest approach.

Key Features:
    - Train Linear Regression models on normalized features
    - Evaluate performance using regression metrics (MSE, MAE, R²)
    - Compare against baseline (mean/median) predictors
    - Save and load trained models with preprocessing pipelines

Principle:
    Linear models are interpretable and serve as strong baselines for regression.
    Before using complex models (Random Forest, Gradient Boosting), validate that
    simpler linear relationships don't suffice.
"""

from __future__ import annotations

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)


class LinearRegressionTrainer:
    """
    Train and evaluate Linear Regression models with proper preprocessing.
    
    Attributes:
        model: The fitted LinearRegression instance
        scaler: The fitted MinMaxScaler or StandardScaler instance
        feature_names: Names of features used in training
        coefficients: Model coefficients (learned weights)
        intercept: Model intercept (bias term)
    """
    
    def __init__(self, scaling_method: str = "minmax", random_state: int = 42):
        """
        Initialize the Linear Regression trainer.
        
        Args:
            scaling_method: 'minmax' or 'standard' scaler
            random_state: Seed for reproducibility
        """
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.scaling_method = scaling_method
        self.random_state = random_state
        self.coefficients = None
        self.intercept = None
        
    def fit(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        fit_scaler: bool = True
    ) -> LinearRegressionTrainer:
        """
        Fit the Linear Regression model on training data.
        
        CRITICAL: This method fits the scaler ONLY on training data to prevent leakage.
        
        Args:
            X_train: Training features (pd.DataFrame)
            y_train: Training target (pd.Series)
            fit_scaler: Whether to fit and apply scaler (default True)
            
        Returns:
            self (for method chaining)
        """
        print("=" * 80)
        print("TRAINING LINEAR REGRESSION MODEL")
        print("=" * 80)
        
        X_train_copy = X_train.copy()
        self.feature_names = X_train.columns.tolist()
        
        # Fit scaler on training data only (prevent leakage)
        if fit_scaler:
            print(f"\n1. Fitting {self.scaling_method.upper()} scaler on training data:")
            print(f"   Features: {self.feature_names}")
            print(f"   Training samples: {len(X_train)}")
            
            if self.scaling_method == "minmax":
                self.scaler = MinMaxScaler()
                print("   Scaling range: [0, 1]")
            else:
                self.scaler = StandardScaler()
                print("   Scaling: zero mean, unit variance")
            
            X_train_copy = pd.DataFrame(
                self.scaler.fit_transform(X_train_copy),
                columns=self.feature_names,
                index=X_train.index
            )
            print("   ✓ Scaler fitted and applied")
        
        # Train Linear Regression model
        print(f"\n2. Fitting Linear Regression model:")
        print(f"   Method: Ordinary Least Squares (OLS)")
        print(f"   Training samples: {len(X_train_copy)}")
        print(f"   Features: {len(self.feature_names)}")
        
        self.model = LinearRegression()
        self.model.fit(X_train_copy, y_train)
        
        # Store model parameters
        self.coefficients = dict(zip(self.feature_names, self.model.coef_))
        self.intercept = self.model.intercept_
        
        print("   ✓ Model fitted successfully")
        print(f"\n3. Model Parameters:")
        print(f"   Intercept: {self.intercept:.6f}")
        print(f"   Coefficients:")
        for feature, coeff in sorted(self.coefficients.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"     {feature:30s}: {coeff:12.6f}")
        
        print(f"\n✓ Linear Regression training completed")
        return self
    
    def predict(
        self, 
        X: pd.DataFrame,
        apply_scaler: bool = True
    ) -> np.ndarray:
        """
        Make predictions on new data using fitted model and scaler.
        
        Args:
            X: Features to predict on (pd.DataFrame)
            apply_scaler: Whether to apply fitted scaler (default True)
            
        Returns:
            Predictions as numpy array
        """
        if self.model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        X_copy = X.copy()
        
        # Apply scaler if fitted
        if apply_scaler and self.scaler is not None:
            X_copy = pd.DataFrame(
                self.scaler.transform(X_copy),
                columns=self.feature_names,
                index=X.index
            )
        
        # Make predictions
        predictions = self.model.predict(X_copy)
        return predictions
    
    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        apply_scaler: bool = True,
        dataset_name: str = "Test"
    ) -> Dict[str, float]:
        """
        Evaluate model performance on given data.
        
        Args:
            X_test: Test features
            y_test: Test target
            apply_scaler: Whether to apply fitted scaler
            dataset_name: Name for logging (e.g., "Test", "Validation")
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Make predictions
        y_pred = self.predict(X_test, apply_scaler=apply_scaler)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        
        metrics = {
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "r2": float(r2),
            "mape": float(mape)
        }
        
        # Print results
        print(f"\n{'='*80}")
        print(f"LINEAR REGRESSION EVALUATION ({dataset_name.upper()})")
        print(f"{'='*80}")
        print(f"\nMetrics:")
        print(f"  MSE  (Mean Squared Error):        {mse:12.4f}")
        print(f"  RMSE (Root Mean Squared Error):   {rmse:12.4f}")
        print(f"  MAE  (Mean Absolute Error):       {mae:12.4f}")
        print(f"  R²   (Coefficient of Determination): {r2:12.4f}")
        print(f"  MAPE (Mean Absolute % Error):     {mape:12.4f}")
        
        # Interpretation
        print(f"\nInterpretation:")
        if r2 >= 0.7:
            print(f"  ✓ Strong model: Explains {r2*100:.1f}% of variance")
        elif r2 >= 0.5:
            print(f"  ~ Moderate model: Explains {r2*100:.1f}% of variance")
        elif r2 >= 0.3:
            print(f"  ! Weak model: Explains {r2*100:.1f}% of variance")
        else:
            print(f"  ✗ Very weak model: Explains {r2*100:.1f}% of variance")
        
        print(f"\n✓ Evaluation completed")
        return metrics
    
    def compare_with_baseline(
        self,
        y_train: pd.Series,
        y_test: pd.Series,
        X_test: pd.DataFrame,
        apply_scaler: bool = True
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare model performance against baseline (mean prediction).
        
        Args:
            y_train: Training target (to compute baseline mean)
            y_test: Test target
            X_test: Test features (for model predictions)
            apply_scaler: Whether to apply fitted scaler
            
        Returns:
            Dictionary comparing model and baseline metrics
        """
        # Baseline: always predict the training mean
        baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
        
        # Model predictions
        model_pred = self.predict(X_test, apply_scaler=apply_scaler)
        
        # Calculate metrics for both
        baseline_metrics = {
            "mse": float(mean_squared_error(y_test, baseline_pred)),
            "mae": float(mean_absolute_error(y_test, baseline_pred)),
            "r2": float(r2_score(y_test, baseline_pred))
        }
        
        model_metrics = {
            "mse": float(mean_squared_error(y_test, model_pred)),
            "mae": float(mean_absolute_error(y_test, model_pred)),
            "r2": float(r2_score(y_test, model_pred))
        }
        
        # Calculate improvements
        improvements = {
            "mse": float((baseline_metrics["mse"] - model_metrics["mse"]) / baseline_metrics["mse"] * 100) if baseline_metrics["mse"] != 0 else 0,
            "mae": float((baseline_metrics["mae"] - model_metrics["mae"]) / baseline_metrics["mae"] * 100) if baseline_metrics["mae"] != 0 else 0,
            "r2": float(model_metrics["r2"] - baseline_metrics["r2"])
        }
        
        # Print comparison
        print(f"\n{'='*80}")
        print(f"MODEL vs BASELINE COMPARISON")
        print(f"{'='*80}")
        print(f"\nBaseline Strategy: Predict training mean ({y_train.mean():.4f})")
        print(f"\nMetric Comparison:")
        print(f"{'Metric':<15} {'Baseline':<15} {'Model':<15} {'Improvement':<15}")
        print(f"{'-'*60}")
        print(f"{'MSE':<15} {baseline_metrics['mse']:<15.4f} {model_metrics['mse']:<15.4f} {improvements['mse']:>13.1f}%")
        print(f"{'MAE':<15} {baseline_metrics['mae']:<15.4f} {model_metrics['mae']:<15.4f} {improvements['mae']:>13.1f}%")
        print(f"{'R²':<15} {baseline_metrics['r2']:<15.4f} {model_metrics['r2']:<15.4f} {improvements['r2']:>+13.4f}")
        
        if model_metrics["r2"] > baseline_metrics["r2"]:
            print(f"\n✓ Model outperforms baseline!")
        else:
            print(f"\n✗ Baseline performs better. Features may not be predictive.")
        
        return {
            "baseline": baseline_metrics,
            "model": model_metrics,
            "improvements": improvements
        }
    
    def save(self, model_path: str, scaler_path: Optional[str] = None) -> None:
        """
        Save fitted model and scaler to disk.
        
        Args:
            model_path: Path to save the model
            scaler_path: Path to save the scaler (optional)
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        joblib.dump(self.model, model_path)
        print(f"✓ Model saved to {model_path}")
        
        if self.scaler is not None and scaler_path is not None:
            joblib.dump(self.scaler, scaler_path)
            print(f"✓ Scaler saved to {scaler_path}")
    
    def load(self, model_path: str, scaler_path: Optional[str] = None) -> None:
        """
        Load fitted model and scaler from disk.
        
        Args:
            model_path: Path to load the model
            scaler_path: Path to load the scaler (optional)
        """
        self.model = joblib.load(model_path)
        print(f"✓ Model loaded from {model_path}")
        
        if scaler_path is not None:
            self.scaler = joblib.load(scaler_path)
            print(f"✓ Scaler loaded from {scaler_path}")


def train_linear_regression(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaling_method: str = "minmax",
    random_state: int = 42
) -> Tuple[LinearRegressionTrainer, Dict[str, Any]]:
    """
    Convenient function to train and evaluate Linear Regression in one call.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        scaling_method: 'minmax' or 'standard'
        random_state: Seed for reproducibility
        
    Returns:
        Tuple of (trainer, results_dict)
    """
    # Train model
    trainer = LinearRegressionTrainer(scaling_method=scaling_method, random_state=random_state)
    trainer.fit(X_train, y_train)
    
    # Evaluate
    train_metrics = trainer.evaluate(X_train, y_train, dataset_name="Training")
    test_metrics = trainer.evaluate(X_test, y_test, dataset_name="Test")
    
    # Compare with baseline
    comparison = trainer.compare_with_baseline(y_train, y_test, X_test)
    
    results = {
        "trainer": trainer,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "comparison": comparison
    }
    
    return trainer, results
