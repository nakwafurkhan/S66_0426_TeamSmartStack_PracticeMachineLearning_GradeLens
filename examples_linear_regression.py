"""
Example: End-to-End Linear Regression with MinMaxScaler

This script demonstrates a complete ML workflow:
1. Load and clean data
2. Split with leak prevention
3. Normalize features using MinMaxScaler
4. Train Linear Regression model
5. Evaluate and compare with baseline

Run this script to see the full pipeline in action.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import Config
from src.data_loader import load_data
from src.data_preprocessing import clean_data
from src.data_splitting import DataSplitter
from src.linear_regression import train_linear_regression, LinearRegressionTrainer
from sklearn.preprocessing import MinMaxScaler


def main():
    """
    Execute the complete Linear Regression workflow.
    """
    
    print("\n" + "="*100)
    print("LINEAR REGRESSION WITH MinMaxScaler: COMPLETE WORKFLOW")
    print("="*100)
    
    # ========== STEP 1: Load Data ==========
    print("\n" + "▶"*50)
    print("STEP 1: LOAD AND CLEAN DATA")
    print("▶"*50)
    
    df = load_data(Config.DATA_RAW_PATH)
    print(f"✓ Data loaded: {df.shape}")
    
    df_clean = clean_data(df)
    print(f"✓ Data cleaned: {df_clean.shape}")
    print(f"✓ Columns: {df_clean.columns.tolist()}")
    
    # ========== STEP 2: Split Data ==========
    print("\n" + "▶"*50)
    print("STEP 2: SPLIT DATA WITH LEAK PREVENTION")
    print("▶"*50)
    
    splitter = DataSplitter(
        df=df_clean,
        target_column=Config.TARGET_COLUMN,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=True
    )
    
    X_train, X_test, y_train, y_test = splitter.split()
    
    # ========== STEP 3: Prepare Features ==========
    print("\n" + "▶"*50)
    print("STEP 3: PREPARE AND NORMALIZE FEATURES")
    print("▶"*50)
    
    # For this demo, we'll use numerical features
    # In production, you may encode categorical features
    print(f"\nFeatures to normalize: {Config.NUMERICAL_FEATURES}")
    
    # Extract only numerical features
    numerical_cols = Config.NUMERICAL_FEATURES
    X_train_num = X_train[numerical_cols]
    X_test_num = X_test[numerical_cols]
    
    # ========== STEP 4: Normalize with MinMaxScaler ==========
    print("\n" + "▶"*50)
    print("STEP 4: FIT AND APPLY MinMaxScaler")
    print("▶"*50)
    
    print("\n✓ Creating MinMaxScaler instance")
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    print(f"\n✓ Fitting scaler on TRAINING data only ({len(X_train_num)} samples)")
    print("  Formula: X_scaled = (X - X_min) / (X_max - X_min)")
    scaler.fit(X_train_num)
    
    # Show scaling statistics
    print("\n✓ Scaler fitted with statistics:")
    for i, col in enumerate(numerical_cols):
        print(f"  {col}:")
        print(f"    Min: {scaler.data_min_[i]:.4f} → {0:.4f}")
        print(f"    Max: {scaler.data_max_[i]:.4f} → {1:.4f}")
    
    print(f"\n✓ Transforming TRAINING data")
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train_num),
        columns=numerical_cols,
        index=X_train_num.index
    )
    
    print(f"\n✓ Transforming TEST data using TRAINING-fitted scaler")
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_num),
        columns=numerical_cols,
        index=X_test_num.index
    )
    
    print(f"\n✓ Scaling complete:")
    print(f"  Training set shape: {X_train_scaled.shape}")
    print(f"  Test set shape: {X_test_scaled.shape}")
    
    # ========== STEP 5: Train Linear Regression ==========
    print("\n" + "▶"*50)
    print("STEP 5: TRAIN LINEAR REGRESSION MODEL")
    print("▶"*50)
    
    # For regression, we'll use a numerical feature as target
    # This is a demo; in production use a proper regression target
    target_for_regression = Config.NUMERICAL_FEATURES[0]  # Attendance_Percent
    y_train_reg = X_train_num[target_for_regression]
    y_test_reg = X_test_num[target_for_regression]
    
    # Remove target from features
    feature_cols = [col for col in numerical_cols if col != target_for_regression]
    X_train_for_reg = X_train_scaled[feature_cols]
    X_test_for_reg = X_test_scaled[feature_cols]
    
    print(f"\nRegression Setup:")
    print(f"  Target: {target_for_regression}")
    print(f"  Features: {feature_cols}")
    print(f"  Training samples: {len(X_train_for_reg)}")
    print(f"  Test samples: {len(X_test_for_reg)}")
    
    # Train model
    print(f"\n✓ Training Linear Regression model...")
    trainer = LinearRegressionTrainer(scaling_method='minmax', random_state=42)
    
    # Manually train on already-scaled data
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X_train_for_reg, y_train_reg)
    
    print(f"✓ Model trained successfully")
    print(f"\nModel Parameters:")
    print(f"  Intercept: {model.intercept_:.6f}")
    print(f"\n  Feature Coefficients (importance ranking):")
    coeff_df = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)
    print(coeff_df.to_string(index=False))
    
    # ========== STEP 6: Evaluate ==========
    print("\n" + "▶"*50)
    print("STEP 6: EVALUATE MODEL PERFORMANCE")
    print("▶"*50)
    
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    y_train_pred = model.predict(X_train_for_reg)
    y_test_pred = model.predict(X_test_for_reg)
    
    train_mse = mean_squared_error(y_train_reg, y_train_pred)
    train_mae = mean_absolute_error(y_train_reg, y_train_pred)
    train_r2 = r2_score(y_train_reg, y_train_pred)
    
    test_mse = mean_squared_error(y_test_reg, y_test_pred)
    test_mae = mean_absolute_error(y_test_reg, y_test_pred)
    test_r2 = r2_score(y_test_reg, y_test_pred)
    
    print(f"\n📊 TRAINING SET METRICS:")
    print(f"  MSE: {train_mse:.4f}")
    print(f"  MAE: {train_mae:.4f}")
    print(f"  R²:  {train_r2:.4f}")
    
    print(f"\n📊 TEST SET METRICS:")
    print(f"  MSE: {test_mse:.4f}")
    print(f"  MAE: {test_mae:.4f}")
    print(f"  R²:  {test_r2:.4f}")
    
    # ========== STEP 7: Compare with Baseline ==========
    print("\n" + "▶"*50)
    print("STEP 7: COMPARE WITH BASELINE")
    print("▶"*50)
    
    baseline_pred = np.full_like(y_test_reg, y_train_reg.mean(), dtype=float)
    baseline_mse = mean_squared_error(y_test_reg, baseline_pred)
    baseline_mae = mean_absolute_error(y_test_reg, baseline_pred)
    baseline_r2 = r2_score(y_test_reg, baseline_pred)
    
    print(f"\n🎯 BASELINE (Mean Prediction = {y_train_reg.mean():.4f}):")
    print(f"  MSE: {baseline_mse:.4f}")
    print(f"  MAE: {baseline_mae:.4f}")
    print(f"  R²:  {baseline_r2:.4f}")
    
    print(f"\n📊 MODEL vs BASELINE IMPROVEMENT:")
    mse_improvement = ((baseline_mse - test_mse) / baseline_mse * 100) if baseline_mse != 0 else 0
    mae_improvement = ((baseline_mae - test_mae) / baseline_mae * 100) if baseline_mae != 0 else 0
    r2_improvement = test_r2 - baseline_r2
    
    print(f"  MSE: {mse_improvement:+.1f}%")
    print(f"  MAE: {mae_improvement:+.1f}%")
    print(f"  R²:  {r2_improvement:+.4f}")
    
    if test_r2 > baseline_r2:
        print(f"\n✓ MODEL OUTPERFORMS BASELINE")
    else:
        print(f"\n✗ Baseline performs better - features may not be predictive")
    
    # ========== STEP 8: Summary ==========
    print("\n" + "="*100)
    print("WORKFLOW SUMMARY")
    print("="*100)
    
    summary = f"""
✓ Successfully completed Linear Regression workflow with MinMaxScaler

Key Results:
  • Test R² Score:        {test_r2:.4f} ({test_r2*100:.1f}% variance explained)
  • Test MAE:             {test_mae:.4f}
  • Baseline R²:          {baseline_r2:.4f}
  • Improvement vs Baseline: {r2_improvement:+.4f}
  
Critical Practices Demonstrated:
  ✓ Data split BEFORE preprocessing
  ✓ Scaler fitted on training data ONLY
  ✓ Same scaler applied to test data
  ✓ Model evaluated on held-out test set
  ✓ Compared against naive baseline
  
Next Steps:
  • Try different scaling methods (StandardScaler)
  • Experiment with feature engineering
  • Test other algorithms (Ridge, Lasso)
  • Use cross-validation for robust evaluation
  • Monitor model in production
    """
    
    print(summary)
    print("="*100 + "\n")
    
    return {
        'scaler': scaler,
        'model': model,
        'test_r2': test_r2,
        'test_mae': test_mae,
        'baseline_r2': baseline_r2
    }


if __name__ == "__main__":
    results = main()
