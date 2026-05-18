import pandas as pd
import matplotlib.pyplot as plt
import os
from src.config import Config

def main():
    print("Loading data for EDA...")
    df = pd.read_csv(Config.DATA_RAW_PATH)
    
    print("\n--- Summary Statistics ---")
    print(df[Config.NUMERICAL_FEATURES].describe())
    
    print("\n--- Skewness ---")
    print(df[Config.NUMERICAL_FEATURES].skew())
    
    print("\n--- Categorical Frequencies ---")
    for col in Config.CATEGORICAL_FEATURES:
        print(f"\n{col} Value Counts:")
        print(df[col].value_counts(normalize=True))
        
    print("\n--- Target Distribution ---")
    print(df[Config.TARGET_COLUMN].value_counts(normalize=True))
    
    # Visualizations
    print("\nGenerating visualizations...")
    os.makedirs('notebooks/plots', exist_ok=True)
    
    # 1. Histograms for Numerical Features
    df[Config.NUMERICAL_FEATURES].hist(bins=20, figsize=(12, 8))
    plt.suptitle("Histograms of Numerical Features")
    plt.tight_layout()
    plt.savefig('notebooks/plots/numerical_histograms.png')
    plt.close()
    
    # 2. Boxplots to check for Outliers
    plt.figure(figsize=(12, 6))
    df[Config.NUMERICAL_FEATURES].boxplot()
    plt.title("Boxplots of Numerical Features")
    plt.savefig('notebooks/plots/numerical_boxplots.png')
    plt.close()
    
    # 3. Target comparison for a key feature
    plt.figure(figsize=(8, 6))
    df.boxplot(column='Assignments_Avg', by=Config.TARGET_COLUMN)
    plt.title("Assignments Average by Performance Category")
    plt.suptitle("")
    plt.savefig('notebooks/plots/target_comparison_assignments.png')
    plt.close()

    print("EDA complete. Plots saved to notebooks/plots/")

if __name__ == "__main__":
    main()
