import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple



def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and drop duplicates.
    
    Parameters:
        df (pd.DataFrame): Raw DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Fill missing values (for numerical features, using median)
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col] = df[col].fillna(df[col].median())
        
    return df

def split_data(df: pd.DataFrame, target_column: str, all_features: list, test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into train and test sets with explicit feature definitions.
    
    Parameters:
        df (pd.DataFrame): The full dataframe.
        target_column (str): The column to predict.
        all_features (list): Explicit list of allowed feature columns.
        test_size (float): Proportion of data for testing.
        random_state (int): Random seed for reproducibility.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    assert target_column in df.columns, f"Target '{target_column}' not found in dataset"
    assert target_column not in all_features, "Target leaked into features!"
    
    # Explicit separation to prevent leakage
    X = df[all_features]
    y = df[target_column]
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True)}")
    
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
