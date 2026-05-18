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

def split_data(df: pd.DataFrame, target_column: str, test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into train and test sets.
    
    Parameters:
        df (pd.DataFrame): The full dataframe.
        target_column (str): The column to predict.
        test_size (float): Proportion of data for testing.
        random_state (int): Random seed for reproducibility.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
