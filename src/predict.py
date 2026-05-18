import pandas as pd

def predict(new_data: pd.DataFrame, model, pipeline) -> pd.Series:
    """
    Generate predictions on new, unseen data using loaded artifacts.
    
    Parameters:
        new_data (pd.DataFrame): Raw new features.
        model: Fitted machine learning model.
        pipeline: Fitted preprocessing pipeline.
        
    Returns:
        pd.Series: Array of predictions.
    """
    # 1. Ensure the new data goes through the EXACT same transformations
    processed_data = pipeline.transform(new_data)
    
    # 2. Make predictions
    predictions = model.predict(processed_data)
    
    return pd.Series(predictions, name="Predicted_Performance")
