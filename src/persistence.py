import os
import joblib

def save_artifacts(model, pipeline, model_path: str, pipeline_path: str) -> None:
    """
    Save the trained model and preprocessing pipeline to disk.
    
    Parameters:
        model: Fitted machine learning model.
        pipeline: Fitted preprocessing pipeline.
        model_path (str): Path to save the model.
        pipeline_path (str): Path to save the pipeline.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(pipeline_path), exist_ok=True)
    
    joblib.dump(model, model_path)
    joblib.dump(pipeline, pipeline_path)

def load_artifacts(model_path: str, pipeline_path: str) -> tuple:
    """
    Load serialized model and preprocessing pipeline from disk.
    
    Parameters:
        model_path (str): Path to the saved model artifact.
        pipeline_path (str): Path to the saved pipeline artifact.
        
    Returns:
        tuple: (fitted_model, fitted_pipeline)
    """
    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)
    return model, pipeline
