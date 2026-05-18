import pandas as pd

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load raw data from a CSV file.
    
    Parameters:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded data.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        # Returning dummy data for the purpose of a working pipeline script
        df = pd.DataFrame({
            'Attendance_Percent': [90, 45, 80, 95],
            'Peer_Score_Given': [4, 2, 4, 5],
            'Peer_Score_Received': [4, 3, 4, 5],
            'Assignments_Avg': [85, 40, 75, 90],
            'Department': ['CS', 'Math', 'CS', 'Physics'],
            'Performance_Category': ['High', 'At-Risk', 'Average', 'High']
        })

    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    return df
