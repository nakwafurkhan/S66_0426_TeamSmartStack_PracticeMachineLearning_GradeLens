import streamlit as st
import pandas as pd
import os

from src.config import Config
from src.predict import predict
from src.persistence import load_artifacts

def main():
    st.set_page_config(page_title="GradeLens MVP Dashboard", layout="wide")
    st.title("GradeLens MVP Dashboard")
    st.write("Upload a CSV file containing new student data to predict their performance category.")

    # Check if model artifacts exist
    if not os.path.exists(Config.MODEL_PATH) or not os.path.exists(Config.PIPELINE_PATH):
        st.warning("Model or pipeline not found! Please run the training pipeline first.")
        st.code("python main.py")
        return

    # File uploader
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            # Read data
            df = pd.read_csv(uploaded_file)
            st.subheader("Preview of Uploaded Data")
            st.dataframe(df.head())

            if st.button("Generate Predictions"):
                with st.spinner("Loading artifacts and generating predictions..."):
                    model, pipeline = load_artifacts(Config.MODEL_PATH, Config.PIPELINE_PATH)
                    
                    # Generate predictions
                    predictions = predict(df, model, pipeline)
                    
                    # Combine original data with predictions
                    results_df = df.copy()
                    results_df['Predicted_Performance'] = predictions
                    
                    st.success("Predictions generated successfully!")
                    
                    # Display results
                    st.subheader("Prediction Results")
                    st.dataframe(results_df)
                    
                    # Provide download option
                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name='gradelens_predictions.csv',
                        mime='text/csv',
                    )
        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
