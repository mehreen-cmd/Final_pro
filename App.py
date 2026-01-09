
# Install required libraries if not already present in the Streamlit environment
import subprocess
import sys

def install_package(package):
    try:
        __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

install_package("streamlit")
install_package("joblib")
install_package("surprise") # 'scikit-surprise' is imported as 'surprise'

import streamlit as st
import joblib
from surprise import Dataset, KNNBasic, accuracy

# -----------------------------
# Load Trained Model
# -----------------------------
# Make sure 'movie_knn_model.pkl' is in same folder or provide Drive path
MODEL_PATH = "movie_knn_model.pkl"

# Check if the model file exists before loading
import os
if not os.path.exists(MODEL_PATH):
    st.error(f"Error: Model file '{MODEL_PATH}' not found. Please ensure the model is trained and saved.")
    st.stop() # Stop the app if model is not found

model = joblib.load(MODEL_PATH)

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Movie Recommendation System", layout="centered")

# -----------------------------
# Title
# -----------------------------
st.title("🎬 ML-Based Movie Recommendation System")
st.markdown("""
Enter **User ID** and **Movie ID** to predict the rating using KNN-based collaborative filtering.
""")

# -----------------------------
# User Inputs
# -----------------------------
user_id = st.text_input("Enter User ID (e.g., 196)")
movie_id = st.text_input("Enter Movie ID (e.g., 302)")

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict Rating"):
    if user_id.strip() == "" or movie_id.strip() == "":
        st.error("⚠️ Please enter both User ID and Movie ID")
    else:
        try:
            # Predict using the trained model
            # Note: The model was trained with strings as user_id and movie_id
            prediction = model.predict(str(user_id), str(movie_id))
            st.success(f"⭐ Predicted Rating for User {user_id} and Movie {movie_id}: {round(prediction.est, 2)}")
        except Exception as e:
            st.error("⚠️ User ID or Movie ID not found in dataset or an error occurred. Please enter valid IDs.")
            st.write(f"Debug info: {e}")
