import streamlit as st
import numpy as np
import pickle

# Page config
st.set_page_config(page_title="Wine Cultivar Prediction", layout="centered")

st.title("🍷 Wine Cultivar Origin Prediction System")
st.write("Enter the wine chemical properties to predict its cultivar (origin/class).")

# Load model and scaler
with open("model/wine_cultivar_model.pkl", "rb") as file:
    model, scaler = pickle.load(file)

st.subheader("Chemical Properties Input")

# User inputs
alcohol = st.number_input("Alcohol", min_value=0.0, max_value=20.0, value=13.0, step=0.1)
malic_acid = st.number_input("Malic Acid", min_value=0.0, max_value=5.0, value=2.0, step=0.01)
ash = st.number_input("Ash", min_value=0.0, max_value=5.0, value=2.4, step=0.01)
alcalinity_of_ash = st.number_input("Alcalinity of Ash", min_value=0.0, max_value=40.0, value=18.0, step=0.1)
magnesium = st.number_input("Magnesium", min_value=0.0, max_value=200.0, value=100.0, step=1.0)
flavanoids = st.number_input("Flavanoids", min_value=0.0, max_value=10.0, value=2.0, step=0.01)

# Prepare input for prediction
input_data = np.array([[alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, flavanoids]])
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict Wine Cultivar"):
    prediction = model.predict(input_scaled)
    result = f"Cultivar {prediction[0]+1}"  # Add 1 for user-friendly labeling
    st.success(f"Predicted Wine Cultivar: {result}")
