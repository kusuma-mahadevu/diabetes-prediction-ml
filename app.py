import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model.pkl")

st.title("Diabetes Prediction App")

# User inputs
age = st.number_input("Age", min_value=1, max_value=100)
gender = st.selectbox("Gender", ["Male", "Female"])
hypertension = st.selectbox("Hypertension", [0, 1])
heart_disease = st.selectbox("Heart Disease", [0, 1])
smoking_history = st.selectbox("Smoking History", ["never", "former", "current"])
bmi = st.number_input("BMI")
HbA1c_level = st.number_input("HbA1c Level")
blood_glucose_level = st.number_input("Blood Glucose Level")

# Convert inputs
gender = 1 if gender == "Male" else 0

smoking_map = {
    "never": 0,
    "former": 1,
    "current": 2
}
smoking_history = smoking_map[smoking_history]

# Prediction
if st.button("Predict"):
    input_data = np.array([[age, gender, hypertension, heart_disease,
                            smoking_history, bmi, HbA1c_level,
                            blood_glucose_level]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Diabetes Detected")
    else:
        st.success("✅ No Diabetes")