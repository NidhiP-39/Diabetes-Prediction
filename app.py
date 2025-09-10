import streamlit as st
import joblib
import numpy as np

# Load trained model and scaler
model = joblib.load("C:\Users\mishr\OneDrive\Desktop\Internproj\neutral_diabetes_dataset.xlsx")
scaler = joblib.load("scaler.pkl")

st.title("🩺 Diabetes Prediction App (Fixed Model)")

# Input fields
preg = st.number_input("Pregnancies", 0, 20, step=1)
glucose = st.number_input("Glucose Level", 0, 200)
bp = st.number_input("Blood Pressure", 0, 150)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

if st.button("Predict"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    result = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    if result == 1:
        st.error(f"🚨 Likely Diabetic (Confidence: {proba:.2%})")
    else:
        st.success(f"✅ Not Diabetic (Confidence: {1 - proba:.2%})")
