import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Engine Predictive Maintenance", layout="centered")
st.title("Engine Health & Predictive Maintenance")
st.write("Enter real-time engine sensor readings to assess failure risk.")

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")

model = load_model()

col1, col2 = st.columns(2)
with col1:
    rpm = st.number_input("Engine RPM", min_value=0.0, max_value=5000.0, value=750.0)
    lub_oil_pressure = st.number_input("Lub Oil Pressure (bar/kPa)", min_value=0.0, max_value=20.0, value=3.0)
    fuel_pressure = st.number_input("Fuel Pressure (bar/kPa)", min_value=0.0, max_value=30.0, value=6.5)

with col2:
    coolant_pressure = st.number_input("Coolant Pressure (bar/kPa)", min_value=0.0, max_value=20.0, value=2.5)
    lub_oil_temp = st.number_input("Lub Oil Temperature (°C)", min_value=0.0, max_value=150.0, value=77.0)
    coolant_temp = st.number_input("Coolant Temperature (°C)", min_value=0.0, max_value=150.0, value=78.0)

if st.button("Predict Engine Condition"):
    input_df = pd.DataFrame([{
        "Engine_RPM": rpm,
        "Lub_Oil_Pressure": lub_oil_pressure,
        "Fuel_Pressure": fuel_pressure,
        "Coolant_Pressure": coolant_pressure,
        "Lub_Oil_Temperature": lub_oil_temp,
        "Coolant_Temperature": coolant_temp
    }])

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else None

    if prediction == 1:
        st.error(f"Maintenance Required (Faulty Condition Predicted){f' — Risk Probability: {prob:.1%}' if prob is not None else ''}")
    else:
        st.success(f"Engine Operating Normally{f' — Risk Probability: {prob:.1%}' if prob is not None else ''}")
