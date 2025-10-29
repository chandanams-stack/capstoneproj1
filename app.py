# app.py
import streamlit as st
import json
import requests
import numpy as np

# Title and setup
st.set_page_config(page_title="Manufacturing Prediction App", layout="centered")
st.title("🏭 Manufacturing Parts Per Hour Predictor")
st.write("Enter manufacturing parameters below and click **Predict** to estimate the output.")

# Load feature columns dynamically
try:
    with open("feature_columns.json", "r") as f:
        feature_columns = json.load(f)
except Exception as e:
    st.error(f"❌ Could not load feature_columns.json: {e}")
    st.stop()

# Create input fields dynamically
st.subheader("🔧 Input Parameters")
user_inputs = {}

for col in feature_columns:
    user_inputs[col] = st.number_input(f"{col}", value=0.0, step=0.1)

# Prediction button
if st.button("🔮 Predict Parts Per Hour"):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"data": user_inputs}
        )

        if response.status_code == 200:
            result = response.json()
            if "prediction" in result:
                st.success(f"✅ Predicted Parts Per Hour: **{result['prediction']:.2f}**")
            else:
                st.error(f"⚠️ Error: {result.get('error', 'Unknown error')}")
        else:
            st.error(f"⚠️ Server returned status code: {response.status_code}")
    except Exception as e:
        st.error(f"❌ Connection error: {e}")

st.markdown("---")
st.caption("Developed with ❤️ using FastAPI + Streamlit")


