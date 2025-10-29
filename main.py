from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json
import numpy as np
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

# ✅ Create FastAPI instance
app = FastAPI(title="Manufacturing Parts Prediction API")

# Enable CORS (so Streamlit can connect later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model, scaler, and feature names
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# Request body format
class ManufacturingInput(BaseModel):
    data: dict

@app.get("/")
def home():
    return {"message": "Welcome to the Manufacturing Prediction API"}

@app.post("/predict")
def predict(input_data: ManufacturingInput):
    try:
        df = pd.DataFrame([input_data.data])
        df = df.reindex(columns=feature_columns, fill_value=0)
        df_scaled = scaler.transform(df)
        prediction = model.predict(df_scaled)[0]
        return {"prediction": float(prediction)}
    except Exception as e:
        return {"error": str(e)}
