import joblib
import torch
import numpy as np
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

# -----------------------------
# Load Models
# -----------------------------
data = joblib.load("moe_experts.pkl")

scaler = data["scaler"]
experts = data["experts"]
continuous_cols = data["continuous_cols"]
binary_cols = data["binary_cols"]
train_means = data.get("train_means", None)

gating_model = torch.jit.load("moe_gating_jit.pt")
gating_model.eval()

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(title="MoE Glucose Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Input Schema (RAW)
# -----------------------------
class InputData(BaseModel):
    Age: float
    Blood_Glucose_Level_BGL: float
    Diastolic_Blood_Pressure: float
    Systolic_Blood_Pressure: float
    Heart_Rate: float
    Body_Temperature: float
    SPO2: float
    Sweating_Y_N: int
    Shivering_Y_N: int


# -----------------------------
# Preprocessing Pipeline
# -----------------------------
def preprocess_pipeline(df):
    df = df.copy()

    # Rename to match training
    df = df.rename(columns={
        "Blood_Glucose_Level_BGL": "Blood Glucose Level(BGL)",
        "Diastolic_Blood_Pressure": "Diastolic Blood Pressure",
        "Systolic_Blood_Pressure": "Systolic Blood Pressure",
        "Heart_Rate": "Heart Rate",
        "Body_Temperature": "Body Temperature",
        "Sweating_Y_N": "Sweating (Y/N)",
        "Shivering_Y_N": "Shivering (Y/N)"
    })

    # Ensure all columns exist
    for col in continuous_cols + binary_cols:
        if col not in df:
            df[col] = 0

    # Correct order
    df = df[continuous_cols + binary_cols]

    # Fill NA
    if train_means is not None:
        df[continuous_cols] = df[continuous_cols].fillna(train_means)
    else:
        df[continuous_cols] = df[continuous_cols].fillna(df[continuous_cols].mean())

    # Scale
    X_cont = scaler.transform(df[continuous_cols])
    X_bin = df[binary_cols].values

    X = np.hstack([X_cont, X_bin])

    return X.astype(np.float32)


# -----------------------------
# Expert Outputs
# -----------------------------
def get_expert_outputs(models, X):
    probs = []
    for model in models:
        p = model.predict_proba(X)[:, 1]
        probs.append(p)
    return np.vstack(probs).T.astype(np.float32)


# -----------------------------
# Core Inference (SHARED)
# -----------------------------
def run_inference(X):
    expert_probs = get_expert_outputs(experts, X)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    expert_tensor = torch.tensor(expert_probs, dtype=torch.float32)

    with torch.no_grad():
        weights = gating_model(X_tensor)
        final_probs = torch.sum(weights * expert_tensor, dim=1).numpy()

    preds = (final_probs > 0.5).astype(int)
    confidence = np.abs(final_probs - 0.5) * 2

    return preds, final_probs, confidence


# -----------------------------
# Endpoint 1: RAW INPUT
# -----------------------------
@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([data.dict()])

    X = preprocess_pipeline(df)

    preds, probs, conf = run_inference(X)

    return {
        "prediction": "YES" if preds[0] == 1 else "NO",
        "confidence": round(float(conf[0]) * 100, 2)
    }


# -----------------------------
# Endpoint 2: PREPROCESSED INPUT
# -----------------------------
@app.post("/predict_raw")
def predict_raw(features: List[float]):
    X = np.array(features, dtype=np.float32).reshape(1, -1)

    preds, probs, conf = run_inference(X)

    return {
        "prediction": int(preds[0]),
        "probability": float(probs[0]),
        "confidence": float(conf[0])
    }

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("home.html", "r", encoding="utf-8") as f:
        return f.read()