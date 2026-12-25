"""Predictive Maintenance API - serves the failure-prediction model.

Loads model.bin (trained by train.py) and exposes:
  GET  /health   - liveness probe
  POST /predict  - failure probability for one machine reading

Run locally:
    uvicorn predict:app --host 0.0.0.0 --port 9696
"""

import pickle

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

MODEL_FILE = "model.bin"

with open(MODEL_FILE, "rb") as f_in:
    bundle = pickle.load(f_in)

pipeline = bundle["pipeline"]
THRESHOLD = bundle["threshold"]
VERSION = bundle["model_version"]


class MachineData(BaseModel):
    """One sensor reading - same fields and units as the training data."""

    type: Literal["L", "M", "H"]                       # product variant
    air_temperature: float = Field(gt=250, lt=350)     # K    (data: 295.3–304.5)
    process_temperature: float = Field(gt=250, lt=350) # K    (data: 305.7–313.8)
    rotational_speed: int = Field(gt=0, le=5000)       # rpm  (data: 1168–2886)
    torque: float = Field(ge=0, le=150)                # Nm   (data: 3.8–76.6)
    tool_wear: int = Field(ge=0, le=500)               # min  (data: 0–253)


app = FastAPI(title="Predictive Maintenance API", version=VERSION)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION}


@app.post("/predict")
def predict(machine: MachineData):
    # Rebuild the engineered features EXACTLY like train.py
    df = pd.DataFrame(
        [
            {
                "type": machine.type,
                "air_temperature": machine.air_temperature,
                "process_temperature": machine.process_temperature,
                "rotational_speed": machine.rotational_speed,
                "torque": machine.torque,
                "tool_wear": machine.tool_wear,
            }
        ]
    )
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["power_kw"] = (
        df["torque"] * df["rotational_speed"] * (2 * np.pi / 60) / 1000
    )
    df["strain"] = df["tool_wear"] * df["torque"]

    prob = float(pipeline.predict_proba(df)[:, 1][0])
    pred = int(prob >= THRESHOLD)

    return {
        "failure_probability": round(prob, 4),
        "failure_prediction": pred,
        "model_version": VERSION,
    }