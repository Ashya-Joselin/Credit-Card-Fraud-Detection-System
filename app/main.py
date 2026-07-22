from fastapi import FastAPI
from app.model_loader import load_model
from model.risk_logic import assign_risk
from app.schemas import Transaction
import numpy as np

app = FastAPI()
model = load_model()

@app.post("/predict")
def predict(transaction: Transaction):
    features = np.array(transaction.features).reshape(1, -1)

    probability = model.predict_proba(features)[0][1]
    risk_level = assign_risk(probability)

    return {
        "fraud_probability": float(probability),
        "risk_level": risk_level
    }