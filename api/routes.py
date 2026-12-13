import pandas as pd
import joblib

from fastapi import APIRouter
from api.schemas import CreditData

from api.monitoring import (
    PREDICTION_REQUESTS,
    PREDICTION_RESULTS,
    PREDICTION_LATENCY
)

router = APIRouter()

model = joblib.load("models/trained/model.pkl")

@router.post("/predict")
def predict(data: CreditData):

    PREDICTION_REQUESTS.inc()

    with PREDICTION_LATENCY.time():

        input_data = pd.DataFrame([data.model_dump()])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

    PREDICTION_RESULTS.labels(
        prediction=str(int(prediction))
    ).inc()

    return {
        "prediction": int(prediction),
        "fraud_probability": float(probability)
    }