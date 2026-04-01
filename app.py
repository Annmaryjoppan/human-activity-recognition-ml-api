from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib

app = FastAPI(
    title="Human Activity Recognition API",
    description="Predicts human activity from smartphone sensor features",
    version="1.0.0"
)

# Load trained model
model = joblib.load("model.pkl")

# Activity labels
activity_map = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}


# Input schema
class FeaturesInput(BaseModel):
    features: List[float]


# Home route
@app.get("/")
def home():
    return {
        "message": "HAR API is running successfully 🚀"
    }


# Prediction route
@app.post("/predict")
def predict(data: FeaturesInput):
    prediction = model.predict([data.features])

    activity = activity_map[int(prediction[0])]

    return {
        "predicted_activity": activity
    }