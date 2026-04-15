from pathlib import Path
import json
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.utils import clean_text

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

app = FastAPI(title="Personality Detection API", version="1.0.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Text to classify")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_path": str(MODEL_PATH.name)}

@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@app.post("/predict")
def predict(payload: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    cleaned = clean_text(payload.text)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    classes = model.classes_.tolist()
    scores = {label: round(float(score), 4) for label, score in zip(classes, probabilities)}
    return {
        "input_text": payload.text,
        "cleaned_text": cleaned,
        "prediction": prediction,
        "scores": scores,
    }
