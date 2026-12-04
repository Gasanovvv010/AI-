"""FastAPI-сервис: загружает model.pkl и отдаёт прогноз цены на /predict."""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "model.pkl")
LOCATIONS: dict[str, list[str]] = json.loads(
    (BASE_DIR / "locations.json").read_text(encoding="utf-8")
)

app = FastAPI(title="Apartment Price ML Service", version="1.0.0")


class PredictRequest(BaseModel):
    city: str
    district: str | None = None  # необязательно
    square_meters: float = Field(..., ge=10, le=500)
    bedrooms: int = Field(..., ge=1, le=10)
    bathrooms: int = Field(..., ge=1, le=6)


class PredictResponse(BaseModel):
    price: float
    currency: str = "AZN"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    """Города и районы для выпадающих списков на фронтенде."""
    return LOCATIONS


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if req.city not in LOCATIONS:
        raise HTTPException(422, f"Unknown city '{req.city}'. Allowed: {list(LOCATIONS)}")

    district = req.district or "Any"
    if district != "Any" and district not in LOCATIONS[req.city]:
        raise HTTPException(422, f"Unknown district '{district}' for city '{req.city}'")

    row = pd.DataFrame(
        [
            {
                "city": req.city,
                "district": district,
                "square_meters": req.square_meters,
                "bedrooms": req.bedrooms,
                "bathrooms": req.bathrooms,
            }
        ]
    )
    price = float(model.predict(row)[0])
    return PredictResponse(price=round(price, -2))
