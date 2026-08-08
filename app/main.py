from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import STATIC_DIR
from app.ml.service import SurgeIntelligenceService


service = SurgeIntelligenceService()
app = FastAPI(title="Kathmandu Surge Intelligence", version="1.0.0")


class PredictRequest(BaseModel):
    trip_datetime: str
    pickup_area: str
    dropoff_area: str
    distance_km: float = Field(ge=0)
    weather: str
    traffic_level: int = Field(ge=0, le=3)
    estimated_demand: int = Field(ge=0)
    estimated_supply: int = Field(ge=0)
    is_festival: int = Field(default=0, ge=0, le=1)


@app.on_event("startup")
def startup_event() -> None:
    service.load_or_train()


@app.get("/api/status")
def api_status() -> dict:
    overview = service.overview()
    return {
        "model_ready": service.ready(),
        "best_model": overview["best_model"],
        "total_rides": overview["total_rides"],
        "dataset_name": overview["dataset_name"],
        "test_r2": overview["model_r2"],
    }


@app.get("/api/overview")
def api_overview() -> dict:
    return service.overview()


@app.get("/api/analytics/demand")
def api_demand_analytics() -> dict:
    return service.demand_analytics()


@app.get("/api/analytics/surge")
def api_surge_analytics() -> dict:
    return service.surge_analytics()


@app.get("/api/analytics/location")
def api_location_analytics() -> dict:
    return service.location_analytics()


@app.get("/api/analytics/records")
def api_analytics_records() -> dict:
    return service.analytics_records()


@app.get("/api/model/metrics")
def api_model_metrics() -> dict:
    return service.model_metrics()


@app.get("/api/model/defaults")
def api_model_defaults() -> dict:
    return service.model_defaults()


@app.post("/api/predict")
def api_predict(request: PredictRequest) -> dict:
    payload = request.model_dump()
    try:
        result = service.predict(payload)
    except ValueError as exc:
        try:
            details = json.loads(str(exc))
        except json.JSONDecodeError:
            details = [{"field": "request", "message": str(exc)}]
        raise HTTPException(status_code=422, detail=details) from exc
    return result


@app.get("/api/about")
def api_about() -> dict:
    metrics = service.model_metrics()
    return {
        "what_the_model_predicts": "The surge multiplier applied to a ride request in Kathmandu.",
        "features_used": service.feature_config.get("features", []),
        "thresholds": metrics.get("thresholds", []),
        "limitations": [
            "The dataset is synthetic, so the model is suitable for academic demonstration rather than operational deployment.",
            "The model only sees the features present in the dataset and cannot account for live incidents, events, or real-time driver dispatch beyond those variables.",
            "Location is represented by neighborhood labels, not geographic coordinates.",
            "Prediction quality depends on how closely the live input resembles the historical training distribution.",
        ],
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
