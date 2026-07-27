from __future__ import annotations

import pytest

from app.ml.data import clean_dataset, load_raw_dataset
from app.ml.service import SurgeIntelligenceService


@pytest.fixture(scope="module")
def service() -> SurgeIntelligenceService:
    instance = SurgeIntelligenceService()
    instance.load_or_train(force_retrain=True)
    return instance


def test_dataset_loads_and_cleans() -> None:
    df = load_raw_dataset()
    cleaned = clean_dataset(df)
    assert len(df) == 27483
    assert len(cleaned) == 27483
    assert cleaned.duplicated().sum() == 0
    assert cleaned["surge_multiplier"].between(1.0, 4.0).all()


def test_model_training_produces_high_quality_metrics(service: SurgeIntelligenceService) -> None:
    metrics = service.model_metrics()["test_metrics"]
    assert metrics["rmse"] < 0.1
    assert metrics["r2"] > 0.99
    assert service.model_metrics()["best_model_key"] == "hist_gradient_boosting"


def test_prediction_works(service: SurgeIntelligenceService) -> None:
    defaults = service.model_defaults()["defaults"]
    payload = {
        "trip_datetime": defaults["trip_datetime"],
        "pickup_area": defaults["pickup_area"],
        "dropoff_area": defaults["dropoff_area"],
        "distance_km": defaults["distance_km"],
        "weather": defaults["weather"],
        "traffic_level": defaults["traffic_level"],
        "estimated_demand": defaults["estimated_demand"],
        "estimated_supply": defaults["estimated_supply"],
        "is_festival": defaults["is_festival"],
    }
    result = service.predict(payload)
    assert result["predicted_surge"] >= 1.0
    assert result["status"] in {"normal", "moderate", "high", "severe"}


def test_input_validation_rejects_unknown_values(service: SurgeIntelligenceService) -> None:
    defaults = service.model_defaults()["defaults"]
    payload = {
        "trip_datetime": defaults["trip_datetime"],
        "pickup_area": "Unknown Area",
        "dropoff_area": defaults["dropoff_area"],
        "distance_km": defaults["distance_km"],
        "weather": defaults["weather"],
        "traffic_level": defaults["traffic_level"],
        "estimated_demand": defaults["estimated_demand"],
        "estimated_supply": defaults["estimated_supply"],
        "is_festival": defaults["is_festival"],
    }
    with pytest.raises(ValueError):
        service.predict(payload)
