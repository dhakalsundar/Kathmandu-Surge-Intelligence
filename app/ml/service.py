from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from app.config import DATASET_PATH, FEATURE_CONFIG_PATH, MODEL_BUNDLE_PATH, MODEL_COMPARISON_PATH, MODEL_METADATA_PATH
from app.ml.data import build_model_frame, clean_dataset, load_raw_dataset
from app.ml.training import train_best_model


def _safe_ratio(demand: float, supply: float) -> float:
    return float(demand / max(supply, 1.0))


def _status_for_multiplier(multiplier: float) -> dict[str, str]:
    if multiplier < 1.2:
        return {"status": "normal", "label": "Little to no surge pressure"}
    if multiplier < 1.75:
        return {"status": "moderate", "label": "Moderate surge expected"}
    if multiplier < 2.5:
        return {"status": "high", "label": "High surge pressure"}
    return {"status": "severe", "label": "Severe surge pressure"}


@dataclass
class ValidationIssue:
    field: str
    message: str


class SurgeIntelligenceService:
    def __init__(self) -> None:
        self.pipeline = None
        self.model_name = None
        self.metadata: dict = {}
        self.feature_config: dict = {}
        self.raw_df: pd.DataFrame | None = None
        self.cleaned_df: pd.DataFrame | None = None
        self.test_frame: pd.DataFrame | None = None
        self.comparison_df: pd.DataFrame | None = None

    def load_or_train(self, force_retrain: bool = False) -> None:
        if not force_retrain and MODEL_BUNDLE_PATH.exists() and FEATURE_CONFIG_PATH.exists() and MODEL_METADATA_PATH.exists():
            bundle = joblib.load(MODEL_BUNDLE_PATH)
            self.pipeline = bundle["pipeline"]
            self.model_name = bundle["model_name"]
            self.feature_config = json.loads(FEATURE_CONFIG_PATH.read_text())
            self.metadata = json.loads(MODEL_METADATA_PATH.read_text())
            self._load_data()
            self.comparison_df = pd.read_csv(MODEL_COMPARISON_PATH)
            self._build_test_frame_from_metadata()
            return

        trained = train_best_model()
        self.pipeline = trained["pipeline"]
        self.model_name = trained["best_model_key"]
        self.feature_config = trained["feature_config"]
        self.metadata = trained["metadata"]
        self.cleaned_df = trained["cleaned_data"]
        self.comparison_df = trained["comparison"]
        self.test_frame = trained["test_frame"]
        self.raw_df = load_raw_dataset(DATASET_PATH)

    def _load_data(self) -> None:
        self.raw_df = load_raw_dataset(DATASET_PATH)
        self.cleaned_df = clean_dataset(self.raw_df)

    def _build_test_frame_from_metadata(self) -> None:
        if self.cleaned_df is None:
            return
        ordered = self.cleaned_df.sort_values("timestamp").reset_index(drop=True)
        val_end = int(len(ordered) * 0.85)
        test_df = ordered.iloc[val_end:].copy()
        X_test, y_test = build_model_frame(test_df)
        predictions = self.pipeline.predict(X_test)
        frame = X_test.copy()
        frame["actual"] = y_test.to_numpy()
        frame["predicted"] = predictions
        frame["residual"] = frame["actual"] - frame["predicted"]
        self.test_frame = frame

    def ready(self) -> bool:
        return self.pipeline is not None and self.cleaned_df is not None

    def overview(self) -> dict:
        assert self.cleaned_df is not None
        metrics = self.metadata.get("test_metrics", {})
        return {
            "dataset_name": self.metadata.get("dataset_name", DATASET_PATH.name),
            "total_rides": int(len(self.cleaned_df)),
            "avg_demand": float(self.cleaned_df["estimated_demand"].mean()),
            "avg_supply": float(self.cleaned_df["estimated_supply"].mean()),
            "avg_surge": float(self.cleaned_df["surge_multiplier"].mean()),
            "highest_surge": float(self.cleaned_df["surge_multiplier"].max()),
            "model_r2": float(metrics.get("r2", 0.0)),
            "model_rmse": float(metrics.get("rmse", 0.0)),
            "model_mae": float(metrics.get("mae", 0.0)),
            "best_model": self.metadata.get("best_model_name", self.model_name),
        }

    def demand_analytics(self) -> dict:
        assert self.cleaned_df is not None
        df = self.cleaned_df
        daily = df.groupby(df["timestamp"].dt.date, as_index=False).agg(
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            avg_surge=("surge_multiplier", "mean"),
            rides=("trip_id", "count"),
        )
        daily["date"] = pd.to_datetime(daily["timestamp"]).dt.strftime("%Y-%m-%d")
        daily = daily.drop(columns=["timestamp"])
        hourly = df.groupby("hour", as_index=False).agg(
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            avg_surge=("surge_multiplier", "mean"),
        )
        by_day = df.groupby("day_of_week", as_index=False).agg(avg_demand=("estimated_demand", "mean"))
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_day["sort"] = by_day["day_of_week"].apply(lambda value: order.index(value) if value in order else 99)
        by_day = by_day.sort_values("sort").drop(columns=["sort"])
        by_location = df.groupby("pickup_area", as_index=False).agg(
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            rides=("trip_id", "count"),
        ).sort_values("avg_demand", ascending=False)
        distribution = np.histogram(df["estimated_demand"], bins=12)
        demand_supply = hourly.copy()
        return {
            "hourly": hourly.to_dict(orient="records"),
            "daily": daily.to_dict(orient="records"),
            "day_of_week": by_day.to_dict(orient="records"),
            "by_location": by_location.head(15).to_dict(orient="records"),
            "distribution": {
                "bins": distribution[1].tolist(),
                "counts": distribution[0].tolist(),
            },
            "demand_supply": demand_supply.to_dict(orient="records"),
            "filters": {
                "pickup_areas": sorted(df["pickup_area"].unique().tolist()),
                "dropoff_areas": sorted(df["dropoff_area"].unique().tolist()),
                "weather": sorted(df["weather"].unique().tolist()),
            },
        }

    def surge_analytics(self) -> dict:
        assert self.cleaned_df is not None
        df = self.cleaned_df
        hourly = df.groupby("hour", as_index=False).agg(
            avg_surge=("surge_multiplier", "mean"),
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            ratio=("demand_supply_ratio", "mean"),
        )
        daily = df.groupby("day_of_week", as_index=False).agg(avg_surge=("surge_multiplier", "mean"))
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily["sort"] = daily["day_of_week"].apply(lambda value: order.index(value) if value in order else 99)
        daily = daily.sort_values("sort").drop(columns=["sort"])
        by_location = df.groupby("pickup_area", as_index=False).agg(avg_surge=("surge_multiplier", "mean"), rides=("trip_id", "count")).sort_values(
            "avg_surge", ascending=False
        )
        distribution = np.histogram(df["surge_multiplier"], bins=12)
        return {
            "hourly": hourly.to_dict(orient="records"),
            "daily": daily.to_dict(orient="records"),
            "by_location": by_location.head(15).to_dict(orient="records"),
            "distribution": {
                "bins": distribution[1].tolist(),
                "counts": distribution[0].tolist(),
            },
        }

    def location_analytics(self) -> dict:
        assert self.cleaned_df is not None
        df = self.cleaned_df
        area_summary = df.groupby("pickup_area", as_index=False).agg(
            rides=("trip_id", "count"),
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            avg_surge=("surge_multiplier", "mean"),
        ).sort_values("rides", ascending=False)
        top_routes = df.groupby(["pickup_area", "dropoff_area"], as_index=False).agg(
            rides=("trip_id", "count"),
            avg_demand=("estimated_demand", "mean"),
            avg_supply=("estimated_supply", "mean"),
            avg_surge=("surge_multiplier", "mean"),
        ).sort_values("rides", ascending=False)
        return {
            "area_summary": area_summary.head(15).to_dict(orient="records"),
            "top_routes": top_routes.head(12).to_dict(orient="records"),
        }

    def analytics_records(self) -> dict:
        assert self.cleaned_df is not None
        df = self.cleaned_df.copy()
        columns = [
            "timestamp",
            "date",
            "hour",
            "day_of_week",
            "is_weekend",
            "is_festival",
            "pickup_area",
            "dropoff_area",
            "distance_km",
            "weather",
            "traffic_level",
            "estimated_demand",
            "estimated_supply",
            "demand_supply_ratio",
            "surge_multiplier",
            "route_label",
        ]
        df = df[columns]
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        return {"records": df.to_dict(orient="records")}

    def model_metrics(self) -> dict:
        comparison = self.metadata.get("comparison", [])
        metrics = self.metadata.get("test_metrics", {})
        return {
            "best_model_key": self.metadata.get("best_model_key", self.model_name),
            "best_model_name": self.metadata.get("best_model_name", self.model_name),
            "comparison": comparison,
            "test_metrics": metrics,
            "feature_importance": self.metadata.get("feature_importance", []),
            "actual_vs_predicted": self.metadata.get("actual_vs_predicted", []),
            "residuals": self.metadata.get("residuals", []),
            "thresholds": self.metadata.get("thresholds", []),
        }

    def model_defaults(self) -> dict:
        assert self.cleaned_df is not None
        last_row = self.cleaned_df.sort_values("timestamp").iloc[-1]
        return {
            "defaults": {
                "trip_datetime": last_row["timestamp"].strftime("%Y-%m-%dT%H:%M"),
                "pickup_area": last_row["pickup_area"],
                "dropoff_area": last_row["dropoff_area"],
                "distance_km": float(last_row["distance_km"]),
                "weather": last_row["weather"],
                "traffic_level": int(last_row["traffic_level"]),
                "estimated_demand": int(last_row["estimated_demand"]),
                "estimated_supply": int(last_row["estimated_supply"]),
                "is_festival": int(last_row["is_festival"]),
            },
            "allowed_values": self.feature_config.get("allowed_values", {}),
            "thresholds": self.feature_config.get("status_thresholds", []),
        }

    def validate_input(self, payload: dict) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        allowed = self.feature_config.get("allowed_values", {})
        if payload["pickup_area"] not in allowed.get("pickup_area", []):
            issues.append(ValidationIssue("pickup_area", "Unknown pickup area."))
        if payload["dropoff_area"] not in allowed.get("dropoff_area", []):
            issues.append(ValidationIssue("dropoff_area", "Unknown drop-off area."))
        if payload["weather"] not in allowed.get("weather", []):
            issues.append(ValidationIssue("weather", "Unsupported weather category."))
        if payload["traffic_level"] not in allowed.get("traffic_level", [0, 1, 2, 3]):
            issues.append(ValidationIssue("traffic_level", "Traffic level must be between 0 and 3."))
        if payload["distance_km"] < 0:
            issues.append(ValidationIssue("distance_km", "Distance cannot be negative."))
        if payload["estimated_demand"] < 0:
            issues.append(ValidationIssue("estimated_demand", "Demand cannot be negative."))
        if payload["estimated_supply"] < 0:
            issues.append(ValidationIssue("estimated_supply", "Driver supply cannot be negative."))
        try:
            datetime.fromisoformat(payload["trip_datetime"])
        except ValueError:
            issues.append(ValidationIssue("trip_datetime", "Invalid datetime format."))
        return issues

    def predict(self, payload: dict) -> dict:
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded.")

        issues = self.validate_input(payload)
        if issues:
            raise ValueError(json.dumps([issue.__dict__ for issue in issues]))

        stamp = pd.Timestamp(payload["trip_datetime"])
        hour = int(stamp.hour)
        day_of_week = stamp.day_name()
        is_weekend = int(day_of_week == "Saturday")
        month = int(stamp.month)
        peak_hour = int((7 <= hour <= 9) or (17 <= hour <= 20))
        ratio = _safe_ratio(float(payload["estimated_demand"]), float(payload["estimated_supply"]))

        row = pd.DataFrame(
            [
                {
                    "day_of_week": day_of_week,
                    "pickup_area": payload["pickup_area"],
                    "dropoff_area": payload["dropoff_area"],
                    "weather": payload["weather"],
                    "hour": hour,
                    "is_weekend": is_weekend,
                    "is_festival": int(payload["is_festival"]),
                    "month": month,
                    "peak_hour": peak_hour,
                    "distance_km": float(payload["distance_km"]),
                    "traffic_level": int(payload["traffic_level"]),
                    "estimated_demand": float(payload["estimated_demand"]),
                    "estimated_supply": float(payload["estimated_supply"]),
                    "demand_supply_ratio": ratio,
                }
            ]
        )
        predicted_surge = float(self.pipeline.predict(row)[0])
        status = _status_for_multiplier(predicted_surge)

        top_features = self.metadata.get("feature_importance", [])[:4]
        feature_reference = self.metadata.get("feature_reference", {})
        explanation = []
        for item in top_features:
            feature = item["feature"]
            reference = feature_reference.get(feature, {})
            value = row.iloc[0][feature]
            if isinstance(value, (int, float, np.integer, np.floating)):
                median = reference.get("median")
                if median is not None:
                    comparison = "above" if float(value) > float(median) else "below"
                else:
                    comparison = "present"
            else:
                comparison = "present"
            explanation.append(
                {
                    "feature": feature,
                    "value": float(value) if isinstance(value, (int, float, np.integer, np.floating)) else str(value),
                    "importance": float(item["importance"]),
                    "reference": reference.get("median") if reference.get("median") is not None else reference.get("mode"),
                    "comparison": comparison,
                }
            )

        warnings = []
        if float(payload["estimated_supply"]) == 0:
            warnings.append("Estimated supply is zero, so the demand/supply ratio was safely computed with a denominator of 1.")

        return {
            "predicted_surge": round(predicted_surge, 2),
            "model": self.metadata.get("best_model_name", self.model_name),
            "status": status["status"],
            "status_label": status["label"],
            "ratio": round(ratio, 2),
            "explanation": explanation,
            "warnings": warnings,
        }
