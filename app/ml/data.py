from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.config import DATASET_PATH


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_raw_dataset(csv_path: Path | str = DATASET_PATH) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    cleaned = cleaned.dropna(subset=["timestamp"])
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["date"] = cleaned["date"].fillna(cleaned["timestamp"].dt.normalize())

    text_columns = ["day_of_week", "festival_name", "pickup_area", "dropoff_area", "weather"]
    for column in text_columns:
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()

    numeric_columns = [
        "trip_id",
        "hour",
        "distance_km",
        "traffic_level",
        "estimated_demand",
        "estimated_supply",
        "demand_supply_ratio",
        "base_fare_npr",
        "surge_multiplier",
        "final_price_npr",
    ]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=numeric_columns)
    cleaned = cleaned.drop_duplicates().sort_values("timestamp").reset_index(drop=True)

    cleaned["hour"] = cleaned["timestamp"].dt.hour.astype(int)
    cleaned["day_of_week"] = cleaned["timestamp"].dt.day_name()
    cleaned["is_weekend"] = (cleaned["timestamp"].dt.day_name() == "Saturday").astype(int)
    cleaned["month"] = cleaned["timestamp"].dt.month.astype(int)
    cleaned["peak_hour"] = (
        ((cleaned["hour"].between(7, 9)) | (cleaned["hour"].between(17, 20)))
    ).astype(int)
    cleaned["is_festival"] = cleaned["is_festival"].astype(int)
    cleaned["traffic_level"] = cleaned["traffic_level"].astype(int)
    cleaned["route_label"] = cleaned["pickup_area"].str.cat(cleaned["dropoff_area"], sep=" → ")
    cleaned["demand_supply_ratio"] = cleaned["demand_supply_ratio"].astype(float)

    return cleaned


def add_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    feature_frame = df.copy()
    feature_frame["month"] = feature_frame["timestamp"].dt.month.astype(int)
    feature_frame["peak_hour"] = (
        ((feature_frame["hour"].between(7, 9)) | (feature_frame["hour"].between(17, 20)))
    ).astype(int)
    return feature_frame


def build_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feature_frame = add_feature_columns(df)
    X = feature_frame[
        [
            "day_of_week",
            "pickup_area",
            "dropoff_area",
            "weather",
            "hour",
            "is_weekend",
            "is_festival",
            "month",
            "peak_hour",
            "distance_km",
            "traffic_level",
            "estimated_demand",
            "estimated_supply",
            "demand_supply_ratio",
        ]
    ].copy()
    y = feature_frame["surge_multiplier"].astype(float).copy()
    return X, y


def chronological_split(df: pd.DataFrame, train_ratio: float = 0.70, val_ratio: float = 0.15) -> DataSplit:
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    total = len(ordered)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return DataSplit(
        train=ordered.iloc[:train_end].copy(),
        validation=ordered.iloc[train_end:val_end].copy(),
        test=ordered.iloc[val_end:].copy(),
    )
