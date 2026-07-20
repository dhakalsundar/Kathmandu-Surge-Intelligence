from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DATASET_PATH = DATA_DIR / "kathmandu_ride_surge_dataset.csv"
MODEL_BUNDLE_PATH = MODELS_DIR / "surge_model.joblib"
FEATURE_CONFIG_PATH = MODELS_DIR / "feature_config.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

TARGET_COLUMN = "surge_multiplier"
LEAKAGE_COLUMNS = ["final_price_npr"]

TIME_FEATURES = ["hour", "day_of_week", "is_weekend", "is_festival", "month", "peak_hour"]
LOCATION_FEATURES = ["pickup_area", "dropoff_area"]
NUMERIC_FEATURES = [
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
CATEGORICAL_FEATURES = ["day_of_week", "pickup_area", "dropoff_area", "weather"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

ALLOWED_WEATHER = ["Clear", "Cloudy", "Foggy", "Heavy Rain", "Light Rain"]
STATUS_THRESHOLDS = [
    (1.2, "normal", "Little to no surge pressure"),
    (1.75, "moderate", "Moderate surge expected"),
    (2.5, "high", "High surge pressure"),
]

MODEL_DISPLAY_NAMES = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
    "hist_gradient_boosting": "HistGradientBoosting Regressor",
    "xgboost": "XGBoost Regressor",
}

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
