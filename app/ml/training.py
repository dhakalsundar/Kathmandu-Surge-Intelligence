from __future__ import annotations

import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from app.config import (
    ALLOWED_WEATHER,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    FEATURE_CONFIG_PATH,
    LEAKAGE_COLUMNS,
    MODEL_BUNDLE_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_DISPLAY_NAMES,
    MODEL_FEATURES,
    MODEL_METADATA_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TRAIN_SPLIT,
    VAL_SPLIT,
)
from app.ml.data import build_model_frame, clean_dataset, chronological_split, load_raw_dataset


def make_preprocessor() -> ColumnTransformer:
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict[str, object]:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            random_state=42,
            max_depth=8,
            learning_rate=0.08,
            max_iter=250,
        ),
        "xgboost": XGBRegressor(
            random_state=42,
            n_estimators=350,
            learning_rate=0.06,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="reg:squarederror",
            n_jobs=-1,
        ),
    }


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_best_model(raw_df: pd.DataFrame | None = None) -> dict:
    if raw_df is None:
        raw_df = load_raw_dataset(DATASET_PATH)

    cleaned = clean_dataset(raw_df)
    split = chronological_split(cleaned, train_ratio=TRAIN_SPLIT, val_ratio=VAL_SPLIT)
    train_df = split.train
    val_df = split.validation
    test_df = split.test

    X_train, y_train = build_model_frame(train_df)
    X_val, y_val = build_model_frame(val_df)
    X_test, y_test = build_model_frame(test_df)

    preprocessor = make_preprocessor()
    rows = []
    best_name = None
    best_pipeline = None
    best_val_rmse = None
    best_val_mae = None

    for model_name, estimator in candidate_models().items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        validation_predictions = pipeline.predict(X_val)
        validation_metrics = regression_metrics(y_val, validation_predictions)

        comparison_pipeline = Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        comparison_pipeline.fit(pd.concat([X_train, X_val], ignore_index=True), pd.concat([y_train, y_val], ignore_index=True))
        test_predictions_candidate = comparison_pipeline.predict(X_test)
        test_metrics_candidate = regression_metrics(y_test, test_predictions_candidate)

        rows.append(
            {
                "model": model_name,
                "validation_mae": validation_metrics["mae"],
                "validation_rmse": validation_metrics["rmse"],
                "validation_r2": validation_metrics["r2"],
                "test_mae": test_metrics_candidate["mae"],
                "test_rmse": test_metrics_candidate["rmse"],
                "test_r2": test_metrics_candidate["r2"],
            }
        )
        is_better = best_val_rmse is None or validation_metrics["rmse"] < best_val_rmse or (
            np.isclose(validation_metrics["rmse"], best_val_rmse) and validation_metrics["mae"] < (best_val_mae or validation_metrics["mae"])
        )
        if is_better:
            best_name = model_name
            best_val_rmse = validation_metrics["rmse"]
            best_val_mae = validation_metrics["mae"]
            best_pipeline = pipeline

    assert best_name is not None and best_pipeline is not None

    combined_train = pd.concat([train_df, val_df], ignore_index=True)
    X_combined, y_combined = build_model_frame(combined_train)
    best_pipeline.fit(X_combined, y_combined)
    test_predictions = best_pipeline.predict(X_test)
    test_metrics = regression_metrics(y_test, test_predictions)

    test_results = X_test.copy()
    test_results["actual"] = y_test.to_numpy()
    test_results["predicted"] = test_predictions
    test_results["residual"] = test_results["actual"] - test_results["predicted"]

    sample_count = min(1200, len(test_results))
    sample_index = np.linspace(0, len(test_results) - 1, sample_count, dtype=int)
    actual_vs_predicted = [
        {
            "actual": float(test_results.iloc[idx]["actual"]),
            "predicted": float(test_results.iloc[idx]["predicted"]),
            "residual": float(test_results.iloc[idx]["residual"]),
        }
        for idx in sample_index
    ]
    residuals = [float(value) for value in test_results["residual"].to_numpy()]

    feature_importance = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=8,
        random_state=42,
        scoring="neg_root_mean_squared_error",
    )
    importance_rows = sorted(
        zip(MODEL_FEATURES, feature_importance.importances_mean, feature_importance.importances_std),
        key=lambda item: item[1],
        reverse=True,
    )
    importance_payload = [
        {"feature": feature, "importance": float(mean), "stability": float(std)}
        for feature, mean, std in importance_rows[:12]
    ]

    route_summary = cleaned.groupby(["pickup_area", "dropoff_area"], as_index=False).agg(
        rides=("trip_id", "count"),
        avg_demand=("estimated_demand", "mean"),
        avg_supply=("estimated_supply", "mean"),
        avg_surge=(TARGET_COLUMN, "mean"),
    )

    comparison_df = pd.DataFrame(rows).sort_values(["validation_rmse", "validation_mae"]).reset_index(drop=True)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    allowed_values = {
        "day_of_week": sorted(cleaned["day_of_week"].unique().tolist()),
        "pickup_area": sorted(cleaned["pickup_area"].unique().tolist()),
        "dropoff_area": sorted(cleaned["dropoff_area"].unique().tolist()),
        "weather": ALLOWED_WEATHER,
        "hour": list(range(24)),
        "traffic_level": list(range(4)),
    }

    feature_reference = {
        column: {
            "median": float(cleaned[column].median()) if pd.api.types.is_numeric_dtype(cleaned[column]) else None,
            "mode": cleaned[column].mode(dropna=True).iloc[0] if not pd.api.types.is_numeric_dtype(cleaned[column]) else None,
        }
        for column in MODEL_FEATURES
    }

    model_metadata = {
        "dataset_name": DATASET_PATH.name,
        "record_count": int(len(cleaned)),
        "feature_count": int(len(MODEL_FEATURES)),
        "target_column": TARGET_COLUMN,
        "leakage_columns": LEAKAGE_COLUMNS,
        "best_model_key": best_name,
        "best_model_name": MODEL_DISPLAY_NAMES.get(best_name, best_name),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "comparison": comparison_df.to_dict(orient="records"),
        "test_metrics": test_metrics,
        "feature_importance": importance_payload,
        "actual_vs_predicted": actual_vs_predicted,
        "residuals": residuals,
        "route_summary": route_summary.to_dict(orient="records"),
        "feature_reference": feature_reference,
        "allowed_values": allowed_values,
        "thresholds": [
            {"max_multiplier": 1.2, "label": "normal", "description": "Little to no surge pressure"},
            {"max_multiplier": 1.75, "label": "moderate", "description": "Moderate surge expected"},
            {"max_multiplier": 2.5, "label": "high", "description": "High surge pressure"},
            {"max_multiplier": None, "label": "severe", "description": "Severe surge pressure"},
        ],
    }

    feature_config = {
        "features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "derived_features": ["month", "peak_hour"],
        "input_features": [
            "trip_datetime",
            "pickup_area",
            "dropoff_area",
            "distance_km",
            "weather",
            "traffic_level",
            "estimated_demand",
            "estimated_supply",
            "is_festival",
        ],
        "allowed_values": allowed_values,
        "status_thresholds": model_metadata["thresholds"],
    }

    MODELS_DIR = MODEL_BUNDLE_PATH.parent
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best_pipeline, "model_name": best_name}, MODEL_BUNDLE_PATH)
    FEATURE_CONFIG_PATH.write_text(json.dumps(feature_config, indent=2))
    MODEL_METADATA_PATH.write_text(json.dumps(model_metadata, indent=2))

    return {
        "pipeline": best_pipeline,
        "best_model_key": best_name,
        "comparison": comparison_df,
        "metadata": model_metadata,
        "feature_config": feature_config,
        "cleaned_data": cleaned,
        "split": split,
        "test_frame": test_results,
    }
