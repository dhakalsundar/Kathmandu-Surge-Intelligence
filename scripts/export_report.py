from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from app.config import DATASET_PATH, MODEL_METADATA_PATH


def dataset_summary(df: pd.DataFrame) -> dict:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in df.columns if column not in numeric_columns]
    return {
        "dataset_name": DATASET_PATH.name,
        "record_count": int(len(df)),
        "feature_count": int(len(df.columns)),
        "target_variable": "surge_multiplier",
        "missing_values": {column: int(df[column].isna().sum()) for column in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "top_pickup_areas_by_demand": (
            df.groupby("pickup_area")["estimated_demand"].mean().sort_values(ascending=False).head(5).round(4).to_dict()
        ),
        "top_pickup_areas_by_surge": (
            df.groupby("pickup_area")["surge_multiplier"].mean().sort_values(ascending=False).head(5).round(4).to_dict()
        ),
        "mean_demand": float(df["estimated_demand"].mean()),
        "mean_supply": float(df["estimated_supply"].mean()),
        "mean_surge": float(df["surge_multiplier"].mean()),
        "max_surge": float(df["surge_multiplier"].max()),
    }


def build_report(metadata: dict, summary: dict) -> dict:
    comparison = metadata["comparison"]
    best = comparison[0]
    return {
        "dataset_analysis": summary,
        "ml_methodology": {
            "target_variable": metadata["target_column"],
            "feature_count": metadata["feature_count"],
            "feature_engineering": ["Derived month from timestamp", "Derived peak_hour from timestamp", "Used demand_supply_ratio from the dataset"],
            "preprocessing": ["One-hot encoding for categorical fields", "Median imputation for numeric fields"],
            "models_tested": [row["model"] for row in comparison],
            "split": {
                "train_rows": metadata["train_rows"],
                "validation_rows": metadata["validation_rows"],
                "test_rows": metadata["test_rows"],
            },
        },
        "model_results": {
            "best_model": metadata["best_model_name"],
            "test_mae": metadata["test_metrics"]["mae"],
            "test_rmse": metadata["test_metrics"]["rmse"],
            "test_r2": metadata["test_metrics"]["r2"],
            "important_features": [row["feature"] for row in metadata["feature_importance"][:8]],
            "comparison": comparison,
        },
        "dashboard": {
            "pages": [
                "Dashboard",
                "Prediction",
                "Demand Analytics",
                "Surge Analytics",
                "Kathmandu Map",
                "Model Performance",
                "About Model",
            ],
            "purpose": "Interactive Kathmandu surge intelligence dashboard powered by a saved machine-learning pipeline.",
        },
        "project_structure": "See README.md or the project tree for the final layout.",
        "run_commands": {
            "install_dependencies": "python -m pip install -r requirements.txt",
            "train_model": "python scripts/train.py",
            "run_backend": "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000",
            "start_dashboard": "Open http://127.0.0.1:8000 in a browser after starting the backend.",
        },
        "notes": [
            "The dataset is synthetic and intended for academic reporting.",
            "No fake coordinates or fabricated statistics are included in the dashboard.",
        ],
    }


def write_outputs(report: dict) -> Path:
    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "thesis_report.json"
    csv_path = reports_dir / "thesis_report_summary.csv"
    md_path = reports_dir / "thesis_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = [
        ["section", "key", "value"],
        ["dataset", "dataset_name", report["dataset_analysis"]["dataset_name"]],
        ["dataset", "record_count", report["dataset_analysis"]["record_count"]],
        ["dataset", "feature_count", report["dataset_analysis"]["feature_count"]],
        ["dataset", "target_variable", report["dataset_analysis"]["target_variable"]],
        ["model", "best_model", report["model_results"]["best_model"]],
        ["model", "test_mae", report["model_results"]["test_mae"]],
        ["model", "test_rmse", report["model_results"]["test_rmse"]],
        ["model", "test_r2", report["model_results"]["test_r2"]],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)

    md_lines = [
        "# Kathmandu Surge Intelligence Report Bundle",
        "",
        f"- Dataset: {report['dataset_analysis']['dataset_name']}",
        f"- Records: {report['dataset_analysis']['record_count']}",
        f"- Features: {report['dataset_analysis']['feature_count']}",
        f"- Best model: {report['model_results']['best_model']}",
        f"- Test R²: {report['model_results']['test_r2']:.4f}",
        f"- Test RMSE: {report['model_results']['test_rmse']:.4f}",
        f"- Test MAE: {report['model_results']['test_mae']:.4f}",
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return reports_dir


def main() -> None:
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(DATASET_PATH)
    report = build_report(metadata, dataset_summary(df))
    output_dir = write_outputs(report)
    print(f"Report bundle written to: {output_dir}")


if __name__ == "__main__":
    main()
