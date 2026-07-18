# Kathmandu Surge Intelligence

Machine-learning dashboard for predicting dynamic surge multipliers for Kathmandu ride requests.

## What it does

- Trains a regression model on the provided synthetic Kathmandu ride dataset.
- Saves the preprocessing pipeline, trained model, and metadata under `models/`.
- Serves a FastAPI backend and a responsive dashboard from the same app.
- Exposes analytics for demand, surge, location intensity, model performance, and prediction.

## Current model results

- Best model: `HistGradientBoosting Regressor`
- Validation RMSE: `0.0505`
- Test RMSE: `0.0507`
- Test MAE: `0.0399`
- Test R²: `0.9969`

## Project layout

- `app/main.py` - FastAPI app and API routes.
- `app/ml/data.py` - loading, cleaning, and feature preparation.
- `app/ml/training.py` - model comparison, evaluation, and artifact saving.
- `app/ml/service.py` - loaded-model service layer used by the API.
- `app/static/` - dashboard HTML, CSS, and JavaScript.
- `data/` - supplied dataset files.
- `models/` - saved model artifacts and metadata.
- `scripts/train.py` - standalone training entrypoint.
- `tests/` - pipeline and validation checks.

## Install

```bash
python -m pip install -r requirements.txt
```

## Train model

```bash
python scripts/train.py
```

## Export report bundle

```bash
python scripts/export_report.py
```

This writes `reports/thesis_report.json`, `reports/thesis_report_summary.csv`, and `reports/thesis_report.md`.

## Run backend and dashboard

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser.

## Notes

- The dataset is synthetic and intended for academic use.
- The dashboard uses real values from the dataset; no fake metrics or fake map coordinates are generated.
- For prediction, the app derives time features from the entered trip timestamp and computes demand/supply ratio safely when supply is zero.
