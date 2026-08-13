# Analytics and Reporting

This document describes the analytics and report outputs produced from the
trained model and the dataset.

## Report bundle (`scripts/export_report.py`)
Running the export script writes:
- `reports/thesis_report.json`  structured results and metrics
- `reports/thesis_report.md`    human-readable narrative report
- `reports/thesis_report_summary.csv`  tabular summary for spreadsheets

## Analytics surfaced
- Demand and surge summary statistics from the dataset.
- Mean surge multiplier by hour of day.
- Top pickup areas by mean surge intensity.
- Model performance summary (R2, RMSE, MAE) from `models/model_comparison.csv`.
- Permutation feature importance driven by the demand-to-supply ratio.

All figures are derived from real dataset values and the persisted model
artifacts; no placeholder metrics are generated.
