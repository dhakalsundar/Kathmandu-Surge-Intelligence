# Data Processing

This document describes how the Kathmandu ride-surge dataset is generated,
loaded, cleaned and turned into a model-ready feature matrix.

## Source
- `dataset/generate_dataset.py` produces a synthetic dataset of simulated
  Kathmandu ride requests (demand, supply, weather, time and location).
- The generated files are stored under `data/` and split into `train.csv`
  and `test.csv`.

## Loading and cleaning (`app/ml/data.py`)
- CSV is loaded with explicit schema and dtype checks.
- Duplicate rows are removed and the documented row count is verified.
- Time features are derived from the trip timestamp.
- The demand-to-supply ratio is computed with safe division when supply is zero.
- The final trip price is treated as a leakage column and excluded.

## Feature configuration
- `models/feature_config.json` records the final feature list and the target
  column (`surge_multiplier`) used downstream by training and inference.
