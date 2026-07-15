# Kathmandu Ride-Sharing Surge Price Dataset (Synthetic)

## ⚠️ Important — read before using in your report
No ride-sharing company operating in Kathmandu (Pathao, InDrive, Tootle, etc.)
publishes trip-level or pricing data publicly, and there is no existing
open dataset for this exact problem. This dataset is **synthetically
generated** to realistically mimic the patterns real Kathmandu ride data
would show — rush-hour demand spikes, monsoon rain effects, festival demand
surges, and area-level congestion — so you can build and demonstrate a working
ML pipeline (EDA → feature engineering → regression/classification → evaluation).

**In your report/thesis**, be transparent that the dataset is simulated for
academic purposes due to the unavailability of public ride-hailing data in
Nepal. This is a completely normal and accepted approach for student ML
projects — many published surge-pricing papers (including the original Uber
studies) do the same when real data isn't public.

If your project requires real data, your realistic options are:
1. Contact Pathao/InDrive/Tootle directly and request an anonymized dataset
   or API access for academic research (mention your university/thesis).
2. Manually collect fare quotes over time via their public app (screen
   timestamps, prices, and locations) — small-scale but real.
3. Use a proxy: the Uber/Lyft Boston dataset on Kaggle
   ("uber-and-lyft-dataset-boston-ma") for pipeline development, then discuss
   the Kathmandu context/limitations in your paper.

## Files
| File | Description |
|---|---|
| `kathmandu_ride_surge_dataset.csv` | Full dataset, 27,483 simulated trip requests over 6 months (Feb–Jul 2025) |
| `train.csv` | 80% random split for model training (21,986 rows) |
| `test.csv` | 20% random split for model evaluation (5,497 rows) |
| `generate_dataset.py` | The generator script — re-run or tweak constants to make more/different data |
| `train_model_starter.py` | A ready-to-run baseline model (Random Forest) predicting `surge_multiplier` |

## Data Dictionary

| Column | Type | Description |
|---|---|---|
| `trip_id` | int | Unique trip request ID |
| `timestamp` | datetime | Full date & time of the request |
| `date` | date | Calendar date |
| `hour` | int (0–23) | Hour of day |
| `day_of_week` | str | Day name |
| `is_weekend` | bool | True if Saturday (Nepal's weekend day) |
| `is_festival` | bool | True if date is a major Nepali festival |
| `festival_name` | str | Name of festival if applicable, else blank |
| `pickup_area` | str | Pickup neighborhood in Kathmandu Valley |
| `dropoff_area` | str | Drop-off neighborhood |
| `distance_km` | float | Trip distance in kilometers |
| `weather` | str | Clear / Cloudy / Light Rain / Heavy Rain / Foggy |
| `traffic_level` | int (0–3) | 0=low, 1=medium, 2=high, 3=severe congestion |
| `estimated_demand` | int | Simulated ride requests in the local time/area window |
| `estimated_supply` | int | Simulated available drivers in that window |
| `demand_supply_ratio` | float | `estimated_demand / estimated_supply` |
| `base_fare_npr` | float | Non-surge fare (NPR): 60 flat + 35/km |
| `surge_multiplier` | float | **Target variable** — 1.0 (no surge) to ~4.0 (max surge) |
| `final_price_npr` | float | `base_fare_npr × surge_multiplier` |

## Suggested modeling approach
- **Target**: `surge_multiplier` (regression) or bucket it into
  Low/Medium/High surge classes (classification).
- **Features**: `hour`, `day_of_week`, `is_weekend`, `is_festival`,
  `pickup_area`, `weather`, `traffic_level`, `demand_supply_ratio`,
  `distance_km`.
- **Baseline models**: Linear Regression, Random Forest, XGBoost/LightGBM.
- **Evaluation**: RMSE / MAE for regression; accuracy/F1 if classified into
  surge tiers.
- See `train_model_starter.py` for a working example.

## Regenerating or customizing the data
Run:
```bash
python3 generate_dataset.py
```
Edit constants at the top of the script (`N_DAYS`, `TRIPS_PER_DAY_RANGE`,
`AREAS`, festival dates, weather probabilities) to change the size or
behavior of the simulation.
