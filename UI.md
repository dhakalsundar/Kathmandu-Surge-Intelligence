# Dashboard (UI)

The dashboard is a responsive single-page interface served by the FastAPI
backend from `app/static/`.

## Pages
- Overview  headline metrics for demand, surge and model performance.
- Prediction  live surge-multiplier prediction from an entered trip request.
- Demand analytics  demand patterns across the dataset.
- Surge analytics  mean surge multiplier by hour of day.
- Areas  top pickup areas by surge intensity.
- Model performance  R2, RMSE and MAE for the selected model.
- Model card  plain-language description of the model and its limits.

## Behaviour
- Inputs are validated on the client before the request reaches the API.
- API errors and empty states are handled gracefully.
- Time features are derived from the entered timestamp and the
  demand-to-supply ratio is computed safely when supply is zero.
