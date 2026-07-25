"""
Baseline model: predict surge_multiplier for Kathmandu ride-sharing trips.

Run:
    pip install pandas scikit-learn numpy
    python3 train_model_starter.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

FEATURES = [
    "hour", "day_of_week", "is_weekend", "is_festival",
    "pickup_area", "weather", "traffic_level",
    "demand_supply_ratio", "distance_km"
]
TARGET = "surge_multiplier"

categorical = ["day_of_week", "pickup_area", "weather"]
numeric = [c for c in FEATURES if c not in categorical]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
], remainder="passthrough")

model = Pipeline([
    ("prep", preprocessor),
    ("rf", RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
])

X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]

model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")

# Example: feature importance (approx, post-encoding)
rf = model.named_steps["rf"]
ohe = model.named_steps["prep"].named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(categorical))
all_names = cat_names + numeric
importances = sorted(zip(all_names, rf.feature_importances_), key=lambda x: -x[1])[:15]
print("\nTop feature importances:")
for name, imp in importances:
    print(f"  {name:30s} {imp:.4f}")
