"""
Synthetic dataset generator: ML-based Dynamic Surge Price Prediction
for a ride-sharing app operating in Kathmandu Valley.

WHY SYNTHETIC:
No public dataset exists for Kathmandu ride-sharing trips (Pathao, InDrive,
Tootle etc. do not release trip-level data). This generator builds a
statistically realistic dataset using known real-world patterns:
  - Rush hour demand spikes (8-10am, 5-7pm)
  - Monsoon rainfall increasing demand & reducing driver supply
  - Festival days (Dashain, Tihar, Holi, etc.) causing demand spikes
  - Traffic congestion in known busy areas (Koteshwor, Kalanki, Chabahil)
  - Surge multiplier as a function of demand/supply ratio + weather + events

You can tune constants below to change dataset size / behavior.
"""

import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
N_DAYS = 180                      # ~6 months of data
TRIPS_PER_DAY_RANGE = (80, 220)   # random number of logged trip-requests/day
START_DATE = datetime(2025, 2, 1) # arbitrary start

AREAS = [
    "Thamel", "New Road", "Baneshwor", "Koteshwor", "Kalanki",
    "Patan (Lalitpur)", "Boudha", "Chabahil", "Jorpati", "Balaju",
    "Kirtipur", "Sundhara", "Gongabu", "Maharajgunj", "Sinamangal",
    "Satdobato", "Kalimati", "Swayambhu", "Bouddha Ring Road", "Airport (TIA)"
]

# rough relative popularity / base demand weight per area
AREA_WEIGHT = {a: w for a, w in zip(AREAS, np.random.uniform(0.5, 2.0, len(AREAS)))}
AREA_WEIGHT["Thamel"] = 2.2
AREA_WEIGHT["Airport (TIA)"] = 2.5
AREA_WEIGHT["Koteshwor"] = 1.9
AREA_WEIGHT["Kalanki"] = 1.8

NEPALI_FESTIVAL_DATES_2025 = {
    "2025-03-14": "Holi",
    "2025-04-14": "Nepali New Year",
    "2025-08-09": "Janai Purnima",
    "2025-09-22": "Ghatasthapana (Dashain start)",
    "2025-10-02": "Dashain (Vijaya Dashami)",
    "2025-10-20": "Tihar (Laxmi Puja)",
    "2025-10-22": "Bhai Tika",
}

WEATHER_STATES = ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Foggy"]

def weather_for_date(d: datetime):
    """Monsoon (June-Sept) => more rain. Winter mornings => more fog."""
    month = d.month
    if 6 <= month <= 9:  # monsoon
        probs = [0.25, 0.20, 0.30, 0.20, 0.05]
    elif month in (12, 1):  # winter fog season
        probs = [0.35, 0.20, 0.05, 0.02, 0.38]
    else:
        probs = [0.55, 0.25, 0.12, 0.03, 0.05]
    return np.random.choice(WEATHER_STATES, p=probs)

def is_festival(d: datetime):
    key = d.strftime("%Y-%m-%d")
    return NEPALI_FESTIVAL_DATES_2025.get(key)

def traffic_level(hour, area):
    """0=low,1=medium,2=high,3=severe -- congestion-prone areas get bumped up"""
    congested_areas = {"Koteshwor", "Kalanki", "Chabahil", "Gongabu", "New Road"}
    base = 0
    if 7 <= hour <= 10 or 16 <= hour <= 19:
        base = 2
    elif 11 <= hour <= 15:
        base = 1
    else:
        base = 0
    if area in congested_areas:
        base = min(3, base + 1)
    # small random noise
    base = min(3, max(0, base + np.random.choice([-1, 0, 0, 1], p=[0.15, 0.55, 0.2, 0.1])))
    return base

def compute_demand_supply(hour, weather, festival, traffic, area_weight, is_weekend):
    """Return simulated (demand, supply) counts for that trip's local window."""
    # base demand curve by hour (typical urban commute pattern)
    hour_curve = {
        0: 0.2, 1: 0.1, 2: 0.1, 3: 0.1, 4: 0.15, 5: 0.3,
        6: 0.6, 7: 1.2, 8: 1.8, 9: 1.6, 10: 1.0, 11: 0.9,
        12: 1.1, 13: 1.0, 14: 0.9, 15: 1.0, 16: 1.3, 17: 1.9,
        18: 2.0, 19: 1.6, 20: 1.1, 21: 0.8, 22: 0.5, 23: 0.3
    }
    demand = 20 * hour_curve[hour] * area_weight
    if is_weekend:
        demand *= 0.85 if hour < 17 else 1.15  # weekend evenings busier (social trips)
    if weather in ("Light Rain",):
        demand *= 1.25
    elif weather == "Heavy Rain":
        demand *= 1.6
    elif weather == "Foggy":
        demand *= 1.1
    if festival:
        demand *= 1.8
    demand *= (1 + 0.1 * traffic)
    demand = max(1, np.random.poisson(demand))

    # supply: number of available drivers -- reduced by rain/fog/late night
    supply = 18 * area_weight
    if weather in ("Heavy Rain", "Foggy"):
        supply *= 0.55
    elif weather == "Light Rain":
        supply *= 0.8
    if hour < 5 or hour > 23:
        supply *= 0.5
    if festival:
        supply *= 0.7  # fewer drivers working on festival days
    supply = max(1, np.random.poisson(max(1, supply)))
    return demand, supply

def surge_multiplier(demand, supply, weather, traffic, festival):
    ratio = demand / max(1, supply)
    surge = 1.0
    if ratio > 1.0:
        surge += min(2.0, (ratio - 1.0) * 0.9)
    if weather == "Heavy Rain":
        surge += 0.35
    elif weather == "Light Rain":
        surge += 0.15
    elif weather == "Foggy":
        surge += 0.10
    if traffic == 3:
        surge += 0.20
    elif traffic == 2:
        surge += 0.10
    if festival:
        surge += 0.30
    surge += np.random.normal(0, 0.05)  # small noise
    surge = round(min(4.0, max(1.0, surge)), 2)
    return surge

def base_fare_for(distance_km):
    # rough Kathmandu ride-share base pricing structure (NPR)
    base = 60  # flat starting fare
    per_km = 35
    return round(base + per_km * distance_km, 2)

# ---------------------------------------------------------------------------
# GENERATE
# ---------------------------------------------------------------------------
rows = []
trip_id = 1

for day_offset in range(N_DAYS):
    date = START_DATE + timedelta(days=day_offset)
    is_weekend = date.weekday() >= 5  # Nepal weekend is Saturday only, but keep generic flag (Sat=5)
    is_saturday = date.weekday() == 5
    weather = weather_for_date(date)
    festival = is_festival(date)
    n_trips = np.random.randint(*TRIPS_PER_DAY_RANGE)
    if festival:
        n_trips = int(n_trips * 1.6)

    for _ in range(n_trips):
        hour_probs = np.array(
            [0.01,0.005,0.005,0.005,0.01,0.02,0.03,0.06,0.08,0.07,
             0.05,0.045,0.05,0.045,0.045,0.05,0.06,0.08,0.08,0.06,
             0.045,0.03,0.02,0.02]
        )
        hour_probs = hour_probs / hour_probs.sum()
        hour = np.random.choice(range(24), p=hour_probs)
        minute = np.random.randint(0, 60)
        pickup_area = np.random.choice(AREAS, p=np.array([AREA_WEIGHT[a] for a in AREAS]) / sum(AREA_WEIGHT.values()))
        dropoff_area = np.random.choice([a for a in AREAS if a != pickup_area])
        traffic = traffic_level(hour, pickup_area)
        demand, supply = compute_demand_supply(hour, weather, festival, traffic, AREA_WEIGHT[pickup_area], is_saturday)
        surge = surge_multiplier(demand, supply, weather, traffic, festival)

        distance_km = round(np.random.gamma(2.0, 1.8) + 0.8, 2)  # skewed short-trip distribution
        distance_km = min(distance_km, 25.0)
        base_fare = base_fare_for(distance_km)
        final_price = round(base_fare * surge, 2)

        timestamp = date.replace(hour=hour, minute=minute, second=0)

        rows.append({
            "trip_id": trip_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "date": date.strftime("%Y-%m-%d"),
            "hour": hour,
            "day_of_week": date.strftime("%A"),
            "is_weekend": bool(is_saturday),
            "is_festival": bool(festival),
            "festival_name": festival if festival else "",
            "pickup_area": pickup_area,
            "dropoff_area": dropoff_area,
            "distance_km": distance_km,
            "weather": weather,
            "traffic_level": traffic,          # 0 low - 3 severe
            "estimated_demand": int(demand),   # simulated ride requests in local window
            "estimated_supply": int(supply),   # simulated available drivers
            "demand_supply_ratio": round(demand / max(1, supply), 2),
            "base_fare_npr": base_fare,
            "surge_multiplier": surge,
            "final_price_npr": final_price,
        })
        trip_id += 1

df = pd.DataFrame(rows)
df.sort_values("timestamp", inplace=True)
df.reset_index(drop=True, inplace=True)

out_path = "/home/claude/surge_data/kathmandu_ride_surge_dataset.csv"
df.to_csv(out_path, index=False)
print(f"Rows generated: {len(df)}")
print(df.head(10).to_string())
print("\nSaved to:", out_path)
