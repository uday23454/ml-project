"""
============================================================
  House Price Prediction — app.py
  Loads trained model and predicts price for custom input
============================================================
"""

import os, sys
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

MODEL_PATH    = os.path.join("model", "best_model.pkl")
SCALER_PATH   = os.path.join("model", "scaler.pkl")
FEATURES_PATH = os.path.join("model", "feature_names.pkl")


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        print("\n  [ERROR] Model not found. Please run:  python train.py\n")
        sys.exit(1)
    model    = joblib.load(MODEL_PATH)
    scaler   = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)
    name     = joblib.load("model/best_model_name.pkl")
    return model, scaler, features, name


def get_float(prompt, lo=None, hi=None):
    while True:
        try:
            val = float(input(prompt))
            if lo is not None and val < lo:
                print(f"    ⚠  Value must be ≥ {lo}")
                continue
            if hi is not None and val > hi:
                print(f"    ⚠  Value must be ≤ {hi}")
                continue
            return val
        except ValueError:
            print("    ⚠  Please enter a valid number.")


def predict(model, scaler, features, user_data: dict) -> float:
    """
    Build feature vector from user_data, add engineered features,
    scale it, and return the predicted price in INR.
    """
    # Engineered features (must match train.py)
    user_data["Area_per_Bedroom"]     = user_data["Area_sqft"] / (user_data["Bedrooms"] + 1)
    user_data["Amenity_Score"]        = user_data["Nearby_Schools"] + user_data["Nearby_Hospitals"] * 1.5
    user_data["Value_Location_Index"] = user_data["Location_Rating"] / (user_data["Distance_City_km"] + 1)

    X = np.array([[user_data[f] for f in features]])
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)[0]


def fmt_inr(amount: float) -> str:
    """Format large number in Indian comma style (lakhs/crores)."""
    amount = int(round(amount))
    s = str(amount)
    if len(s) <= 3:
        return "₹" + s
    last3 = s[-3:]
    rest   = s[:-3]
    parts  = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return "₹" + ",".join(reversed(parts)) + "," + last3


def main():
    model, scaler, features, model_name = load_artifacts()

    banner = """
╔══════════════════════════════════════════════════════════╗
║         🏠  HOUSE PRICE PREDICTION SYSTEM  🏠            ║
║              Model: {:<35}║
╚══════════════════════════════════════════════════════════╝
""".format(model_name)
    print(banner)

    print("  Enter house details below (press Enter to use default):\n")

    # Defaults match the worked example in the brief
    defaults = {
        "Area_sqft"       : 1800,
        "Bedrooms"        : 3,
        "Bathrooms"       : 2,
        "Floors"          : 2,
        "Parking"         : 1,
        "House_Age"       : 5,
        "Location_Rating" : 8,
        "Distance_City_km": 4,
        "Nearby_Schools"  : 3,
        "Nearby_Hospitals": 2,
    }

    prompts = [
        ("Area_sqft",        "  Area (sq ft)                 [default 1800]: ", 100,  10000),
        ("Bedrooms",         "  Number of Bedrooms           [default 3]   : ", 1,    10),
        ("Bathrooms",        "  Number of Bathrooms          [default 2]   : ", 1,    10),
        ("Floors",           "  Number of Floors             [default 2]   : ", 1,    5),
        ("Parking",          "  Parking Spaces               [default 1]   : ", 0,    5),
        ("House_Age",        "  House Age (years)            [default 5]   : ", 0,    80),
        ("Location_Rating",  "  Location Rating (1–10)       [default 8]   : ", 1,    10),
        ("Distance_City_km", "  Distance from City (km)      [default 4]   : ", 0.1,  100),
        ("Nearby_Schools",   "  Nearby Schools Count         [default 3]   : ", 0,    20),
        ("Nearby_Hospitals", "  Nearby Hospitals Count       [default 2]   : ", 0,    10),
    ]

    user_data = {}
    for key, prompt, lo, hi in prompts:
        raw = input(prompt).strip()
        if raw == "":
            user_data[key] = float(defaults[key])
            print(f"    → using default: {defaults[key]}")
        else:
            try:
                val = float(raw)
                if lo is not None and val < lo:
                    print(f"    ⚠  Clamping to min {lo}")
                    val = float(lo)
                if hi is not None and val > hi:
                    print(f"    ⚠  Clamping to max {hi}")
                    val = float(hi)
                user_data[key] = val
            except ValueError:
                print(f"    ⚠  Invalid input — using default {defaults[key]}")
                user_data[key] = float(defaults[key])

    price = predict(model, scaler, features, user_data)

    print("""
┌──────────────────────────────────────────────────┐
│              PREDICTION RESULT                    │
├──────────────────────────────────────────────────┤
│  Area          : {:>8.0f}  sq ft                │
│  Bedrooms      : {:>8.0f}                        │
│  Bathrooms     : {:>8.0f}                        │
│  Floors        : {:>8.0f}                        │
│  Parking Spaces: {:>8.0f}                        │
│  House Age     : {:>8.0f}  years                 │
│  Location Rtg  : {:>8.0f} / 10                   │
│  Distance City : {:>8.1f}  km                    │
│  Nearby Schools: {:>8.0f}                        │
│  Nearby Hosp.  : {:>8.0f}                        │
├──────────────────────────────────────────────────┤
│  ★  Predicted Price : {:>20s}      │
└──────────────────────────────────────────────────┘
""".format(
        user_data["Area_sqft"],
        user_data["Bedrooms"],
        user_data["Bathrooms"],
        user_data["Floors"],
        user_data["Parking"],
        user_data["House_Age"],
        user_data["Location_Rating"],
        user_data["Distance_City_km"],
        user_data["Nearby_Schools"],
        user_data["Nearby_Hospitals"],
        fmt_inr(price),
    ))

    # Real-world use cases
    print("  📋  Real-World Applications:")
    print("      • Real Estate Companies    — automate property valuation")
    print("      • Property Portals         — instant price estimates for listings")
    print("      • Banks / NBFCs            — home loan eligibility & LTV ratio")
    print("      • Property Investment      — ROI analysis & market comparison")
    print("      • Smart City Planning      — infrastructure value mapping\n")


if __name__ == "__main__":
    main()
