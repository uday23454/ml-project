"""
============================================================
  House Price Prediction — train.py
  Senior ML Engineer Pipeline
  Covers: Data Generation → EDA → Feature Engineering →
          Scaling → Model Training → Evaluation → Saving
============================================================

MATHEMATICAL CONCEPTS
─────────────────────
1. Linear Regression Formula
   y = β0 + β1x1 + β2x2 + ... + βnxn

2. Cost Function (Mean Squared Error)
   MSE = (1/n) Σ(yi − ŷi)²

3. Root Mean Squared Error
   RMSE = √MSE

4. Mean Absolute Error
   MAE = (1/n) Σ|yi − ŷi|

5. R² (Coefficient of Determination)
   R² = 1 − SSR/SST
   where SSR = Σ(yi − ŷi)²  (residual sum of squares)
         SST = Σ(yi − ȳ)²   (total sum of squares)

6. Gradient Descent (parameter update rule)
   βj := βj − α · (∂J/∂βj)
   where α = learning rate, J = cost function
"""

import os, warnings
warnings.filterwarnings("ignore")
os.makedirs("data",   exist_ok=True)
os.makedirs("model",  exist_ok=True)
os.makedirs("plots",  exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection    import train_test_split, cross_val_score
from sklearn.preprocessing      import StandardScaler
from sklearn.linear_model       import LinearRegression
from sklearn.tree               import DecisionTreeRegressor
from sklearn.ensemble           import RandomForestRegressor
from sklearn.metrics            import mean_absolute_error, mean_squared_error, r2_score

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATASET GENERATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1 — Generating Realistic Dataset (600 records)")
print("="*60)

N = 600

area              = np.random.randint(500, 5000, N).astype(float)
bedrooms          = np.random.randint(1, 7, N).astype(float)
bathrooms         = np.clip(np.round(bedrooms * np.random.uniform(0.5, 1.2, N)), 1, 6)
floors            = np.random.randint(1, 5, N).astype(float)
parking           = np.random.randint(0, 4, N).astype(float)
house_age         = np.random.randint(0, 40, N).astype(float)
location_rating   = np.random.randint(1, 11, N).astype(float)
distance_city     = np.round(np.random.uniform(0.5, 30, N), 1)
nearby_schools    = np.random.randint(0, 10, N).astype(float)
nearby_hospitals  = np.random.randint(0, 5, N).astype(float)

# Realistic price formula (INR) with noise
base_price = (
      area            * 3500
    + bedrooms        * 150_000
    + bathrooms       * 80_000
    + floors          * 50_000
    + parking         * 60_000
    - house_age       * 25_000
    + location_rating * 200_000
    - distance_city   * 30_000
    + nearby_schools  * 40_000
    + nearby_hospitals* 55_000
)
noise = np.random.normal(0, 300_000, N)
price = np.clip(base_price + noise, 500_000, None)

df = pd.DataFrame({
    "Area_sqft"         : area,
    "Bedrooms"          : bedrooms,
    "Bathrooms"         : bathrooms,
    "Floors"            : floors,
    "Parking"           : parking,
    "House_Age"         : house_age,
    "Location_Rating"   : location_rating,
    "Distance_City_km"  : distance_city,
    "Nearby_Schools"    : nearby_schools,
    "Nearby_Hospitals"  : nearby_hospitals,
    "Price_INR"         : price.round(0),
})

# Inject ~5 % missing values for realism
for col in ["Area_sqft", "Location_Rating", "Nearby_Schools"]:
    idx = np.random.choice(df.index, size=int(0.05 * N), replace=False)
    df.loc[idx, col] = np.nan

# Inject a handful of outliers
df.loc[df.sample(5, random_state=SEED).index, "Area_sqft"]  = 15_000
df.loc[df.sample(3, random_state=SEED+1).index, "Price_INR"] = 50_000

df.to_csv("data/house_prices_raw.csv", index=False)
print(f"  ✔  Raw dataset saved  →  data/house_prices_raw.csv  ({N} rows)")
print(df.head())

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA PREPROCESSING & CLEANING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2 — Preprocessing & Cleaning")
print("="*60)

print(f"\n  Missing values before cleaning:\n{df.isnull().sum()}")

# 2a. Fill missing values with median (must happen before outlier removal)
for col in df.columns:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

print(f"\n  Missing values after cleaning:\n{df.isnull().sum()}")

# 2b. Remove outliers using IQR on Area_sqft and Price_INR
def remove_outliers_iqr(data, col):
    Q1, Q3 = data[col].quantile(0.25), data[col].quantile(0.75)
    IQR    = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    before = len(data)
    data   = data[(data[col] >= lower) & (data[col] <= upper)]
    print(f"  [{col}]  removed {before - len(data)} outlier rows (IQR method)")
    return data

df = remove_outliers_iqr(df, "Area_sqft")
df = remove_outliers_iqr(df, "Price_INR")
df.reset_index(drop=True, inplace=True)

df.to_csv("data/house_prices_clean.csv", index=False)
print(f"\n  ✔  Clean dataset saved  →  data/house_prices_clean.csv  ({len(df)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS (EDA) — VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3 — EDA & Visualisations")
print("="*60)

FEATURES = [c for c in df.columns if c != "Price_INR"]

# ── 3a. Correlation Heatmap ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            square=True, linewidths=0.5, ax=ax)
ax.set_title("Correlation Heatmap", fontsize=16, fontweight="bold", pad=14)
fig.tight_layout()
fig.savefig("plots/1_correlation_heatmap.png", dpi=150)
plt.close()
print("  ✔  Saved plots/1_correlation_heatmap.png")

# ── 3b. Price Distribution ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(df["Price_INR"] / 1e6, bins=35, kde=True, color="#2196F3", ax=ax)
ax.set_xlabel("Price (₹ Millions)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("House Price Distribution", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("plots/2_price_distribution.png", dpi=150)
plt.close()
print("  ✔  Saved plots/2_price_distribution.png")

# ── 3c. Area vs Price Scatter ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(df["Area_sqft"], df["Price_INR"] / 1e6,
                c=df["Location_Rating"], cmap="plasma", alpha=0.65, s=40)
cb = fig.colorbar(sc, ax=ax)
cb.set_label("Location Rating", fontsize=11)
ax.set_xlabel("Area (sq ft)", fontsize=12)
ax.set_ylabel("Price (₹ Millions)", fontsize=12)
ax.set_title("Area vs Price  (colour = Location Rating)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig("plots/3_area_vs_price.png", dpi=150)
plt.close()
print("  ✔  Saved plots/3_area_vs_price.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE ENGINEERING & SCALING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 4 — Feature Engineering & Scaling")
print("="*60)

# Derived features
df["Area_per_Bedroom"]    = df["Area_sqft"]  / (df["Bedrooms"]  + 1)
df["Amenity_Score"]       = df["Nearby_Schools"] + df["Nearby_Hospitals"] * 1.5
df["Value_Location_Index"]= df["Location_Rating"] / (df["Distance_City_km"] + 1)
FEATURES = [c for c in df.columns if c != "Price_INR"]
print(f"  ✔  Features after engineering ({len(FEATURES)}): {FEATURES}")

X = df[FEATURES].values
y = df["Price_INR"].values

# Train-Test Split  80 : 20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED)
print(f"\n  Train : {X_train.shape[0]}  |  Test : {X_test.shape[0]}")

# StandardScaler  →  z = (x − μ) / σ
scaler  = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)
joblib.dump(scaler,  "model/scaler.pkl")
joblib.dump(FEATURES, "model/feature_names.pkl")
print("  ✔  Scaler fitted & saved  →  model/scaler.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 5 — Model Training & Evaluation")
print("="*60)

def evaluate(name, model, Xtr, ytr, Xte, yte):
    """Train, evaluate and return metrics dict."""
    model.fit(Xtr, ytr)
    y_pred = model.predict(Xte)

    mae  = mean_absolute_error(yte, y_pred)
    mse  = mean_squared_error(yte, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(yte, y_pred)
    cv   = cross_val_score(model, Xtr, ytr, cv=5,
                           scoring="r2", n_jobs=-1).mean()

    print(f"\n  ── {name} ──")
    print(f"     MAE  : ₹{mae:>15,.0f}")
    print(f"     MSE  : ₹{mse:>15,.0f}")
    print(f"     RMSE : ₹{rmse:>15,.0f}")
    print(f"     R²   : {r2:.4f}")
    print(f"     CV R²: {cv:.4f}  (5-fold)")

    return {"name": name, "model": model, "y_pred": y_pred,
            "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "CV_R2": cv}

results = []
results.append(evaluate("Linear Regression",
                         LinearRegression(),
                         Xs_train, y_train, Xs_test, y_test))
results.append(evaluate("Decision Tree Regressor",
                         DecisionTreeRegressor(max_depth=10, random_state=SEED),
                         Xs_train, y_train, Xs_test, y_test))
results.append(evaluate("Random Forest Regressor",
                         RandomForestRegressor(n_estimators=200,
                                               max_depth=15,
                                               random_state=SEED,
                                               n_jobs=-1),
                         Xs_train, y_train, Xs_test, y_test))

# Pick best model by R²
best = max(results, key=lambda r: r["R2"])
print(f"\n  ★  Best Model: {best['name']}  (R² = {best['R2']:.4f})")

# Save best model
joblib.dump(best["model"], "model/best_model.pkl")
joblib.dump(best["name"],  "model/best_model_name.pkl")
print(f"  ✔  Best model saved  →  model/best_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# 6. FURTHER VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 6 — Additional Visualisations")
print("="*60)

# ── 4. Actual vs Predicted (all three models) ────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, r in zip(axes, results):
    ax.scatter(y_test / 1e6, r["y_pred"] / 1e6, alpha=0.5, s=30, color="#E91E63")
    lims = [min(y_test.min(), r["y_pred"].min()) / 1e6,
            max(y_test.max(), r["y_pred"].max()) / 1e6]
    ax.plot(lims, lims, "k--", lw=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual Price (₹M)", fontsize=11)
    ax.set_ylabel("Predicted Price (₹M)", fontsize=11)
    ax.set_title(f"{r['name']}\nR² = {r['R2']:.4f}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
fig.suptitle("Actual vs Predicted Prices", fontsize=15, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig("plots/4_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✔  Saved plots/4_actual_vs_predicted.png")

# ── 5. Feature Importance (Random Forest) ───────────────────────────────────
rf_model = next(r["model"] for r in results if "Random Forest" in r["name"])
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
importances.plot.barh(ax=ax, color=plt.cm.viridis(
    np.linspace(0.2, 0.85, len(importances))))
ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Feature Importance — Random Forest", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig("plots/5_feature_importance.png", dpi=150)
plt.close()
print("  ✔  Saved plots/5_feature_importance.png")

# ── 6. Model Comparison Bar Chart ────────────────────────────────────────────
metrics_df = pd.DataFrame([{
    "Model": r["name"], "MAE": r["MAE"]/1e5,
    "RMSE": r["RMSE"]/1e5, "R²": r["R2"]}
    for r in results])

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
palette = ["#1976D2", "#388E3C", "#F57C00"]
for ax, (col, ylabel) in zip(axes, [
        ("MAE",  "MAE (₹ Lakhs)"),
        ("RMSE", "RMSE (₹ Lakhs)"),
        ("R²",   "R² Score")]):
    bars = ax.bar(metrics_df["Model"], metrics_df[col], color=palette, width=0.5)
    ax.set_title(col, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticklabels(metrics_df["Model"], rotation=15, ha="right", fontsize=9)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01 * bar.get_height(),
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Model Comparison", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("plots/6_model_comparison.png", dpi=150)
plt.close()
print("  ✔  Saved plots/6_model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 7 — Performance Summary")
print("="*60)
summary = pd.DataFrame([{
    "Model" : r["name"],
    "MAE (₹)"  : f"{r['MAE']:,.0f}",
    "MSE (₹²)" : f"{r['MSE']:,.0f}",
    "RMSE (₹)" : f"{r['RMSE']:,.0f}",
    "R²"       : f"{r['R2']:.4f}",
    "CV R²"    : f"{r['CV_R2']:.4f}",
} for r in results])
print(summary.to_string(index=False))

print("\n  ✔  Training complete.  All artefacts saved in model/ and plots/\n")
