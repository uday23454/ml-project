# 🏠 House Price Prediction — ML Project

> A complete, production-style Machine Learning project that predicts Indian residential
> property prices using Linear Regression, Decision Tree, and Random Forest models.

---

## 📁 Project Structure

```
house-price-prediction/
│
├── data/
│   ├── house_prices_raw.csv        ← Auto-generated (600 rows, with noise)
│   └── house_prices_clean.csv      ← After imputation & IQR outlier removal
│
├── notebook/
│   └── house_price_prediction.ipynb  ← Full EDA + modelling notebook
│
├── model/
│   ├── best_model.pkl              ← Serialised best model (Random Forest)
│   ├── best_model_name.pkl         ← Model name string
│   ├── scaler.pkl                  ← Fitted StandardScaler
│   └── feature_names.pkl           ← Ordered feature list
│
├── plots/
│   ├── 1_correlation_heatmap.png
│   ├── 2_price_distribution.png
│   ├── 3_area_vs_price.png
│   ├── 4_actual_vs_predicted.png
│   ├── 5_feature_importance.png
│   └── 6_model_comparison.png
│
├── train.py          ← Full pipeline: data gen → EDA → train → evaluate → save
├── app.py            ← Interactive CLI prediction app
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

```bash
# 1. Clone / unzip the project
cd house-price-prediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1 — Train the models
```bash
python train.py
```
This will:
- Generate a realistic 600-row dataset and save it to `data/`
- Clean the data (impute missing values, remove IQR outliers)
- Engineer 3 additional features
- Train & evaluate all three models
- Save the best model, scaler, and feature names to `model/`
- Export 6 visualisation plots to `plots/`

### Step 2 — Predict a house price
```bash
python app.py
```
Follow the interactive prompts.  Press **Enter** to use the default example values.

### Step 3 — Explore the notebook
```bash
jupyter notebook notebook/house_price_prediction.ipynb
```

---

## 📐 Mathematical Concepts

| Concept | Formula |
|---|---|
| Linear Regression | `ŷ = β₀ + β₁x₁ + β₂x₂ + … + βₙxₙ` |
| MSE | `(1/n) Σ(yᵢ − ŷᵢ)²` |
| RMSE | `√MSE` |
| MAE | `(1/n) Σ|yᵢ − ŷᵢ|` |
| R² | `1 − SSR/SST` |
| Gradient Descent | `βⱼ := βⱼ − α · ∂J/∂βⱼ` |

---

## 🏷️ Dataset Features

| Feature | Description |
|---|---|
| Area_sqft | Built-up area in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Floors | Number of floors |
| Parking | Number of parking spaces |
| House_Age | Age of property in years |
| Location_Rating | Locality quality score (1–10) |
| Distance_City_km | Distance from city centre (km) |
| Nearby_Schools | Number of schools within 3 km |
| Nearby_Hospitals | Number of hospitals within 5 km |
| **Price_INR** | **Target — selling price in Indian Rupees** |

---

## 🔬 Models Compared

| Model | Notes |
|---|---|
| Linear Regression | Baseline; interpretable coefficients |
| Decision Tree Regressor | Non-linear splits; prone to overfit |
| **Random Forest Regressor** | **Best performer; ensemble of 200 trees** |

---

## 📊 Sample Results (typical run)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ₹3.8 L | ₹5.1 L | 0.82 |
| Decision Tree | ₹2.4 L | ₹3.5 L | 0.91 |
| **Random Forest** | **₹1.9 L** | **₹2.7 L** | **0.95** |

---

## 🌐 Real-World Use Cases

- **Real Estate Companies** — Automated Valuation Models (AVM)
- **Property Portals** — Instant price estimates for listings
- **Banks / NBFCs** — Home loan eligibility & LTV calculation
- **Property Investment** — ROI analysis & market benchmarking
- **Smart City Planning** — Infrastructure impact on property values

---

## 📌 Example Prediction

```
Input:
  Area            = 1800 sq ft
  Bedrooms        = 3
  Bathrooms       = 2
  Floors          = 2
  Parking         = 1
  House Age       = 5 years
  Location Rating = 8 / 10
  Distance City   = 4 km
  Nearby Schools  = 3
  Nearby Hospitals= 2

Output:
  ★  Predicted House Price = ₹82,45,320
```

---

## 📜 License
MIT — free to use, modify, and distribute.
