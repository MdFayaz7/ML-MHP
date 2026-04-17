# Disaster Prediction System – Project Overview

## 1. Purpose

A **Flask-based web application** that predicts **flood**, **drought**, and **earthquake** risk for user-selected locations. It uses trained ML models (XGBoost), live and historical data, and provides both **live** and **demo** APIs for flood and drought.

---

## 2. Technology Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3, Flask |
| ML | XGBoost, scikit-learn, joblib |
| Data | pandas, numpy |
| APIs | requests (OpenWeather, LocationIQ, USGS) |
| Frontend | HTML/CSS/JS, Bootstrap 5, Leaflet.js |
| Class imbalance | imbalanced-learn (SMOTE, for earthquake) |

**Dependencies:** See `requirements.txt` (Flask, pandas, requests, joblib, scikit-learn, xgboost, imbalanced-learn).

---

## 3. Project Structure

```
flood_app/
├── app.py                    # Main entry; registers blueprints, serves home
├── flood.py                  # Flood module (routes, model, HTML/JS inlined)
├── drought.py                # Drought module (routes, model, 1-month-ahead logic, HTML/JS)
├── earth_quake.py            # Earthquake module (USGS, optional XGBoost, HTML/JS)
├── flood_training.py         # Train flood XGBoost regressor → xgb_flood_model.pkl
├── drought_training.py       # Train drought XGBoost classifier → drought_model.pkl
├── earthquake_training.py     # Train earthquake XGBoost classifier → earthquake_model.pkl
├── check_drought_training_data.py  # Verify drought training uses full soil_data.csv
├── requirements.txt
├── templates/
│   ├── base.html             # Dark theme layout, navbar, Bootstrap
│   ├── home.html             # Landing page with 3 disaster cards
│   └── index.html            # Standalone flood template (optional)
├── static/
│   └── script.js             # Legacy flood script (flood/drought use inlined JS)
├── india flood dataset.csv   # Raw India rainfall (monthly by subdivision/year)
├── india_flood_dataset_processed.csv  # Processed copy (created by flood_training.py)
├── soil_data.csv             # Soil/land features by location (lat/lon)
├── xgb_flood_model.pkl       # Flood model (created by flood_training.py)
├── drought_model.pkl         # Drought model (created by drought_training.py)
└── earthquake_model.pkl       # Earthquake model (created by earthquake_training.py)
```

---

## 4. Application Entry and Routes

- **Run:** `python app.py` (or `python3 app.py`) → Flask runs in debug mode.
- **Home:** `GET /` → Renders `templates/home.html` (three cards: Flood, Drought, Earthquake).

| Blueprint | Prefix | Main pages / APIs |
|-----------|--------|--------------------|
| Flood | `/flood` | `GET /flood` (page), `POST /flood/predict`, `POST /flood/predict_5day`, `POST /flood/api/demo/flood`, `GET /flood/search` |
| Drought | `/drought` | `GET /drought` (page), `POST /drought/predict`, `POST /drought/predict_5day`, `POST /drought/api/demo/drought`, `GET /drought/search` |
| Earthquake | `/earthquake` | `GET /earthquake` (page), `POST /earthquake/predict`, `GET /earthquake/search` |

---

## 5. Flood Module

### 5.1 Data and model

- **Dataset:** `india flood dataset.csv` – monthly rainfall (JAN–DEC, ANNUAL) by subdivision and year.
- **Processed:** `india_flood_dataset_processed.csv` (same data, written by `flood_training.py`).
- **Model:** XGBoost **regressor** (`xgb_flood_model.pkl`) predicting annual rainfall–like value; risk = HIGH if prediction ≥ 800, else LOW.
- **Features:** 12 monthly columns (JAN–DEC). At inference, only one value (e.g. daily/monthly rainfall) is passed in the first position; rest are zero.

### 5.2 Training (`flood_training.py`)

- **Target:** `ANNUAL`.
- **Split:** 80% train, 20% test, `random_state=42`.
- **Metrics:** MSE, R² on test set.
- **Output:** `xgb_flood_model.pkl`, `india_flood_dataset_processed.csv`.

### 5.3 Live prediction

- **OpenWeather API:** 5-day forecast → daily rainfall aggregated by local day.
- **LocationIQ:** Reverse geocoding for place name.
- **Endpoints:**  
  - `POST /flood/predict` – single-day risk.  
  - `POST /flood/predict_5day` – 5-day table (date, predicted rainfall mm, flood risk).

### 5.4 Demo API

- **Endpoint:** `POST /flood/api/demo/flood`.
- **Data:** Last 30 rows of `india flood dataset.csv`; monthly columns cycled to form 30 “days” of rainfall.
- **Usage:** Batch prediction over all 30 days; response includes forecast list and `mode`, `data_window`.
- **Frontend:** “Own API (Demo API)” uses this when selected; “Live Prediction” uses live 5-day API.

---

## 6. Drought Module

### 6.1 Data and model

- **Dataset:** `soil_data.csv` – soil/land features (elevation, slopes, aspects, land use, etc.) and lat/lon.
- **Model:** XGBoost **classifier** (`drought_model.pkl`) – binary: LOW (0) / HIGH (1) drought severity.
- **Features:** All numeric columns except `fips`, `lat`, `lon`, and target; includes soil + `weather_temp`, `weather_humidity`, `weather_rain_1h` (from API or synthetic).

### 6.2 Training (`drought_training.py`)

- **Target:** `drought_severity` (0/1). If missing, synthetic target from elevation and land use.
- **Weather:** `FETCH_WEATHER=true` (default) → OpenWeather current weather per location; `FETCH_WEATHER=false` → synthetic weather (no API).
- **Split:** 75% train, 25% test, stratified.
- **Metrics:** Train accuracy, test accuracy, optional cross-validation.
- **Output:** `drought_model.pkl` (dict: `model`, `feature_names`).

### 6.3 Prediction horizon: 1 month ahead

- **Logic:** Uses last 30 days of data (historical or simulated) to compute trends (temperature, rainfall, humidity). Projects conditions 30 days ahead and runs the classifier to get drought risk.
- **Live:** `POST /drought/predict_5day` – builds 30-day “historical” from current forecast, then predicts 5 days at 30-day horizon.
- **Demo:** `POST /drought/api/demo/drought` – uses last 100 rows of `soil_data.csv`; last 30 days used as history, then predicts up to 30 days ahead (batch).

### 6.4 Frontend

- **Table:** Day, Date, Predicted rainfall (mm). No per-day “Drought risk” column.
- **Risk level:** Single overall **Risk level: HIGH / LOW** (HIGH if any day is HIGH), shown above the table and in the map popup.

---

## 7. Earthquake Module

### 7.1 Data and model

- **Data source:** USGS API – live earthquake events (lat, lon, depth, mag) around a point, configurable radius and time window.
- **Model (optional):** XGBoost **classifier** (`earthquake_model.pkl`) – 3 classes: 0 = Low, 1 = Medium, 2 = High. Uses last 10 events flattened (40 features) after MinMax scaling.
- **Fallback:** If model not loaded, rule-based risk from max magnitude (e.g. ≥6 → High, ≥4 → Medium, else Low).

### 7.2 Training (`earthquake_training.py`)

- **Data:** Fetched from USGS (e.g. 2020–2025, min magnitude 3).
- **Labels:** Low (&lt;4), Medium (4–6), High (≥6).
- **Sequence:** Last 10 events × 4 features → 40-dim input; target = risk at next event.
- **Imbalance:** SMOTE on training set for High class; class weights.
- **Metrics:** Test accuracy, classification report, confusion matrix, High-risk recall, CV accuracy.
- **Output:** `earthquake_model.pkl` (model, scaler, feature_cols, sequence_steps).

### 7.3 Live prediction

- **Endpoint:** `POST /earthquake/predict` – body: lat, lon, optional radius_km, min_mag, days_back.
- **Flow:** Fetch USGS events → if model loaded and enough events, predict risk with model; else rule-based. Returns risk level (0/1/2), event count, max magnitude.
- **UI:** Map with risk-based coloring (e.g. red/yellow/green).

---

## 8. External APIs

| API | Purpose | Used in |
|-----|---------|--------|
| OpenWeather (forecast) | 5-day weather (temp, humidity, rain) | Flood live, Drought live |
| LocationIQ | Geocoding / reverse geocoding | Flood, Drought, Earthquake |
| USGS Earthquake | Past earthquake events by location/time | Earthquake |

API keys are in code or env (e.g. `OPENWEATHER_API_KEY` for drought). For production, move to environment variables.

---

## 9. Frontend Summary

- **Home:** Bootstrap 5 + dark theme; three cards linking to `/flood`, `/drought`, `/earthquake`.
- **Flood / Drought pages:** Served by Flask with inlined HTML + JS (no separate template file). Leaflet map, search box, “Live Prediction” vs “Own API (Demo API)” buttons, mode and data-window text, forecast table.
- **Earthquake page:** Same pattern; map shows risk zone and event info.
- **Drought:** Single “Risk level: HIGH/LOW” from prediction result; no per-day risk column.

---

## 10. Model Metrics (from training runs)

| Model | Metric | Typical value |
|-------|--------|----------------|
| Flood | R² | ~0.97 |
| Flood | MSE | ~22,453 |
| Drought | Test accuracy | ~97.9% (synthetic weather); can differ with live API |
| Drought | Train accuracy | ~99.6% |
| Earthquake | Test accuracy | ~69.5% |
| Earthquake | CV accuracy | ~80.5% |

(Exact numbers depend on data and run; run the training scripts to reproduce.)

---

## 11. How to Run

1. **Install:** `pip install -r requirements.txt`
2. **Train models (optional if .pkl already present):**
   - `python flood_training.py`
   - `FETCH_WEATHER=false python drought_training.py` (or `true` for live weather)
   - `python earthquake_training.py` (needs network for USGS)
3. **Start app:** `python app.py` → open http://127.0.0.1:5000/
4. **Use:** Click a disaster card → search or click map → see predictions and (for drought) risk level.

---

## 12. Design Notes

- **Flood/Drought demo APIs** are separate from live APIs; they use only dataset-derived or prepared data (no model retraining, no synthetic data in the sense of inventing new rows).
- **Drought** is explicitly “1 month ahead”: predictions are for conditions 30 days in the future based on historical trends.
- **Earthquake** can run without `earthquake_model.pkl` using rule-based risk.
- **check_drought_training_data.py** ensures drought training uses all rows/columns of `soil_data.csv` as intended.

This document reflects the project as of the latest edits (flood_training rename, drought 1-month-ahead, risk level on drought page, demo APIs, and metrics).
