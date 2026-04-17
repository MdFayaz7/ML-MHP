"""
Drought prediction model training script.
Reads soil_data.csv, merges OpenWeatherMap weather data per location, trains an
XGBoost classifier to predict drought severity with anti-overfitting settings, and saves drought_model.pkl.
"""

import os
import time
import pandas as pd
import numpy as np
import joblib
import requests
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from dotenv import load_dotenv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load environment variables
load_dotenv()

PLOTS_DIR = "static/plots"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SOIL_CSV = "soil_data.csv"
MODEL_PATH = "drought_model.pkl"
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
FETCH_WEATHER = os.getenv("FETCH_WEATHER", "true").lower() == "true"  # Set FETCH_WEATHER=false to use synthetic weather only

if not OPENWEATHER_API_KEY:
    raise ValueError("OPENWEATHER_API_KEY not found in environment variables. Please set it in .env file.")

# Expected soil/land columns (subset used if present)
SOIL_FEATURE_COLS = [
    "elevation",
    "slope1", "slope2", "slope3", "slope4", "slope5", "slope6", "slope7", "slope8",
    "aspectN", "aspectE", "aspectS", "aspectW", "aspectUnknown",
    "WAT_LAND", "NVG_LAND", "URB_LAND", "GRS_LAND", "FOR_LAND",
    "CULTRF_LAND", "CULTIR_LAND", "CULT_LAND",
    "SQ1", "SQ2", "SQ3", "SQ4", "SQ5", "SQ6", "SQ7",
]
TARGET_COL = "drought_severity"  # 0 = LOW, 1 = HIGH (or 0/1/2 for severity classes)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_soil_data(csv_path: str) -> pd.DataFrame:
    """Load soil/land CSV and normalize column names (strip spaces)."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def fetch_weather_for_location(lat: float, lon: float, api_key: str) -> dict:
    """Fetch current weather (temp, humidity, rain) from OpenWeatherMap for one location."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
    try:
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        d = r.json()
        main = d.get("main", {})
        rain = d.get("rain", {}) or {}
        return {
            "temp": main.get("temp", np.nan),
            "humidity": main.get("humidity", np.nan),
            "rain_1h": rain.get("1h", 0.0),
        }
    except Exception:
        return {"temp": np.nan, "humidity": np.nan, "rain_1h": 0.0}


def merge_weather_api(df: pd.DataFrame, api_key: str) -> pd.DataFrame:
    """Fetch live weather for each row (lat/lon) and add weather_temp, weather_humidity, weather_rain_1h."""
    if "lat" not in df.columns or "lon" not in df.columns:
        return df
    temps, humids, rains = [], [], []
    n = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        w = fetch_weather_for_location(row["lat"], row["lon"], api_key)
        temps.append(w["temp"])
        humids.append(w["humidity"])
        rains.append(w["rain_1h"])
        if (i + 1) % 10 == 0:
            print(f"  Fetched weather {i + 1}/{n}...")
        time.sleep(0.15)  # avoid rate limits
    df = df.copy()
    df["weather_temp"] = temps
    df["weather_humidity"] = humids
    df["weather_rain_1h"] = rains
    return df


def add_synthetic_weather(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Add synthetic weather columns so the model always has the same feature set for inference."""
    rng = np.random.RandomState(random_state)
    n = len(df)
    df = df.copy()
    df["weather_temp"] = rng.uniform(20, 38, n)
    df["weather_humidity"] = rng.uniform(30, 95, n)
    df["weather_rain_1h"] = rng.uniform(0, 15, n)
    return df


# ---------------------------------------------------------------------------
# Feature processing and target
# ---------------------------------------------------------------------------
def ensure_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    If no drought label column exists, compute a synthetic drought severity (0 or 1)
    from available features so the pipeline can run. Replace with real labels when available.
    """
    if TARGET_COL in df.columns:
        return df
    # Synthetic: higher elevation + lower water/grass land -> higher drought propensity
    df = df.copy()
    elev = df["elevation"] if "elevation" in df.columns else pd.Series(0, index=df.index)
    wat = df["WAT_LAND"] if "WAT_LAND" in df.columns else pd.Series(0, index=df.index)
    grs = df["GRS_LAND"] if "GRS_LAND" in df.columns else pd.Series(0, index=df.index)
    # Simple index: higher elev, less water/grass -> 1 (HIGH), else 0 (LOW)
    drought_index = (elev.fillna(0) / 500) - (wat.fillna(0) + grs.fillna(0)) / 100
    df[TARGET_COL] = (drought_index > drought_index.median()).astype(int)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature columns present in df (numeric, excluding id/target)."""
    exclude = {"fips", "lat", "lon", TARGET_COL}
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in exclude and c in df.columns]


def process_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Select and fill missing values for feature columns."""
    X = df[feature_cols].copy()
    X = X.fillna(X.median())
    return X


# ---------------------------------------------------------------------------
# Training and saving (XGBoost with anti-overfitting)
# ---------------------------------------------------------------------------
def train_model(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> tuple:
    """
    Train XGBoost classifier with anti-overfitting settings:
    - Shallow trees (max_depth=5), moderate n_estimators, low learning_rate.
    - L1/L2 regularization (reg_alpha, reg_lambda), subsample and colsample_bytree.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.3,
        reg_lambda=1.0,
        random_state=random_state,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    return (
        model,
        X_train.columns.tolist(),
        X_train, y_train, train_pred,
        X_test, y_test, test_pred,
    )


def evaluate(y_true, y_pred, label: str = "Test"):
    """Print accuracy and classification report."""
    acc = accuracy_score(y_true, y_pred)
    print(f"{label} accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))


def save_model_and_metadata(model, feature_names: list, path: str = MODEL_PATH):
    """Save trained model and list of feature names for inference."""
    joblib.dump({"model": model, "feature_names": feature_names}, path)
    print(f"Model and feature names saved to {path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    # 1) Load data
    print("Loading soil data from", SOIL_CSV)
    df = load_soil_data(SOIL_CSV)

    # 2) Weather: use API for each location (train on soil_data + real weather)
    if FETCH_WEATHER and "lat" in df.columns and "lon" in df.columns:
        print("Fetching weather from OpenWeather API for each location...")
        df = merge_weather_api(df, OPENWEATHER_API_KEY)
        df["weather_temp"] = df["weather_temp"].fillna(df["weather_temp"].median())
        df["weather_humidity"] = df["weather_humidity"].fillna(df["weather_humidity"].median())
        df["weather_rain_1h"] = df["weather_rain_1h"].fillna(0)
    else:
        print("Adding synthetic weather (set FETCH_WEATHER=True to use live API).")
        df = add_synthetic_weather(df)

    # 3) Ensure target exists (synthetic if missing)
    df = ensure_target_column(df)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing and could not be computed.")

    # 4) Feature columns and processing
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric feature columns found. Check column names in soil_data.csv.")
    print("Using features:", feature_cols)

    X = process_features(df, feature_cols)
    y = df[TARGET_COL]

    # 5) Train XGBoost with anti-overfitting; report train vs test to spot overfitting
    print("\nTraining XGBoost (anti-overfitting: max_depth=5, reg_alpha/reg_lambda, subsample=0.8)...")
    out = train_model(X, y)
    model = out[0]
    used_features = out[1]
    X_train, y_train, train_pred = out[2], out[3], out[4]
    X_test, y_test, test_pred = out[5], out[6], out[7]

    print("\n--- Train set ---")
    evaluate(y_train, train_pred, "Train")
    print("\n--- Test set (holdout) ---")
    evaluate(y_test, test_pred, "Test")
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    if train_acc - test_acc > 0.15:
        print("\n[Note] Large gap between train and test accuracy may indicate overfitting; consider more data or stronger regularization.")

    # Optional: cross-validation if enough samples
    n_cv = max(2, min(5, len(y) // 4))
    if len(y) >= 10:
        cv_scores = cross_val_score(model, X, y, cv=n_cv, scoring="accuracy")
        print(f"\nCross-validation accuracy ({n_cv}-fold, mean ± std): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 6) Save model and feature list for the Flask app
    save_model_and_metadata(model, used_features, MODEL_PATH)

    # 7) Visualizations
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Confusion matrix heatmap
    cm = confusion_matrix(y_test, test_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["LOW", "HIGH"])
    ax.set_yticklabels(["LOW", "HIGH"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Drought Model: Confusion Matrix\nTest Accuracy = {:.2%}".format(test_acc))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "drought_confusion_matrix.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved drought_confusion_matrix.png")

    # Feature importance (top 15)
    imp = model.feature_importances_
    idx = sorted(range(len(imp)), key=lambda i: imp[i], reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([used_features[i] for i in idx], [imp[i] for i in idx], color="forestgreen", alpha=0.8, edgecolor="black")
    ax.set_xlabel("Importance")
    ax.set_title("Drought Model: Top 15 Feature Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "drought_feature_importance.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved drought_feature_importance.png")

    # Train vs Test accuracy bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Train", "Test"], [train_acc, test_acc], color=["#22c55e", "#0ea5e9"], edgecolor="black")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Drought Model: Train vs Test Accuracy")
    for i, v in enumerate([train_acc, test_acc]):
        ax.text(i, v + 0.02, "{:.2%}".format(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "drought_accuracy.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved drought_accuracy.png")

    print("Done.")


if __name__ == "__main__":
    main()
