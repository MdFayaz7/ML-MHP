# Earthquake risk module (API + UI served via templates/static).
# Uses trained XGBoost model (earthquake_model.pkl from earthquake_training.py) when present; else rule-based risk.
from flask import Blueprint, request, jsonify, render_template, session
import os
import numpy as np
import pandas as pd
import requests
import joblib
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from auth import send_risk_alert_sms


def _is_preferred_location(lat: float, lon: float) -> bool:
    """Return True if (lat, lon) is close to the logged-in user's preferred location."""
    try:
        plat = session.get("preferred_lat")
        plon = session.get("preferred_lon")
        if plat is None or plon is None:
            return False
        plat = float(plat)
        plon = float(plon)
    except (TypeError, ValueError):
        return False
    return abs(plat - lat) < 0.05 and abs(plon - lon) < 0.05

# Load environment variables
load_dotenv()

earthquake_bp = Blueprint("earthquake", __name__)

LOCATIONIQ_KEY = os.getenv("LOCATIONIQ_KEY")
if not LOCATIONIQ_KEY:
    raise ValueError("LOCATIONIQ_KEY not found in environment variables. Please set it in .env file.")
DEFAULT_RADIUS_KM = 200
DEFAULT_MIN_MAG = 2
DEFAULT_DAYS_BACK = 150

# Trained model from earthquake_training.py (single .pkl, no TensorFlow)
MODEL_PATH = "earthquake_model.pkl"
FEATURE_COLS = ["latitude", "longitude", "depth", "mag"]
SEQUENCE_STEPS = 10

_earthquake_model = None
_earthquake_scaler = None
_earthquake_steps = SEQUENCE_STEPS


def _load_earthquake_model():
    global _earthquake_model, _earthquake_scaler, _earthquake_steps
    if _earthquake_model is not None:
        return True
    if not os.path.isfile(MODEL_PATH):
        return False
    try:
        bundle = joblib.load(MODEL_PATH)
        _earthquake_model = bundle["model"]
        _earthquake_scaler = bundle["scaler"]
        _earthquake_steps = bundle.get("sequence_steps", SEQUENCE_STEPS)
        return True
    except Exception as e:
        print("Earthquake model load failed:", e)
        return False


def get_place_name(lat, lon):
    try:
        url = "https://us1.locationiq.com/v1/reverse.php"
        params = {"key": LOCATIONIQ_KEY, "lat": lat, "lon": lon, "format": "json"}
        r = requests.get(url, params=params, timeout=5)
        r.raise_for_status()
        place = r.json()
        display_name = (
            place.get("address", {}).get("city")
            or place.get("address", {}).get("town")
            or place.get("address", {}).get("village")
            or place.get("address", {}).get("state")
            or f"{lat:.4f}, {lon:.4f}"
        )
        return display_name
    except Exception:
        return f"{lat:.4f}, {lon:.4f}"


def fetch_live_earthquake(lat, lon, radius_km, min_mag, days_back):
    """Fetch earthquake events from USGS for the given location and time window."""
    now_utc = datetime.now(timezone.utc)
    starttime = (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%d")
    endtime = now_utc.strftime("%Y-%m-%d")
    url = (
        "https://earthquake.usgs.gov/fdsnws/event/1/query"
        "?format=csv"
        f"&latitude={lat}"
        f"&longitude={lon}"
        f"&maxradiuskm={radius_km}"
        f"&starttime={starttime}"
        f"&endtime={endtime}"
        f"&minmagnitude={min_mag}"
        "&orderby=time"
    )
    try:
        df = pd.read_csv(url)
        return df
    except Exception as e:
        raise ValueError(f"USGS request failed: {e}")


def compute_risk_from_events(df):
    """
    Rule-based risk: 0 = LOW (green), 1 = MEDIUM (yellow), 2 = HIGH (red).
    Used when the trained model is not loaded.
    """
    if df is None or len(df) == 0:
        return 0, 0, 0.0  # risk_class, events_count, max_mag
    required = ["latitude", "longitude", "depth", "mag"]
    for col in required:
        if col not in df.columns:
            return 0, 0, 0.0
    clean = df[required].dropna()
    if len(clean) == 0:
        return 0, 0, 0.0
    max_mag = float(clean["mag"].max())
    count = len(clean)
    if max_mag >= 6.0:
        risk = 2
    elif max_mag >= 4.0:
        risk = 1
    else:
        risk = 0
    return risk, count, round(max_mag, 2)


def predict_risk_with_model(live_df):
    """
    Use saved XGBoost model + scaler: last SEQUENCE_STEPS events flattened -> predict risk (0/1/2).
    Returns (risk_class, events_count, max_mag) or None if prediction fails.
    """
    if _earthquake_model is None or _earthquake_scaler is None:
        return None
    steps = _earthquake_steps
    for col in FEATURE_COLS:
        if col not in live_df.columns:
            return None
    processed = live_df[FEATURE_COLS].dropna()
    if len(processed) < steps:
        return None
    scaled = _earthquake_scaler.transform(processed)
    input_seq = scaled[-steps:].flatten().reshape(1, -1)
    risk_class = int(_earthquake_model.predict(input_seq)[0])
    max_mag = float(processed["mag"].max())
    return risk_class, len(processed), round(max_mag, 2)


@earthquake_bp.route("/")
def index():
    return render_template("earthquake.html")


@earthquake_bp.route("/predict", methods=["POST"])
def predict():
    try:
        data_req = request.get_json() or {}
        lat = data_req.get("lat")
        lon = data_req.get("lon")
        if lat is None or lon is None:
            return jsonify({"error": "Missing lat or lon"}), 400
        lat, lon = float(lat), float(lon)
        radius_km = int(data_req.get("radius_km", DEFAULT_RADIUS_KM))
        min_mag = float(data_req.get("min_mag", DEFAULT_MIN_MAG))
        days_back = int(data_req.get("days_back", DEFAULT_DAYS_BACK))
    except (TypeError, ValueError) as e:
        return jsonify({"error": "Invalid request: " + str(e)}), 400

    radius_km = max(10, min(500, radius_km))
    days_back = max(1, min(365, days_back))

    display_name = get_place_name(lat, lon)
    try:
        df = fetch_live_earthquake(lat, lon, radius_km, min_mag, days_back)
    except ValueError as e:
        return jsonify({"error": str(e)}), 502

    # Use trained LSTM model if loaded and we have enough events; else rule-based
    model_used = False
    if _load_earthquake_model():
        result = predict_risk_with_model(df)
        if result is not None:
            risk_class, events_count, max_mag = result
            model_used = True
    if not model_used:
        risk_class, events_count, max_mag = compute_risk_from_events(df)

    risk_label = ["LOW", "MEDIUM", "HIGH"][risk_class]
    zone_color = ["green", "yellow", "red"][risk_class]

    # If a logged-in user triggered this, the location is their preferred one,
    # and risk is MEDIUM or HIGH, send SMS alert.
    if (
        risk_class >= 1
        and session.get("user_id")
        and session.get("mobile_number")
        and _is_preferred_location(lat, lon)
    ):
        try:
            level = "HIGH" if risk_class == 2 else "MODERATE"
            send_risk_alert_sms(
                session.get("mobile_number"),
                module="earthquake",
                level=level,
                place_name=display_name,
            )
        except Exception as e:
            print("Earthquake alert SMS failed:", e)

    return jsonify({
        "place_name": display_name,
        "lat": lat,
        "lon": lon,
        "risk": risk_label,
        "risk_class": risk_class,
        "zone_color": zone_color,
        "radius_km": radius_km,
        "min_mag": min_mag,
        "days_back": days_back,
        "events_count": events_count,
        "max_mag": max_mag,
        "model_used": model_used,
    })


@earthquake_bp.route("/search")
def search():
    query = request.args.get("q")
    if not query or not query.strip():
        return jsonify([])
    try:
        url = "https://us1.locationiq.com/v1/autocomplete.php"
        params = {"key": LOCATIONIQ_KEY, "q": query.strip(), "limit": 5, "format": "json"}
        r = requests.get(url, params=params, timeout=5)
        r.raise_for_status()
        data = r.json()
        results = [
            {"name": p.get("display_name"), "lat": float(p.get("lat")), "lon": float(p.get("lon"))}
            for p in data
        ]
        return jsonify(results)
    except Exception as e:
        print("Search error:", e)
        return jsonify([])


if __name__ == "__main__":
    from flask import Flask
    _app = Flask(__name__)
    _app.register_blueprint(earthquake_bp, url_prefix="")
    _app.run(debug=True)
