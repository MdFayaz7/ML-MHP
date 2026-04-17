# Flood module (API + UI served via templates/static). Can run standalone or as Blueprint.
from flask import Blueprint, request, jsonify, render_template, session
import pandas as pd
import requests
import joblib
import os
from datetime import datetime, timezone, timedelta
from collections import defaultdict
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
    # Simple proximity check (~5 km in lat/lon degrees)
    return abs(plat - lat) < 0.05 and abs(plon - lon) < 0.05

# Load environment variables
load_dotenv()

flood_bp = Blueprint("flood", __name__)

# ----------------- LOAD PRE-PROCESSED DATA -----------------
data = pd.read_csv("india_flood_dataset_processed.csv")
# Load full dataset for demo API
flood_demo_data = pd.read_csv("india flood dataset.csv")

# ----------------- LOAD TRAINED FLOOD MODEL (from flood_training.py) -----------------
model = joblib.load("xgb_flood_model.pkl")

FEATURES = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
FLOOD_RISK_THRESHOLD = 50

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
LOCATIONIQ_KEY = os.getenv("LOCATIONIQ_KEY")

if not OPENWEATHER_API_KEY:
    raise ValueError("OPENWEATHER_API_KEY not found in environment variables. Please set it in .env file.")
if not LOCATIONIQ_KEY:
    raise ValueError("LOCATIONIQ_KEY not found in environment variables. Please set it in .env file.")


def get_place_name(lat, lon):
    try:
        url = "https://us1.locationiq.com/v1/reverse.php"
        params = {"key": LOCATIONIQ_KEY, "lat": lat, "lon": lon, "format": "json"}
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        place_info = response.json()
        display_name = (
            place_info.get("address", {}).get("city")
            or place_info.get("address", {}).get("town")
            or place_info.get("address", {}).get("village")
            or place_info.get("address", {}).get("state")
            or f"{lat:.4f}, {lon:.4f}"
        )
        return display_name
    except Exception:
        return f"{lat:.4f}, {lon:.4f}"


def fetch_5day_rainfall_aggregated(lat, lon):
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()
    if "list" not in payload or not payload["list"]:
        raise ValueError("No forecast data in response")
    tz_offset = payload.get("city", {}).get("timezone", 0)
    daily_rain = defaultdict(float)
    for item in payload["list"]:
        dt_utc = datetime.fromtimestamp(item["dt"], tz=timezone.utc)
        local_dt = dt_utc + timedelta(seconds=tz_offset)
        local_date = local_dt.date()
        rain_mm = item.get("rain", {}).get("3h", 0) or 0
        if not isinstance(rain_mm, (int, float)):
            rain_mm = 0
        daily_rain[local_date] += float(rain_mm)
    sorted_dates = sorted(daily_rain.keys())
    if not sorted_dates:
        return tz_offset, []
    start = sorted_dates[0]
    five_days = []
    for i in range(5):
        d = start + timedelta(days=i)
        five_days.append((d.isoformat(), daily_rain.get(d, 0.0)))
    return tz_offset, five_days


def predict_risk_for_daily_rainfall(rainfall_mm):
    features = [0.0] * 12
    features[0] = float(rainfall_mm)
    row = pd.DataFrame([features], columns=FEATURES).astype(float)
    pred = model.predict(row)[0]
    try:
        pred_val = float(pred)
        risk = "HIGH" if pred_val >= FLOOD_RISK_THRESHOLD else "LOW"
        return risk, round(pred_val, 2)
    except (TypeError, ValueError):
        risk = "HIGH" if int(pred) == 1 else "LOW"
        return risk, int(pred)


def predict_risk_batch(rainfall_data):
    """
    Batch prediction for multiple days at once - more efficient and accurate.
    Args:
        rainfall_data: List of rainfall values (mm) for each day
    Returns:
        List of (risk, model_output) tuples
    """
    # Prepare batch features: each row has 12 monthly features, with rainfall in first position
    batch_features = []
    for rainfall_mm in rainfall_data:
        features = [0.0] * 12
        features[0] = float(rainfall_mm)
        batch_features.append(features)
    
    # Create DataFrame for batch prediction
    batch_df = pd.DataFrame(batch_features, columns=FEATURES).astype(float)
    
    # Batch predict all at once
    predictions = model.predict(batch_df)
    
    # Process predictions
    results = []
    for pred in predictions:
        try:
            pred_val = float(pred)
            risk = "HIGH" if pred_val >= FLOOD_RISK_THRESHOLD else "LOW"
            results.append((risk, round(pred_val, 2)))
        except (TypeError, ValueError):
            risk = "HIGH" if int(pred) == 1 else "LOW"
            results.append((risk, int(pred)))
    
    return results


def prepare_demo_flood_data(lat, lon):
    """
    Prepare demo flood data using last 30 days (rows) from India Flood Dataset.
    Returns a list of (date_str, rainfall_mm) tuples for the last 30 entries.
    Uses monthly values from the dataset, cycling through months to simulate daily data.
    """
    # Get last 30 rows from the dataset (representing last 30 entries)
    last_30_rows = flood_demo_data.tail(30).copy()
    
    # Create daily data by using monthly values from the dataset
    # Cycle through JAN, FEB, MAR, etc. to create variation
    demo_data = []
    base_date = datetime.now() - timedelta(days=30)
    month_cols = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
    
    for i, (idx, row) in enumerate(last_30_rows.iterrows()):
        # Use a monthly column based on position to create variation
        month_idx = i % len(month_cols)
        month_col = month_cols[month_idx]
        
        rainfall = float(row.get(month_col, 0.0))
        if pd.isna(rainfall) or rainfall < 0:
            rainfall = 0.0
        
        # Create a date entry
        date_str = (base_date + timedelta(days=i)).isoformat()
        demo_data.append((date_str, rainfall))
    
    return demo_data[:30]  # Ensure exactly 30 days


@flood_bp.route("/")
def index():
    return render_template("flood.html")


@flood_bp.route("/predict", methods=["POST"])
def predict():
    try:
        data_req = request.get_json() or {}
        lat = data_req.get("lat")
        lon = data_req.get("lon")
        if lat is None or lon is None:
            return jsonify({"error": "Missing lat or lon"}), 400
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as e:
        return jsonify({"error": "Invalid request body: " + str(e)}), 400
    display_name = get_place_name(lat, lon)
    try:
        _, five_days = fetch_5day_rainfall_aggregated(lat, lon)
        if len(five_days) < 5:
            return jsonify({"error": "Insufficient forecast data for 5 days"}), 502
    except requests.RequestException as e:
        return jsonify({"error": "OpenWeather API request failed.", "detail": str(e)}), 502
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    _, first_day_rain = five_days[0]
    risk, _ = predict_risk_for_daily_rainfall(first_day_rain)
    risk_label = "HIGH FLOOD RISK" if risk == "HIGH" else "LOW FLOOD RISK"
    return jsonify({"risk": risk_label, "lat": lat, "lon": lon, "place_name": display_name})


@flood_bp.route("/predict_5day", methods=["POST"])
def predict_5day():
    try:
        data_req = request.get_json() or {}
        lat = data_req.get("lat")
        lon = data_req.get("lon")
        if lat is None or lon is None:
            return jsonify({"error": "Missing lat or lon"}), 400
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as e:
        return jsonify({"error": "Invalid request body: " + str(e)}), 400
    display_name = get_place_name(lat, lon)
    try:
        _, five_days = fetch_5day_rainfall_aggregated(lat, lon)
    except requests.RequestException as e:
        return jsonify({"error": "OpenWeather API request failed.", "detail": str(e)}), 502
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    if len(five_days) < 5:
        return jsonify({
            "error": "Insufficient forecast data for 5 days",
            "detail": f"Only {len(five_days)} days of data available.",
        }), 502
    forecast = []
    high_risk_any = False
    for day_num, (date_str, rain_mm) in enumerate(five_days[:5], start=1):
        risk, model_output = predict_risk_for_daily_rainfall(rain_mm)
        if risk == "HIGH":
            high_risk_any = True
        forecast.append({
            "day": day_num,
            "date": date_str,
            "predicted_rainfall_mm": round(float(rain_mm), 2),
            "flood_risk": risk,
        })

    # If a logged-in user triggered this, the location is their preferred one,
    # and any day is HIGH risk, send SMS alert.
    if (
        high_risk_any
        and session.get("user_id")
        and session.get("mobile_number")
        and _is_preferred_location(lat, lon)
    ):
        try:
            send_risk_alert_sms(
                session.get("mobile_number"),
                module="flood",
                level="HIGH",
                place_name=display_name,
            )
        except Exception as e:
            print("Flood alert SMS failed:", e)

    return jsonify({"place_name": display_name, "lat": lat, "lon": lon, "forecast": forecast})


@flood_bp.route("/api/demo/flood", methods=["POST"])
def demo_flood():
    """
    Demo API endpoint for flood prediction using last 30 days data from India Flood Dataset.
    This endpoint is separate from the live API and uses historical dataset data.
    """
    try:
        data_req = request.get_json() or {}
        lat = data_req.get("lat")
        lon = data_req.get("lon")
        if lat is None or lon is None:
            return jsonify({"error": "Missing lat or lon"}), 400
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as e:
        return jsonify({"error": "Invalid request body: " + str(e)}), 400
    
    display_name = get_place_name(lat, lon)
    
    try:
        # Use demo data preparation function - gets all 30 days
        demo_days = prepare_demo_flood_data(lat, lon)
        if len(demo_days) == 0:
            return jsonify({
                "error": "Insufficient demo data",
                "detail": f"No demo data available.",
            }), 502
    except Exception as e:
        return jsonify({"error": "Demo data preparation failed.", "detail": str(e)}), 502
    
    # Extract rainfall data for batch prediction
    rainfall_values = [rain_mm for _, rain_mm in demo_days]
    
    # Batch predict all days at once for better accuracy and efficiency
    predictions = predict_risk_batch(rainfall_values)
    
    # Generate forecast for ALL days using batch predictions
    forecast = []
    for day_num, ((date_str, rain_mm), (risk, model_output)) in enumerate(zip(demo_days, predictions), start=1):
        forecast.append({
            "day": day_num,
            "date": date_str,
            "predicted_rainfall_mm": round(float(rain_mm), 2),
            "flood_risk": risk,
        })
    
    return jsonify({
        "place_name": display_name,
        "lat": lat,
        "lon": lon,
        "forecast": forecast,
        "mode": "demo",
        "data_window": "last 30 days from India Flood Dataset"
    })


@flood_bp.route("/search")
def search():
    query = request.args.get("q")
    if not query or not query.strip():
        return jsonify([])
    try:
        url = "https://us1.locationiq.com/v1/autocomplete.php"
        params = {"key": LOCATIONIQ_KEY, "q": query.strip(), "limit": 5, "format": "json"}
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        data_search = response.json()
        results = [
            {"name": p.get("display_name"), "lat": float(p.get("lat")), "lon": float(p.get("lon"))}
            for p in data_search
        ]
        return jsonify(results)
    except Exception as e:
        print("Search error:", e)
        return jsonify([])


if __name__ == "__main__":
    from flask import Flask
    _app = Flask(__name__)
    _app.register_blueprint(flood_bp, url_prefix="")
    _app.run(debug=True)
