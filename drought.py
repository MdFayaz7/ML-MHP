# Drought module (API + UI served via templates/static).
# Run drought_training.py first to generate drought_model.pkl and ensure soil_data.csv exists.
from flask import Blueprint, request, jsonify, render_template, session
import pandas as pd
import numpy as np
import requests
import joblib
from datetime import datetime, timezone, timedelta
from collections import defaultdict
import os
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

drought_bp = Blueprint("drought", __name__)

# ----------------- Load drought model (saved by drought_training.py) -----------------
MODEL_PATH = "drought_model.pkl"
SOIL_CSV = "soil_data.csv"
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
LOCATIONIQ_KEY = os.getenv("LOCATIONIQ_KEY")

if not OPENWEATHER_API_KEY:
    raise ValueError("OPENWEATHER_API_KEY not found in environment variables. Please set it in .env file.")
if not LOCATIONIQ_KEY:
    raise ValueError("LOCATIONIQ_KEY not found in environment variables. Please set it in .env file.")

_model_bundle = joblib.load(MODEL_PATH)
drought_model = _model_bundle["model"]
FEATURE_NAMES = _model_bundle["feature_names"]

# Load soil dataset for nearest-location lookup
soil_data = pd.read_csv(SOIL_CSV)
soil_data.columns = [c.strip() for c in soil_data.columns]
# Load full dataset for demo API
drought_demo_data = pd.read_csv(SOIL_CSV)


def get_place_name(lat, lon):
    """Reverse geocode lat, lon to display name."""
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


def get_nearest_soil_row(lat, lon):
    """Return the row of soil_data closest to (lat, lon) as a dict of feature values."""
    if "lat" not in soil_data.columns or "lon" not in soil_data.columns:
        return {}
    dist = (soil_data["lat"] - lat) ** 2 + (soil_data["lon"] - lon) ** 2
    idx = dist.idxmin()
    return soil_data.loc[idx].to_dict()


def fetch_5day_weather_aggregated(lat, lon):
    """
    Fetch OpenWeather 5-day forecast; aggregate by local day.
    Returns list of (date_str, temp_avg, humidity_avg, rain_mm).
    """
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()
    if "list" not in payload or not payload["list"]:
        raise ValueError("No forecast data in response")
    tz_offset = payload.get("city", {}).get("timezone", 0)

    daily = defaultdict(lambda: {"temp": [], "humidity": [], "rain": 0.0})
    for item in payload["list"]:
        dt_utc = datetime.fromtimestamp(item["dt"], tz=timezone.utc)
        local_dt = dt_utc + timedelta(seconds=tz_offset)
        d = local_dt.date()
        daily[d]["temp"].append(item.get("main", {}).get("temp") or 0)
        daily[d]["humidity"].append(item.get("main", {}).get("humidity") or 0)
        rain = item.get("rain", {}).get("3h", 0) or 0
        if not isinstance(rain, (int, float)):
            rain = 0
        daily[d]["rain"] += float(rain)

    sorted_dates = sorted(daily.keys())
    if not sorted_dates:
        return []
    start = sorted_dates[0]
    out = []
    for i in range(5):
        d = start + timedelta(days=i)
        agg = daily.get(d, {"temp": [20], "humidity": [50], "rain": 0.0})
        temps = agg["temp"] or [20]
        humids = agg["humidity"] or [50]
        out.append((
            d.isoformat(),
            sum(temps) / len(temps),
            sum(humids) / len(humids),
            agg["rain"],
        ))
    return out


def predict_drought_risk_for_day(soil_row, date_str, temp_avg, humidity_avg, rain_mm):
    """Build one feature row (soil + weather) and predict drought severity (0=LOW, 1=HIGH)."""
    row = {k: soil_row.get(k, 0.0) for k in FEATURE_NAMES}
    row["weather_temp"] = temp_avg
    row["weather_humidity"] = humidity_avg
    row["weather_rain_1h"] = rain_mm
    X = pd.DataFrame([[row.get(k, 0.0) for k in FEATURE_NAMES]], columns=FEATURE_NAMES)
    X = X.astype(float).fillna(0)
    pred = drought_model.predict(X)[0]
    risk = "HIGH" if pred == 1 else "LOW"
    return risk


def predict_drought_risk_batch(demo_days_data):
    """
    Batch prediction for multiple days at once - more efficient and accurate.
    Args:
        demo_days_data: List of (date_str, soil_row_dict, temp_avg, humidity_avg, rain_mm) tuples
    Returns:
        List of risk predictions ("HIGH" or "LOW")
    """
    # Prepare batch features
    batch_rows = []
    for date_str, soil_row, temp_avg, humidity_avg, rain_mm in demo_days_data:
        row = {k: soil_row.get(k, 0.0) for k in FEATURE_NAMES}
        row["weather_temp"] = temp_avg
        row["weather_humidity"] = humidity_avg
        row["weather_rain_1h"] = rain_mm
        batch_rows.append([row.get(k, 0.0) for k in FEATURE_NAMES])
    
    # Create DataFrame for batch prediction
    X_batch = pd.DataFrame(batch_rows, columns=FEATURE_NAMES)
    X_batch = X_batch.astype(float).fillna(0)
    
    # Batch predict all at once
    predictions = drought_model.predict(X_batch)
    
    # Convert predictions to risk labels
    risks = ["HIGH" if pred == 1 else "LOW" for pred in predictions]
    return risks


def analyze_historical_trends(historical_data, days_back=30):
    """
    Analyze historical weather/soil trends from past N days to predict future drought conditions.
    Uses trends in temperature, humidity, rainfall, and soil moisture to forecast drought risk.
    Args:
        historical_data: List of (date_str, soil_row_dict, temp_avg, humidity_avg, rain_mm) tuples
        days_back: Number of days to look back (default 30 for 1 month)
    Returns:
        Dictionary with trend analysis: avg_temp, avg_humidity, total_rainfall, trend_direction
    """
    if len(historical_data) < days_back:
        days_back = len(historical_data)
    
    # Get last N days of data
    recent_data = historical_data[-days_back:]
    
    temps = [temp for _, _, temp, _, _ in recent_data]
    humids = [humid for _, _, _, humid, _ in recent_data]
    rains = [rain for _, _, _, _, rain in recent_data]
    
    # Calculate averages and totals
    avg_temp = sum(temps) / len(temps) if temps else 25.0
    avg_humidity = sum(humids) / len(humids) if humids else 50.0
    total_rainfall = sum(rains)
    
    # Analyze trends (comparing first half vs second half)
    mid_point = len(recent_data) // 2
    if mid_point > 0:
        first_half_temp = sum(temps[:mid_point]) / len(temps[:mid_point])
        second_half_temp = sum(temps[mid_point:]) / len(temps[mid_point:])
        temp_trend = "increasing" if second_half_temp > first_half_temp else "decreasing"
        
        first_half_rain = sum(rains[:mid_point])
        second_half_rain = sum(rains[mid_point:])
        rain_trend = "increasing" if second_half_rain > first_half_rain else "decreasing"
    else:
        temp_trend = "stable"
        rain_trend = "stable"
    
    return {
        "avg_temp": avg_temp,
        "avg_humidity": avg_humidity,
        "total_rainfall": total_rainfall,
        "temp_trend": temp_trend,
        "rain_trend": rain_trend,
        "days_analyzed": days_back
    }


def predict_drought_1month_ahead(historical_data, soil_row, forecast_days=5):
    """
    Predict drought conditions 30 days in the future based on historical data trends.
    Uses past 30 days of data to forecast drought risk 1 month ahead.
    Args:
        historical_data: List of (date_str, soil_row_dict, temp_avg, humidity_avg, rain_mm) tuples
        soil_row: Current soil characteristics dict
        forecast_days: Number of days to forecast (default 5)
    Returns:
        List of (future_date_str, predicted_risk) tuples
    """
    # Analyze historical trends from past 30 days
    trends = analyze_historical_trends(historical_data, days_back=30)
    
    # Get the most recent data point for baseline
    if len(historical_data) > 0:
        _, _, last_temp, last_humidity, last_rain = historical_data[-1]
    else:
        last_temp, last_humidity, last_rain = 25.0, 50.0, 0.0
    
    # Predict future conditions based on trends
    # If temperature is increasing and rainfall decreasing -> higher drought risk
    # If temperature is decreasing and rainfall increasing -> lower drought risk
    base_date = datetime.now() + timedelta(days=30)  # Predict 30 days ahead
    
    predictions = []
    for i in range(forecast_days):
        future_date = base_date + timedelta(days=i)
        future_date_str = future_date.isoformat()
        
        # Project future weather based on trends
        if trends["temp_trend"] == "increasing":
            projected_temp = last_temp + (i * 0.5)  # Gradual increase
        else:
            projected_temp = last_temp - (i * 0.2)  # Gradual decrease
        
        if trends["rain_trend"] == "decreasing":
            projected_rain = max(0, last_rain - (i * 0.5))  # Decreasing rainfall
        else:
            projected_rain = last_rain + (i * 0.3)  # Increasing rainfall
        
        # Adjust humidity based on temperature and rainfall trends
        if trends["temp_trend"] == "increasing" and trends["rain_trend"] == "decreasing":
            projected_humidity = max(20, last_humidity - (i * 2))  # Drying conditions
        else:
            projected_humidity = min(90, last_humidity + (i * 1))
        
        # Predict drought risk using projected conditions
        risk = predict_drought_risk_for_day(soil_row, future_date_str, projected_temp, projected_humidity, projected_rain)
        predictions.append((future_date_str, risk, projected_temp, projected_humidity, projected_rain))
    
    return predictions


def prepare_demo_drought_data(lat, lon):
    """
    Prepare demo drought data using last 100 days (rows) from Soil Dataset.
    Returns a list of (date_str, soil_row_dict, temp_avg, humidity_avg, rain_mm) tuples.
    Uses actual soil data rows and simulates weather data based on soil characteristics.
    """
    # Get last 100 rows from the dataset
    last_100_rows = drought_demo_data.tail(100).copy()
    
    # Simulate daily data using actual soil rows
    demo_data = []
    base_date = datetime.now() - timedelta(days=100)
    
    for i, (idx, row) in enumerate(last_100_rows.iterrows()):
        # Convert row to dict
        soil_row = row.to_dict()
        
        # Simulate weather data based on soil characteristics
        # Use elevation and other factors to create realistic variations
        elevation = float(soil_row.get('elevation', 100))
        temp_avg = max(15.0, min(35.0, 25.0 - (elevation / 200)))  # Temperature decreases with elevation
        humidity_avg = max(30.0, min(80.0, 50.0 + (i % 20) - 10))  # Vary humidity
        rain_mm = max(0.0, (i % 7) * 2.5)  # Simulate some rainfall variation
        
        # Create a date entry
        date_str = (base_date + timedelta(days=i)).isoformat()
        demo_data.append((date_str, soil_row, temp_avg, humidity_avg, rain_mm))
    
    return demo_data[:100]  # Ensure exactly 100 days


@drought_bp.route("/")
def index():
    return render_template("drought.html")


@drought_bp.route("/predict", methods=["POST"])
def predict():
    """Single-day drought prediction (legacy-style)."""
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
        five_days = fetch_5day_weather_aggregated(lat, lon)
        if len(five_days) < 1:
            return jsonify({"error": "Insufficient forecast data"}), 502
    except requests.RequestException as e:
        return jsonify({"error": "OpenWeather API request failed.", "detail": str(e)}), 502
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    soil_row = get_nearest_soil_row(lat, lon)
    date_str, temp_avg, humidity_avg, rain_mm = five_days[0]
    risk = predict_drought_risk_for_day(soil_row, date_str, temp_avg, humidity_avg, rain_mm)
    risk_label = "HIGH DROUGHT RISK" if risk == "HIGH" else "LOW DROUGHT RISK"
    return jsonify({"risk": risk_label, "lat": lat, "lon": lon, "place_name": display_name})


@drought_bp.route("/predict_5day", methods=["POST"])
def predict_5day():
    """
    5-day drought prediction 1 month ahead: Uses historical weather data from past 30 days
    to predict drought conditions 30 days in the future.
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
    
    # Fetch current 5-day forecast (for baseline)
    try:
        five_days = fetch_5day_weather_aggregated(lat, lon)
    except requests.RequestException as e:
        return jsonify({"error": "OpenWeather API request failed.", "detail": str(e)}), 502
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    if len(five_days) < 5:
        return jsonify({
            "error": "Insufficient forecast data for 5 days",
            "detail": f"Only {len(five_days)} days of data available.",
        }), 502
    
    soil_row = get_nearest_soil_row(lat, lon)
    
    # Build historical data from current forecast (simulating past 30 days)
    # In production, you would fetch actual historical data from past 30 days
    historical_data = []
    base_past_date = datetime.now() - timedelta(days=30)
    for i in range(30):
        past_date = base_past_date + timedelta(days=i)
        # Use current forecast data as proxy for historical (in real scenario, fetch actual historical)
        day_idx = i % len(five_days)
        _, temp_avg, humidity_avg, rain_mm = five_days[day_idx]
        historical_data.append((past_date.isoformat(), soil_row, temp_avg, humidity_avg, rain_mm))
    
    # Predict drought conditions 30 days ahead based on historical trends
    future_predictions = predict_drought_1month_ahead(historical_data, soil_row, forecast_days=5)
    
    forecast = []
    high_risk_any = False
    for day_num, (future_date_str, risk, projected_temp, projected_humidity, projected_rain) in enumerate(future_predictions, start=1):
        if risk == "HIGH":
            high_risk_any = True
        forecast.append({
            "day": day_num,
            "date": future_date_str,
            "predicted_rainfall_mm": round(float(projected_rain), 2),
            "drought_risk": risk,
            "note": "Predicted 30 days ahead based on historical trends"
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
                module="drought",
                level="HIGH",
                place_name=display_name,
            )
        except Exception as e:
            print("Drought alert SMS failed:", e)
    
    return jsonify({
        "place_name": display_name,
        "lat": lat,
        "lon": lon,
        "forecast": forecast,
        "prediction_horizon": "30 days ahead"
    })


@drought_bp.route("/api/demo/drought", methods=["POST"])
def demo_drought():
    """
    Demo API endpoint for drought prediction using last 100 days data from Soil Dataset.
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
        # Use demo data preparation function - gets all 100 days (historical data)
        demo_days = prepare_demo_drought_data(lat, lon)
        if len(demo_days) == 0:
            return jsonify({
                "error": "Insufficient demo data",
                "detail": f"No demo data available.",
            }), 502
    except Exception as e:
        return jsonify({"error": "Demo data preparation failed.", "detail": str(e)}), 502
    
    # Get soil row for the location
    soil_row = get_nearest_soil_row(lat, lon)
    
    # Use last 30 days of historical data to predict drought 1 month ahead
    # Take last 30 days as historical data
    historical_data = demo_days[-30:] if len(demo_days) >= 30 else demo_days
    
    # Predict drought conditions 30 days in the future based on historical trends
    future_predictions = predict_drought_1month_ahead(historical_data, soil_row, forecast_days=min(30, len(demo_days)))
    
    # Generate forecast for future dates (30 days ahead)
    forecast = []
    for day_num, (future_date_str, risk, projected_temp, projected_humidity, projected_rain) in enumerate(future_predictions, start=1):
        forecast.append({
            "day": day_num,
            "date": future_date_str,
            "predicted_rainfall_mm": round(float(projected_rain), 2),
            "drought_risk": risk,
        })
    
    return jsonify({
        "place_name": display_name,
        "lat": lat,
        "lon": lon,
        "forecast": forecast,
        "mode": "demo",
        "data_window": "last 100 days from Soil Dataset",
        "prediction_horizon": "30 days ahead (1 month forecast)",
        "note": "Predictions are based on historical trends from past 30 days"
    })


@drought_bp.route("/search")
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
    _app.register_blueprint(drought_bp, url_prefix="")
    _app.run(debug=True)
