from flask import Flask, render_template, jsonify
from dotenv import load_dotenv
import os
import secrets

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv('SECRET_KEY', secrets.token_hex(32))

from flood import flood_bp
from drought import drought_bp
from earth_quake import earthquake_bp
from auth import auth_bp

app.register_blueprint(flood_bp, url_prefix="/flood")
app.register_blueprint(drought_bp, url_prefix="/drought")
app.register_blueprint(earthquake_bp, url_prefix="/earthquake")
app.register_blueprint(auth_bp)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/visualizations")
def visualizations():
    return render_template("visualizations.html")


@app.route("/api/global_alert")
def global_alert():
    msg = (os.getenv("GLOBAL_ALERT_MESSAGE") or "").strip()
    if not msg:
        return jsonify({"message": ""})
    level = (os.getenv("GLOBAL_ALERT_LEVEL") or "danger").strip().lower()
    alert_id = (os.getenv("GLOBAL_ALERT_ID") or msg).strip()
    return jsonify({"id": alert_id, "message": msg, "level": level})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG", "0") == "1")
