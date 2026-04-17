"""Authentication module (signup/login/logout + preferences)."""
from flask import Blueprint, request, render_template, redirect, url_for, session, flash, jsonify
import sqlite3
import hashlib
import os
from functools import wraps
from dotenv import load_dotenv
import requests

load_dotenv()

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')

_HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("SQLITE_DB_PATH") or os.path.join(_HERE, "users.db")

def init_db():
    """Initialize (and migrate) the database schema."""
    parent = os.path.dirname(DB_PATH)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
    table_exists = cursor.fetchone() is not None

    def create_v2_table(table_name: str):
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mobile_number TEXT UNIQUE NOT NULL,
                username TEXT UNIQUE NOT NULL,
                preferred_location_name TEXT,
                preferred_lat REAL,
                preferred_lon REAL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

    if not table_exists:
        create_v2_table("users")
    else:
        cursor.execute("PRAGMA table_info(users)")
        cols = [row[1] for row in cursor.fetchall()]
        has_v2 = "preferred_lat" in cols and "preferred_lon" in cols
        if not has_v2:
            create_v2_table("users_v2")
            if "location" in cols:
                cursor.execute('''
                    INSERT INTO users_v2 (id, mobile_number, username, preferred_location_name, preferred_lat, preferred_lon, password_hash, created_at)
                    SELECT id, mobile_number, username, location, NULL, NULL, password_hash, created_at
                    FROM users
                ''')
            else:
                cursor.execute('''
                    INSERT INTO users_v2 (id, mobile_number, username, preferred_location_name, preferred_lat, preferred_lon, password_hash, created_at)
                    SELECT id, mobile_number, username, NULL, NULL, NULL, password_hash, created_at
                    FROM users
                ''')
            cursor.execute("DROP TABLE users")
            cursor.execute("ALTER TABLE users_v2 RENAME TO users")

    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, password_hash):
    return hash_password(password) == password_hash

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


LOCATIONIQ_KEY = os.getenv("LOCATIONIQ_KEY")
LOCATIONIQ_AUTOCOMPLETE_URL = "https://us1.locationiq.com/v1/autocomplete.php"


def _normalize_mobile_for_twilio(mobile_number: str) -> str:
    raw = (mobile_number or "").strip()
    if raw.startswith("+"):
        return raw
    digits = "".join([c for c in raw if c.isdigit()])
    if len(digits) == 10:
        cc = os.getenv("TWILIO_DEFAULT_COUNTRY_CODE", "+91").strip()
        if not cc.startswith("+"):
            cc = "+" + cc
        return cc + digits
    if len(digits) == 12 and digits.startswith("91"):
        return "+" + digits
    if len(digits) > 10:
        return "+" + digits
    return raw


def _send_sms(mobile_number: str, body: str):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")
    if not account_sid or not auth_token or not from_number:
        return
    try:
        from twilio.rest import Client
        client = Client(account_sid, auth_token)
        to_number = _normalize_mobile_for_twilio(mobile_number)
        msg = client.messages.create(to=to_number, from_=from_number, body=body)
        print(f"Twilio SMS request sent. To={to_number}, SID={getattr(msg, 'sid', None)}")
    except Exception as e:
        print("Twilio SMS send failed:", e)


def send_signup_sms(mobile_number: str, username: str):
    body = f"Hi {username}, your Disaster Prediction account was created successfully."
    _send_sms(mobile_number, body)


def send_risk_alert_sms(mobile_number: str, module: str, level: str, place_name: str):
    module = (module or "").lower()
    level = (level or "").upper()
    location_str = place_name or "your selected location"

    if module == "flood":
        if level == "HIGH":
            body = f"High flood risk detected for {location_str}. Stay alert and avoid low-lying areas."
        else:
            body = f"Moderate flood risk detected for {location_str}. Monitor local conditions closely."
    elif module == "drought":
        if level == "HIGH":
            body = f"High drought risk predicted for {location_str}. Use water carefully over the next month."
        else:
            body = f"Moderate drought risk predicted for {location_str}. Consider conserving water."
    elif module == "earthquake":
        if level == "HIGH":
            body = f"High earthquake risk detected near {location_str}. Review your emergency plan and stay prepared."
        else:
            body = f"Moderate earthquake risk detected near {location_str}. Be cautious and stay informed."
    else:
        body = f"{level.title()} risk detected for {location_str} in {module or 'disaster prediction'}."

    _send_sms(mobile_number, body)


@auth_bp.route("/search_location")
def search_location():
    query = request.args.get("q", "").strip()
    if not query or len(query) < 2:
        return jsonify([])
    if not LOCATIONIQ_KEY:
        return jsonify([])
    try:
        params = {"key": LOCATIONIQ_KEY, "q": query, "limit": 6, "format": "json"}
        r = requests.get(LOCATIONIQ_AUTOCOMPLETE_URL, params=params, timeout=5)
        r.raise_for_status()
        data = r.json()
        results = [{"name": p.get("display_name"), "lat": float(p.get("lat")), "lon": float(p.get("lon"))} for p in data]
        return jsonify(results)
    except Exception as e:
        print("search_location error:", e)
        return jsonify([])

@auth_bp.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        mobile_number = request.form.get('mobile_number', '').strip()
        username = request.form.get('username', '').strip()
        preferred_location_name = request.form.get('preferred_location_name', '').strip()
        preferred_lat = request.form.get('preferred_lat', '').strip()
        preferred_lon = request.form.get('preferred_lon', '').strip()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()
        
        errors = []
        if not mobile_number:
            errors.append('Mobile number is required')
        elif not mobile_number.isdigit() or len(mobile_number) < 10:
            errors.append('Please enter a valid mobile number')
        
        if not username:
            errors.append('Username is required')
        elif len(username) < 3:
            errors.append('Username must be at least 3 characters long')
        
        try:
            preferred_lat_f = float(preferred_lat)
            preferred_lon_f = float(preferred_lon)
        except (TypeError, ValueError):
            preferred_lat_f = None
            preferred_lon_f = None
        if preferred_lat_f is None or preferred_lon_f is None:
            errors.append('Preferred location is required (search or pin on the map)')
        
        if not password:
            errors.append('Password is required')
        elif len(password) < 6:
            errors.append('Password must be at least 6 characters long')
        
        if password != confirm_password:
            errors.append('Passwords do not match')
        
        if errors:
            for error in errors:
                flash(error, 'error')
            return render_template('signup.html')
        
        # Check if username or mobile already exists
        conn = get_db()
        cursor = conn.cursor()
        
        cursor.execute('SELECT id FROM users WHERE username = ? OR mobile_number = ?', 
                      (username, mobile_number))
        existing = cursor.fetchone()
        
        if existing:
            flash('Username or mobile number already exists', 'error')
            conn.close()
            return render_template('signup.html')
        
        # Create new user
        password_hash = hash_password(password)
        if not preferred_location_name:
            preferred_location_name = f"{preferred_lat_f:.4f}, {preferred_lon_f:.4f}"
        try:
            cursor.execute('''
                INSERT INTO users (mobile_number, username, preferred_location_name, preferred_lat, preferred_lon, password_hash)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (mobile_number, username, preferred_location_name, preferred_lat_f, preferred_lon_f, password_hash))
            conn.commit()
            conn.close()
            send_signup_sms(mobile_number, username)
            flash('Account created successfully! Please login.', 'success')
            return redirect(url_for('auth.login'))
        except sqlite3.IntegrityError:
            flash('Username or mobile number already exists', 'error')
            conn.close()
            return render_template('signup.html')
    
    return render_template('signup.html')

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """Handle user login."""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not username or not password:
            flash('Please enter both username and password', 'error')
            return render_template('login.html')
        
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, username, mobile_number, preferred_location_name, preferred_lat, preferred_lon, password_hash
            FROM users WHERE username = ?
        ''', (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and verify_password(password, user['password_hash']):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['mobile_number'] = user['mobile_number']
            session['preferred_location_name'] = user['preferred_location_name']
            session['preferred_lat'] = user['preferred_lat']
            session['preferred_lon'] = user['preferred_lon']
            flash(f'Welcome back, {user["username"]}!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password', 'error')
            return render_template('login.html')
    
    return render_template('login.html')

@auth_bp.route('/logout')
def logout():
    """Handle user logout."""
    session.clear()
    flash('You have been logged out successfully', 'success')
    return redirect(url_for('home'))

def login_required(f):
    """Decorator to require login for a route."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    return decorated_function

def get_current_user():
    """Get current logged-in user info from session."""
    if 'user_id' in session:
        return {
            'id': session.get('user_id'),
            'username': session.get('username'),
            'mobile_number': session.get('mobile_number'),
            'preferred_location_name': session.get('preferred_location_name'),
            'preferred_lat': session.get('preferred_lat'),
            'preferred_lon': session.get('preferred_lon'),
        }
    return None


@auth_bp.route("/preferences", methods=["GET", "POST"])
@login_required
def preferences():
    """
    Edit preferred location (logged-in users only).
    """
    if request.method == "POST":
        preferred_location_name = request.form.get("preferred_location_name", "").strip()
        preferred_lat = request.form.get("preferred_lat", "").strip()
        preferred_lon = request.form.get("preferred_lon", "").strip()

        try:
            preferred_lat_f = float(preferred_lat)
            preferred_lon_f = float(preferred_lon)
        except (TypeError, ValueError):
            flash("Please select a valid preferred location (search or pin on the map).", "error")
            return render_template("preferences.html", user=get_current_user())

        if not preferred_location_name:
            preferred_location_name = f"{preferred_lat_f:.4f}, {preferred_lon_f:.4f}"

        conn = get_db()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE users SET preferred_location_name=?, preferred_lat=?, preferred_lon=? WHERE id=?",
            (preferred_location_name, preferred_lat_f, preferred_lon_f, session.get("user_id")),
        )
        conn.commit()
        conn.close()

        session["preferred_location_name"] = preferred_location_name
        session["preferred_lat"] = preferred_lat_f
        session["preferred_lon"] = preferred_lon_f
        flash("Preferred location updated.", "success")
        return redirect(url_for("auth.preferences"))

    return render_template("preferences.html", user=get_current_user())

# Initialize database when module is imported
init_db()
