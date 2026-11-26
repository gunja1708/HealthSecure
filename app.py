
import os
import json
import hashlib
import hmac
from datetime import datetime, timezone, timedelta
from anomaly_detection import detector
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, abort
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)
from flask_wtf.csrf import CSRFProtect
from cryptography.fernet import Fernet, InvalidToken
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv


# -------------------- CONFIGURATION --------------------

load_dotenv()

app = Flask(__name__)

app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///healthsecure.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

if not app.config["SECRET_KEY"]:
    raise RuntimeError("SECRET_KEY is missing. Add it to your .env file.")

fernet_key = os.getenv("FERNET_KEY")

if not fernet_key:
    raise RuntimeError("FERNET_KEY is missing. Add it to your .env file.")

cipher = Fernet(fernet_key.encode())

db = SQLAlchemy(app)
csrf = CSRFProtect(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"


# -------------------- DATABASE MODELS --------------------

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    encrypted_data = db.Column(db.Text, nullable=False)
    integrity_hash = db.Column(db.String(64), nullable=False)
    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


class AuditLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=True)
    username = db.Column(db.String(80), nullable=False)
    action = db.Column(db.String(100), nullable=False)
    patient_id = db.Column(db.Integer, nullable=True)
    timestamp = db.Column(db.String(40), nullable=False)
    previous_hash = db.Column(db.String(64), nullable=False)
    event_hash = db.Column(db.String(64), nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# -------------------- ROLE-BASED ACCESS CONTROL --------------------

def roles_required(*allowed_roles):
    def decorator(function):
        @wraps(function)
        @login_required
        def wrapper(*args, **kwargs):
            if current_user.role not in allowed_roles:
                abort(403)
            return function(*args, **kwargs)
        return wrapper
    return decorator


# -------------------- ENCRYPTION AND INTEGRITY --------------------

def encrypt_patient_data(patient_data):
    """
    Convert patient information to JSON and encrypt it.
    Store a SHA-256 digest of the encrypted data for
    integrity checking.
    """
    json_data = json.dumps(patient_data)
    encrypted = cipher.encrypt(json_data.encode()).decode()

    digest = hashlib.sha256(encrypted.encode()).hexdigest()

    return encrypted, digest


def decrypt_patient_data(patient):
    """
    Verify the stored encrypted data before decrypting it.
    """
    actual_digest = hashlib.sha256(
        patient.encrypted_data.encode()
    ).hexdigest()

    if not hmac.compare_digest(
        actual_digest, patient.integrity_hash
    ):
        raise ValueError("Patient record integrity check failed.")

    decrypted = cipher.decrypt(
        patient.encrypted_data.encode()
    )

    return json.loads(decrypted.decode())


# -------------------- AUDIT LOGGING --------------------

AUDIT_KEY = os.getenv("AUDIT_KEY")

if not AUDIT_KEY:
    raise RuntimeError("AUDIT_KEY is missing. Add it to your .env file.")


def calculate_audit_hash(event_data):
    """Calculate an HMAC-SHA256 hash for an audit event."""

    canonical_data = json.dumps(
        event_data,
        sort_keys=True,
        separators=(",", ":")
    ).encode()

    return hmac.new(
        AUDIT_KEY.encode(),
        canonical_data,
        hashlib.sha256
    ).hexdigest()


def record_audit(action, patient_id=None):
    """Append an event to the tamper-evident audit chain."""

    if current_user.is_authenticated:
        user_id = current_user.id
        username = current_user.username
    else:
        user_id = None
        username = "anonymous"

    previous = AuditLog.query.order_by(
        AuditLog.id.desc()
    ).first()

    previous_hash = previous.event_hash if previous else "0" * 64

    timestamp = datetime.now(timezone.utc).isoformat()

    event_data = {
        "user_id": user_id,
        "username": username,
        "action": action,
        "patient_id": patient_id,
        "timestamp": timestamp,
        "previous_hash": previous_hash
    }

    event_hash = calculate_audit_hash(event_data)

    log = AuditLog(
        user_id=user_id,
        username=username,
        action=action,
        patient_id=patient_id,
        timestamp=timestamp,
        previous_hash=previous_hash,
        event_hash=event_hash
    )

    db.session.add(log)
    db.session.commit()


def verify_audit_chain():
    """Verify the complete audit chain."""

    logs = AuditLog.query.order_by(AuditLog.id.asc()).all()

    expected_previous = "0" * 64

    for log in logs:
        if log.previous_hash != expected_previous:
            return False

        event_data = {
            "user_id": log.user_id,
            "username": log.username,
            "action": log.action,
            "patient_id": log.patient_id,
            "timestamp": log.timestamp,
            "previous_hash": log.previous_hash
        }

        expected_hash = calculate_audit_hash(event_data)

        if not hmac.compare_digest(expected_hash, log.event_hash):
            return False

        expected_previous = log.event_hash

    return True



# -------------------- DATABASE INITIALIZATION --------------------

def initialize_database():
    with app.app_context():
        db.create_all()

        # Create demo users only if the database has no users.
        if User.query.count() == 0:
            demo_users = [
                ("doctor1", "Doctor@123", "doctor"),
                ("nurse1", "Nurse@123", "nurse"),
                ("admin1", "Admin@123", "admin")
            ]

            for username, password, role in demo_users:
                user = User(username=username, role=role)
                user.set_password(password)
                db.session.add(user)

            db.session.commit()

        # Insert synthetic patient records for demonstration.
        if Patient.query.count() == 0:
            demo_patients = [
                {
                    "name": "Aarav Sharma",
                    "age": 35,
                    "condition": "Hypertension",
                    "doctor": "Dr. Mehta"
                },
                {
                    "name": "Meera Singh",
                    "age": 28,
                    "condition": "Diabetes",
                    "doctor": "Dr. Rao"
                },
                {
                    "name": "Kabir Verma",
                    "age": 42,
                    "condition": "Asthma",
                    "doctor": "Dr. Mehta"
                }
            ]

            for data in demo_patients:
                encrypted, digest = encrypt_patient_data(data)

                patient = Patient(
                    encrypted_data=encrypted,
                    integrity_hash=digest
                )

                db.session.add(patient)

            db.session.commit()


# -------------------- AUTHENTICATION ROUTES --------------------

@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = User.query.filter_by(username=username).first()

        if user and user.check_password(password):
           login_user(user)
           record_audit("LOGIN")
           flash("Login successful.", "success")
           return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    record_audit("LOGOUT")
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# -------------------- DASHBOARD --------------------

@app.route("/dashboard")
@login_required
def dashboard():
    total_patients = Patient.query.count()

    return render_template(
        "dashboard.html",
        total_patients=total_patients
    )


# -------------------- PATIENT RECORDS --------------------

@app.route("/patients")
@roles_required("doctor", "nurse")
def patients():
    patient_records = []

    for patient in Patient.query.order_by(Patient.id).all():
        try:
            data = decrypt_patient_data(patient)
            patient_records.append({
                "id": patient.id,
                "name": data["name"],
                "condition": data["condition"]
            })
        except (ValueError, InvalidToken, KeyError):
            patient_records.append({
                "id": patient.id,
                "name": "Record unavailable",
                "condition": "Integrity or decryption error"
            })

    return render_template(
        "patients.html",
        patients=patient_records
    )


@app.route("/patients/<int:patient_id>")
@roles_required("doctor", "nurse")
def patient_detail(patient_id):
    patient = db.session.get(Patient, patient_id)

    if patient is None:
        abort(404)

    try:
        patient_data = decrypt_patient_data(patient)
    except (ValueError, InvalidToken):
        abort(409, description="Patient record integrity verification failed.")

    return render_template(
        "patient_detail.html",
        patient=patient_data
    )


@app.route("/patients/add", methods=["GET", "POST"])
@roles_required("doctor")
def add_patient():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        age_text = request.form.get("age", "").strip()
        condition = request.form.get("condition", "").strip()
        doctor = request.form.get("doctor", "").strip()

        if not all([name, age_text, condition, doctor]):
            flash("Please fill in all fields.", "danger")
            return render_template("add_patient.html")

        try:
            age = int(age_text)
            if age < 0 or age > 120:
                raise ValueError
        except ValueError:
            flash("Please enter a valid age.", "danger")
            return render_template("add_patient.html")

        patient_data = {
            "name": name,
            "age": age,
            "condition": condition,
            "doctor": doctor
        }

        encrypted, digest = encrypt_patient_data(patient_data)

        new_patient = Patient(
            encrypted_data=encrypted,
            integrity_hash=digest
        )

        db.session.add(new_patient)
        db.session.commit()
        record_audit("ADD_PATIENT", patient_id=new_patient.id)

        flash("Patient record added successfully.", "success")
        return redirect(url_for("patients"))

    return render_template("add_patient.html")

# -------------------- ADMIN AUDIT DASHBOARD --------------------

@app.route("/admin/audit-logs")
@roles_required("admin")
def audit_logs():
    logs = AuditLog.query.order_by(
        AuditLog.id.desc()
    ).limit(200).all()

    chain_valid = verify_audit_chain()

    return render_template(
        "audit_logs.html",
        logs=logs,
        chain_valid=chain_valid
    )


# -------------------- ANOMALY DETECTION DASHBOARD --------------------

@app.route("/admin/anomaly-detection")
@roles_required("admin")
def anomaly_dashboard():

    users = User.query.all()

    current_time = datetime.now(timezone.utc)
    results = []

    for user in users:

        user_logs = AuditLog.query.filter_by(
            user_id=user.id
        ).order_by(AuditLog.id.desc()).all()

        recent_logs = []

        for log in user_logs:
            try:
                log_time = datetime.fromisoformat(log.timestamp)

                if log_time.tzinfo is None:
                    log_time = log_time.replace(
                        tzinfo=timezone.utc
                    )

                if current_time - log_time <= timedelta(minutes=10):
                    recent_logs.append(log)

            except (ValueError, TypeError):
                continue

        if not recent_logs:
            continue

        prediction = detector.predict(
            recent_logs,
            user.role
        )

        results.append({
            "username": user.username,
            "role": user.role,
            "event_count": len(recent_logs),
            "prediction": prediction["prediction"],
            "is_anomaly": prediction["is_anomaly"],
            "anomaly_score": prediction["anomaly_score"]
        })

    return render_template(
        "anomaly_dashboard.html",
        results=results
    )




# -------------------- ERROR HANDLERS --------------------

@app.errorhandler(403)
def forbidden(error):
    return render_template(
        "error.html",
        code=403,
        message="You do not have permission to access this page."
    ), 403


@app.errorhandler(404)
def not_found(error):
    return render_template(
        "error.html",
        code=404,
        message="The requested page or record was not found."
    ), 404


@app.errorhandler(409)
def integrity_error(error):
    return render_template(
        "error.html",
        code=409,
        message=error.description
    ), 409


# -------------------- RUN APPLICATION --------------------

if __name__ == "__main__":
    initialize_database()
    app.run(debug=True)
