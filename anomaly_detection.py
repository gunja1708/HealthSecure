
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = [
    "events_10m",
    "unique_patients_10m",
    "patient_views_10m",
    "patient_adds_10m",
    "hour_sin",
    "hour_cos",
    "role_code"
]


ROLE_CODES = {
    "doctor": 0,
    "nurse": 1,
    "admin": 2
}


class ActivityAnomalyDetector:

    def __init__(self):
        self.model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=42
        )

        training_data = self.generate_normal_activity()
        self.model.fit(training_data[FEATURE_COLUMNS])

    def generate_normal_activity(self, samples=1500, random_state=42):
        """
        Generate synthetic normal activity profiles.
        These are simulated examples, not real hospital data.
        """

        rng = np.random.default_rng(random_state)
        data = []

        for _ in range(samples):
            role = rng.choice([0, 1, 2], p=[0.5, 0.35, 0.15])

            if role == 0:  # Doctor
                events = rng.poisson(4) + 1
                add_probability = 0.12
            elif role == 1:  # Nurse
                events = rng.poisson(3) + 1
                add_probability = 0.01
            else:  # Admin
                events = rng.poisson(2) + 1
                add_probability = 0.02

            events = min(events, 20)

            views = rng.binomial(events, 0.65)
            adds = rng.binomial(events, add_probability)

            unique_patients = min(
                views,
                rng.poisson(2) + 1
            )

            hour = rng.choice(
                np.arange(24),
                p=np.array([
                    0.005, 0.002, 0.002, 0.002,
                    0.003, 0.005, 0.015, 0.04,
                    0.08, 0.10, 0.10, 0.10,
                    0.09, 0.08, 0.08, 0.07,
                    0.06, 0.05, 0.04, 0.03,
                    0.02, 0.01, 0.008, 0.008
                ])
            )

            angle = 2 * np.pi * hour / 24

            data.append({
                "events_10m": events,
                "unique_patients_10m": unique_patients,
                "patient_views_10m": views,
                "patient_adds_10m": adds,
                "hour_sin": np.sin(angle),
                "hour_cos": np.cos(angle),
                "role_code": role
            })

        return pd.DataFrame(data)

    def extract_features(self, logs, role, current_hour=None):
        """
        Convert recent audit events into ML features.
        """

        if current_hour is None:
            from datetime import datetime, timezone
            current_hour = datetime.now(timezone.utc).hour

        views = [
            log for log in logs
            if log.action == "VIEW_PATIENT"
        ]

        adds = [
            log for log in logs
            if log.action == "ADD_PATIENT"
        ]

        unique_patients = len({
            log.patient_id
            for log in views
            if log.patient_id is not None
        })

        angle = 2 * np.pi * current_hour / 24

        features = {
            "events_10m": len(logs),
            "unique_patients_10m": unique_patients,
            "patient_views_10m": len(views),
            "patient_adds_10m": len(adds),
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "role_code": ROLE_CODES.get(role, 2)
        }

        return pd.DataFrame(
            [features],
            columns=FEATURE_COLUMNS
        )

    def predict(self, logs, role):
        """
        Predict whether recent user activity is anomalous.
        """

        features = self.extract_features(logs, role)

        prediction = self.model.predict(features)[0]
        anomaly_score = -self.model.decision_function(features)[0]

        return {
            "is_anomaly": bool(prediction == -1),
            "prediction": (
                "Anomaly" if prediction == -1 else "Normal"
            ),
            "anomaly_score": round(float(anomaly_score), 4),
            "features": features.iloc[0].to_dict()
        }


# Create one reusable detector instance.
detector = ActivityAnomalyDetector()
