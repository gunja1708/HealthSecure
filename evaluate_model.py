
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from anomaly_detection import detector, FEATURE_COLUMNS


# 1. Generate normal test samples
normal_data = detector.generate_normal_activity(
    samples=200,
    random_state=2026
)
normal_data = normal_data[FEATURE_COLUMNS]
normal_labels = np.zeros(len(normal_data), dtype=int)


# 2. Generate deliberately suspicious synthetic samples
rng = np.random.default_rng(100)

anomaly_data = []

for _ in range(50):
    hour = rng.choice([0, 1, 2, 3, 4])

    angle = 2 * np.pi * hour / 24

    anomaly_data.append({
        "events_10m": rng.integers(25, 60),
        "unique_patients_10m": rng.integers(15, 40),
        "patient_views_10m": rng.integers(20, 50),
        "patient_adds_10m": rng.integers(5, 15),
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
        "role_code": rng.choice([0, 1, 2])
    })

anomaly_data = pd.DataFrame(
    anomaly_data,
    columns=FEATURE_COLUMNS
)

anomaly_labels = np.ones(len(anomaly_data), dtype=int)


# 3. Combine test datasets
X_test = pd.concat(
    [normal_data, anomaly_data],
    ignore_index=True
)

y_test = np.concatenate([
    normal_labels,
    anomaly_labels
])


# 4. Predict using Isolation Forest
predictions = detector.model.predict(X_test)

# Isolation Forest: -1 = anomaly, 1 = normal
y_pred = np.where(predictions == -1, 1, 0)


# 5. Calculate evaluation metrics
print("\n========== HEALTHSECURE ML EVALUATION ==========")

print("\nAccuracy:",
      round(accuracy_score(y_test, y_pred), 4))

print("Precision:",
      round(precision_score(y_test, y_pred, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, y_pred, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, y_pred, zero_division=0), 4))


# 6. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

print("\nRows = Actual [Normal, Anomaly]")
print("Columns = Predicted [Normal, Anomaly]")


# 7. Detailed report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )
)

print("\n========== EVALUATION COMPLETE ==========")

# 8. Save confusion matrix visualization

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Normal", "Anomaly"],
    cmap="Blues",
    ax=ax
)

ax.set_title("HealthSecure - Isolation Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

print("\nConfusion matrix saved as confusion_matrix.png")


# 9. Save evaluation metrics

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_pred, zero_division=0
    )
}

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

metrics_df.to_csv("evaluation_results.csv", index=False)

print("Evaluation metrics saved as evaluation_results.csv")

