
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from anomaly_detection import detector, FEATURE_COLUMNS


# --------------------------------------------------
# 1. CREATE INDEPENDENT TRAINING AND TEST DATASETS
# --------------------------------------------------

X_train = detector.generate_normal_activity(
    samples=1500,
    random_state=42
)[FEATURE_COLUMNS]

X_normal = detector.generate_normal_activity(
    samples=200,
    random_state=2026
)[FEATURE_COLUMNS]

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

X_anomaly = pd.DataFrame(
    anomaly_data,
    columns=FEATURE_COLUMNS
)

X_test = pd.concat(
    [X_normal, X_anomaly],
    ignore_index=True
)

# 0 = Normal, 1 = Anomaly
y_test = np.array([0] * 200 + [1] * 50)


# --------------------------------------------------
# 2. DEFINE MODELS
# --------------------------------------------------

models = {
    "Isolation Forest": IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=42
    ),

    "Local Outlier Factor": make_pipeline(
        StandardScaler(),
        LocalOutlierFactor(
            n_neighbors=20,
            contamination=0.05,
            novelty=True
        )
    ),

    "One-Class SVM": make_pipeline(
        StandardScaler(),
        OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05
        )
    )
}


# --------------------------------------------------
# 3. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

confusion_matrices = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train)

    raw_predictions = model.predict(X_test)

    # -1 = Anomaly, 1 = Normal
    predictions = np.where(
        raw_predictions == -1,
        1,
        0
    )

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    confusion_matrices[name] = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# --------------------------------------------------
# 4. SAVE RESULTS TO CSV
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 5. GENERATE COMPARISON CHART
# --------------------------------------------------

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

ax = results_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1.05)
)

ax.set_title("HealthSecure: Anomaly Detection Model Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Machine Learning Model")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "model_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. SAVE CONFUSION MATRICES
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(13, 4)
)

for ax, (name, matrix) in zip(
    axes,
    confusion_matrices.items()
):

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Anomaly"])
    ax.set_yticklabels(["Normal", "Anomaly"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center"
            )

fig.colorbar(image, ax=axes, shrink=0.8)
plt.tight_layout()

plt.savefig(
    "model_confusion_matrices.png",
    dpi=300
)

plt.close()

print("\nFiles generated successfully:")
print("1. model_comparison.csv")
print("2. model_comparison.png")
print("3. model_confusion_matrices.png")
