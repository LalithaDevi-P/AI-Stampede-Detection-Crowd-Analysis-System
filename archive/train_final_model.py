import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================
# LOAD DATASET
# ==========================
CSV_PATH = "features/training_dataset_normalized.csv"

df = pd.read_csv(CSV_PATH)

X = df.drop(
    columns=[
        "Video",
        "Label"
    ]
)

y = df["Label"]

# ==========================
# ENCODE LABELS
# ==========================
encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nClass Mapping:")

for i, label in enumerate(encoder.classes_):
    print(f"{label} → {i}")

# ==========================
# HYPERPARAMETER SEARCH
# ==========================
param_grid = {
    "n_estimators": [100, 200, 500],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [1, 2, 4]
}

base_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_weighted",
    n_jobs=-1
)

print("\nSearching for best parameters...")

grid.fit(
    X,
    y_encoded
)

best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

# ==========================
# CROSS VALIDATION
# ==========================
predictions = cross_val_predict(
    best_model,
    X,
    y_encoded,
    cv=cv
)

accuracy = accuracy_score(
    y_encoded,
    predictions
)

print("\nCross Validation Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_encoded,
        predictions,
        target_names=encoder.classes_
    )
)

cm = confusion_matrix(
    y_encoded,
    predictions
)

print("\nConfusion Matrix:\n")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

disp.plot()

plt.title("Final Confusion Matrix")

plt.show()

# ==========================
# FEATURE IMPORTANCE
# ==========================
best_model.fit(
    X,
    y_encoded
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")
print(importance)

plt.figure(figsize=(10, 6))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.show()

# ==========================
# SAVE MODEL
# ==========================
joblib.dump(
    best_model,
    "models/final_stampede_model.pkl"
)

joblib.dump(
    encoder,
    "models/final_label_encoder.pkl"
)

print("\nModel Saved Successfully!")

print("models/final_stampede_model.pkl")
print("models/final_label_encoder.pkl")