import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

print("=" * 70)
print("RETRAINING MODEL WITH CORRECT 21 FEATURES")
print("=" * 70)

# Load dataset (21 features only)
print("\n📊 Loading dataset with 21 features...")
CSV_PATH = "features/training_dataset.csv"

df = pd.read_csv(CSV_PATH)

# Select only the 21 correct features
correct_features = [
    "SampledFrames",
    "FramePairs",
    "AvgOccupancy",
    "MaxOccupancy",
    "HighDensityZones",
    "MaxZoneDensity",
    "ZoneDensityVariance",
    "MildSurge",
    "ModerateSurge",
    "SevereSurge",
    "OpposingEvents",
    "AvgOpposingAngle",
    "MovementEntropy",
    "DirectionalConsistency",
    "ModerateTurbulence",
    "HighTurbulence",
    "AvgVariance",
    "MovementPersistence",
    "TurbulenceAcceleration",
]

X = df[correct_features]
y = df["Label"]

print(f"✅ Loaded {len(df)} videos with {len(correct_features)} features")
print(f"\nFeatures:")
for i, f in enumerate(correct_features, 1):
    print(f"   {i:2d}. {f}")

print(f"\n📊 Class distribution:")
print(y.value_counts())

# Normalize features
print("\n🔄 Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

joblib.dump(scaler, "models/feature_scaler.pkl")
print("✅ Feature scaler saved")

# Encode labels
print("\n🏷️ Encoding labels...")
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Class Mapping:")
for i, label in enumerate(encoder.classes_):
    count = sum(y == label)
    print(f"   {label}: {count} videos → {i}")

# Hyperparameter search
print("\n🔍 Searching for optimal hyperparameters...")

param_grid = {
    "n_estimators": [150, 200, 250],
    "max_depth": [4, 5, 6],
    "min_samples_leaf": [2, 3, 4],
    "max_features": ["sqrt"],
}

base_model = ExtraTreesClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

print("Grid searching...")
grid.fit(X_scaled, y_encoded)

best_model = grid.best_estimator_

print(f"\n✅ Best Parameters:")
for key, val in grid.best_params_.items():
    print(f"   {key}: {val}")
print(f"   Best CV Score: {grid.best_score_:.4f}")

# Cross-validation
print("\n📈 Evaluating on 5-fold Cross-Validation...")

predictions = cross_val_predict(best_model, X_scaled, y_encoded, cv=cv)

accuracy = accuracy_score(y_encoded, predictions)
macro_f1 = f1_score(y_encoded, predictions, average="macro", zero_division=0)
weighted_f1 = f1_score(y_encoded, predictions, average="weighted", zero_division=0)

print(f"\n📊 Results:")
print(f"   Accuracy: {accuracy*100:.2f}%")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"   Weighted F1: {weighted_f1:.4f}")

print(f"\n📋 Classification Report:")
print(classification_report(y_encoded, predictions, target_names=encoder.classes_, zero_division=0))

# Confusion matrix
cm = confusion_matrix(y_encoded, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
disp.plot()
plt.title("21 Features - Optimized Class Weights")
plt.tight_layout()
plt.savefig("output/confusion_matrix_21features.png", dpi=100)
plt.close()
print("✅ Confusion matrix saved to output/confusion_matrix_21features.png")

# Save model
print("\n💾 Saving model...")
joblib.dump(best_model, "models/final_stampede_model.pkl")
joblib.dump(encoder, "models/final_label_encoder.pkl")

with open("models/feature_columns.txt", "w") as f:
    for col in correct_features:
        f.write(col + "\n")

print("✅ Model saved to models/final_stampede_model.pkl")
print("✅ Encoder saved to models/final_label_encoder.pkl")
print(f"✅ Feature columns saved ({len(correct_features)} features)")

# Summary
print("\n" + "=" * 70)
print("RETRAINING COMPLETE!")
print("=" * 70)
print(f"\n✨ Model Performance:")
print(f"   Accuracy: {accuracy*100:.2f}%")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"\n✅ Ready to use! Run: python predict_video.py")
print("=" * 70)