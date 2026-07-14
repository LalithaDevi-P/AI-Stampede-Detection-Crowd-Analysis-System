import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

print("=" * 60)
print("IMPROVED MODEL TRAINING WITH NEW FEATURES")
print("=" * 60)

# ==========================
# LOAD DATASET
# ==========================
print("\n📊 Loading dataset with 21 new features...")
CSV_PATH = "features/training_dataset.csv"

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} videos with {len(df.columns)-2} features")

# Prepare features (all columns except Video and Label)
X = df.drop(columns=["Video", "Label"])
y = df["Label"]

print(f"\nFeatures: {list(X.columns)}")
print(f"\nClass distribution:")
print(y.value_counts())

# ==========================
# NORMALIZE FEATURES
# ==========================
print("\n🔄 Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Save scaler for future predictions
joblib.dump(scaler, "models/feature_scaler.pkl")
print("✅ Feature scaler saved to models/feature_scaler.pkl")

# ==========================
# ENCODE LABELS
# ==========================
print("\n🏷️ Encoding labels...")
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Class Mapping:")
for i, label in enumerate(encoder.classes_):
    count = sum(y == label)
    print(f"  {label}: {count} videos → encoded as {i}")

# ==========================
# IMPROVED HYPERPARAMETER SEARCH
# ==========================
print("\n🔍 Searching for optimal hyperparameters...")
print("   Goal: Reduce overfitting + improve recall on DENSE/HIGH")

# Reduced regularization to prevent overfitting
param_grid = {
    "n_estimators": [100, 150, 200],
    "max_depth": [3, 4, 5],           # Reduced from [4,6,8] to prevent overfitting
    "min_samples_leaf": [3, 5, 7],    # Increased from [1,2,4] to prevent overfitting
    "max_features": ["sqrt", "log2"],  # Limit features per split
}

base_model = ExtraTreesClassifier(
    random_state=42,
    class_weight="balanced",  # Handle class imbalance
    n_jobs=-1
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Use macro F1-score (better for multiclass imbalance)
grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",  # Macro F1 for balanced evaluation
    n_jobs=-1,
    verbose=1
)

print("Grid searching...")
grid.fit(X_scaled, y_encoded)

best_model = grid.best_estimator_

print("\n✅ Best Parameters Found:")
print(f"   n_estimators: {grid.best_params_['n_estimators']}")
print(f"   max_depth: {grid.best_params_['max_depth']}")
print(f"   min_samples_leaf: {grid.best_params_['min_samples_leaf']}")
print(f"   max_features: {grid.best_params_['max_features']}")
print(f"   Best CV Score (macro F1): {grid.best_score_:.4f}")

# ==========================
# CROSS VALIDATION EVALUATION
# ==========================
print("\n📈 Evaluating on 5-fold Cross-Validation...")

predictions = cross_val_predict(
    best_model,
    X_scaled,
    y_encoded,
    cv=cv
)

accuracy = accuracy_score(y_encoded, predictions)
macro_f1 = f1_score(y_encoded, predictions, average="macro", zero_division=0)
weighted_f1 = f1_score(y_encoded, predictions, average="weighted", zero_division=0)

print(f"\n📊 Cross-Validation Results:")
print(f"   Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   Macro F1-Score: {macro_f1:.4f}")
print(f"   Weighted F1-Score: {weighted_f1:.4f}")

print("\n📋 Classification Report:")
print(classification_report(
    y_encoded,
    predictions,
    target_names=encoder.classes_,
    zero_division=0
))

# ==========================
# CONFUSION MATRIX
# ==========================
print("\n🔀 Confusion Matrix:")
cm = confusion_matrix(y_encoded, predictions)
print(cm)

# Visualize
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
disp.plot()
plt.title("5-Fold CV - Confusion Matrix")
plt.tight_layout()
plt.savefig("output/confusion_matrix_improved.png", dpi=100)
print("   Saved to output/confusion_matrix_improved.png")
plt.close()

# ==========================
# SAVE MODEL AND ENCODER
# ==========================
print("\n💾 Saving improved model...")
joblib.dump(best_model, "models/final_stampede_model.pkl")
joblib.dump(encoder, "models/final_label_encoder.pkl")
print("✅ Model saved to models/final_stampede_model.pkl")
print("✅ Encoder saved to models/final_label_encoder.pkl")

# ==========================
# SAVE NEW FEATURE COLUMNS
# ==========================
feature_columns = list(X.columns)
with open("models/feature_columns.txt", "w") as f:
    for col in feature_columns:
        f.write(col + "\n")
print(f"✅ Feature columns saved ({len(feature_columns)} features)")

# ==========================
# SUMMARY
# ==========================
print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print(f"\n✨ Improvements:")
print(f"   • Added 6 new panic-detection features")
print(f"   • Using 21 features total (up from 11)")
print(f"   • Reduced overfitting with better regularization")
print(f"   • Using macro F1-score for fair evaluation")
print(f"   • Balanced class weights for imbalanced data")
print(f"\n📊 Result: {accuracy*100:.2f}% accuracy, {macro_f1:.4f} macro F1")
print(f"\nNext: Run predict_video.py to test the new model!")
print("=" * 60)