import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

print("=" * 70)
print("PHASE 4B: BETTER CLASS WEIGHTING (NO SMOTE)")
print("=" * 70)

# Load dataset (21 features, no temporal, no SMOTE)
print("\n📊 Loading dataset with 21 features (no synthetic data)...")
CSV_PATH = "features/training_dataset.csv"

df = pd.read_csv(CSV_PATH)
X = df.drop(columns=["Video", "Label"])
y = df["Label"]

print(f"Class distribution (original):")
print(y.value_counts())

# Normalize
print("\n🔄 Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Compute better class weights (weight by inverse frequency)
from sklearn.utils.class_weight import compute_class_weight
class_weights_dict = compute_class_weight('balanced', classes=np.unique(y_encoded), y=y_encoded)
class_weights = {i: w for i, w in enumerate(class_weights_dict)}

print(f"\n⚖️ Class Weights:")
for label, weight in zip(encoder.classes_, class_weights_dict):
    print(f"   {label}: {weight:.3f}")

# Grid search with better regularization
print("\n🔍 Searching for optimal hyperparameters...")

param_grid = {
    "n_estimators": [150, 200, 250],
    "max_depth": [4, 5, 6],
    "min_samples_leaf": [2, 3, 4],
    "max_features": ["sqrt"],
}

base_model = ExtraTreesClassifier(
    random_state=42,
    class_weight=class_weights_dict,  # Use computed weights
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
plt.title("Phase 4B: Optimized Class Weights (21 Features)")
plt.tight_layout()
plt.savefig("output/confusion_matrix_final.png", dpi=100)
plt.close()

# Save model
print("\n💾 Saving model...")
joblib.dump(best_model, "models/final_stampede_model.pkl")
joblib.dump(encoder, "models/final_label_encoder.pkl")
joblib.dump(scaler, "models/feature_scaler.pkl")

print("\n✅ Model saved!")
print(f"✨ Final Accuracy: {accuracy*100:.2f}%")