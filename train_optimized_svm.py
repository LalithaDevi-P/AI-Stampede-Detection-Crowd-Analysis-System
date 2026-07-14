import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

# 1. Load the fused physics dataset
DATA_PATH = "features/training_dataset_fused.csv"
print(f"[*] Loading massive dataset from {DATA_PATH}...")

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print("[-] Error: Dataset not found.")
    exit()

# 2. Separate Features and Labels dynamically (Grabs all 13 physical features)
X = df.drop(columns=["Video", "Label"]).values
y_raw = df["Label"].values

# 3. Encode Labels 
encoder = LabelEncoder()
y = encoder.fit_transform(y_raw)
print(f"[*] Detected Classes: {encoder.classes_}")

# 4. Standardize the Physics Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# 6. INJECT SMOTE: Balance the classes mathematically
print(f"[*] Original training dataset size: {len(X_train)} rows")
smote = SMOTE(random_state=42) 
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"[+] SMOTE applied! New balanced training dataset size: {len(X_train_smote)} rows")

# 7. Upgrade to Random Forest Architecture
print("[*] Training Advanced Random Forest Decision Matrix...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight='balanced', random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

# 8. Evaluate Accuracy on the real-world test data
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\n[+] NEW OPTIMIZED MODEL ACCURACY: {accuracy:.2f}%")
print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# 9. Save Production Files 
os.makedirs("models", exist_ok=True)
joblib.dump(rf_model, "models/production_svm_model.pkl")
joblib.dump(scaler, "models/production_scaler.pkl")
joblib.dump(encoder, "models/final_label_encoder.pkl")
print("[+] Production AI Brain Exported Successfully!")