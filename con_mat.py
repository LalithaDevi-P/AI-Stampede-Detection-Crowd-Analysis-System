import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("[+] Loading models and data...")
# 1. Load your saved tools
model = joblib.load("models/production_svm_model.pkl")
scaler = joblib.load("models/production_scaler.pkl")
encoder = joblib.load("models/final_label_encoder.pkl")

# 2. Load your fused dataset
df = pd.read_csv("features/training_dataset_fused.csv") 

# 🚀 THE FIX: df.iloc[:, 1:-1] 
# This skips Column 0 (the text filenames) and stops before the last column (the labels).
# It grabs exactly your numerical physics features!
X_raw = df.iloc[:, 1:-1].values 
y_true_text = df.iloc[:, -1].values 

# 3. Scale the features exactly like the web server does
X_scaled = scaler.transform(X_raw)

# 4. Predict
print("[+] Generating predictions...")
y_pred_encoded = model.predict(X_scaled)
y_pred_text = encoder.inverse_transform(y_pred_encoded)

# 5. Classification Report & Confusion Matrix
print("\n--- Classification Report ---")
print(classification_report(y_true_text, y_pred_text))

print("[+] Plotting Confusion Matrix...")
# Get the unique labels automatically from your data
labels = sorted(list(set(y_true_text)))
cm = confusion_matrix(y_true_text, y_pred_text, labels=labels)

# Draw the chart
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Stampede AI - Confusion Matrix")
plt.ylabel("Actual Risk Level")
plt.xlabel("AI Predicted Risk Level")
plt.tight_layout()
plt.show()