import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
import os

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "datasets/yoga_keypoints_dt.csv"    # Change if your file name differs
MODEL_PATH = "models/svm_model.pkl"
SCALER_PATH = "models/svm_scaler.pkl"

print("📂 Loading keypoints dataset...")
df = pd.read_csv(DATA_PATH)

# Split into features & labels
X = df.drop(columns=["label"])
y = df["label"]

# Encode labels as numbers
labels = sorted(y.unique())
label_to_idx = {label: idx for idx, label in enumerate(labels)}
y = y.map(label_to_idx)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization needed for SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print("⚙️ Training SVM model...")
svm = SVC(kernel='rbf', probability=True)
svm.fit(X_train_scaled, y_train)

# Save model & scaler
joblib.dump(svm, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ SVM training complete!")
print(f"📁 Model saved: {MODEL_PATH}")
print(f"📁 Scaler saved: {SCALER_PATH}")
