import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "datasets/yoga_keypoints_dt.csv"   # Change if needed
MODEL_PATH = "models/svm_model.pkl"
SCALER_PATH = "models/svm_scaler.pkl"
OUTPUT_IMG = "svm_confusion_matrix.png"

print("📂 Loading keypoints dataset...")
df = pd.read_csv(DATA_PATH)

# Features and labels
X = df.drop(columns=["label"])
y = df["label"]

labels = sorted(y.unique())
label_to_idx = {label: idx for idx, label in enumerate(labels)}
y = y.map(label_to_idx)

# Load model and scaler
print("📦 Loading SVM model...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Scale features
X_scaled = scaler.transform(X)

print("🔍 Predicting...")
y_pred = model.predict(X_scaled)

# -----------------------------
# 🔢 Accuracy
# -----------------------------
accuracy = accuracy_score(y, y_pred)
print(f"🎯 SVM Model Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(OUTPUT_IMG)
plt.close()

print("✅ Evaluation complete!")
print(f"📁 Confusion matrix saved as: {OUTPUT_IMG}")
