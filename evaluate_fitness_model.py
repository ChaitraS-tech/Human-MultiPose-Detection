import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 📦 Load Trained Random Forest Model
# ===============================
MODEL_PATH = "models/fitness_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("✅ Random Forest Model Loaded")

# ===============================
# 📂 Load Test Dataset
# ===============================
# Your dataset CSV must contain:
#    - 1 column = pose (label)
#    - 99 feature columns = feature_1 ... feature_99

TEST_CSV = "datasets/fitness_poses_csvs_out_full_list.csv"

df = pd.read_csv(TEST_CSV)

# Ensure clean data
df = df.dropna()

y_true = df["pose"]
X = df.drop(["pose", "image_name"], axis=1, errors="ignore")

print("📊 Dataset Loaded for Testing")
print("Samples:", len(X))

# ===============================
# 🔍 Predict
# ===============================
y_pred = model.predict(X)

# ===============================
# 📌 Classification Report
# ===============================
print("\n📄 Classification Report:\n")
print(classification_report(y_true, y_pred))

# ===============================
# 🎨 Confusion Matrix Plot
# ===============================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    linewidths=0.5,
    linecolor='black'
)

plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.show()
