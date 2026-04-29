import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "datasets/yoga_keypoints_dt.csv"
MODEL_PATH = "models/knn_model.pkl"
SCALER_PATH = "models/knn_scaler.pkl"

print("📂 Loading keypoints dataset...")
df = pd.read_csv(DATA_PATH)

# Features and Labels
X = df.drop(columns=["label"])
y = df["label"]

# Encode labels manually
labels = sorted(y.unique())
label_to_idx = {label: idx for idx, label in enumerate(labels)}
y = y.map(label_to_idx)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Train KNN Model
# -----------------------------
print("🤖 Training KNN Model...")

model = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
model.fit(X_scaled, y)

# Save the model + scaler
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ KNN Training Complete!")
print(f"📁 Model saved at: {MODEL_PATH}")
print(f"📁 Scaler saved at: {SCALER_PATH}")
