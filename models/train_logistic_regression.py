import os
import json
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# FIX FOR DAMAGED IMAGES
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------
# Paths
# -----------------------------datasets/yoga_poses/train
DATA_PATH = ""
MODEL_PATH = "models/logistic_regression_model.pkl"
SCALER_PATH = "models/logistic_scaler.pkl"
CLASS_INDEX_PATH = "models/yoga_class_indices.json"

print("📂 Loading dataset...")

# -----------------------------
# Load Images using Keras
# -----------------------------
datagen = ImageDataGenerator(rescale=1.0/255)

train_gen = datagen.flow_from_directory(
    DATA_PATH,
    target_size=(128, 128),
    batch_size=1081,   # load all images at once
    class_mode="categorical",
    shuffle=False
)

# Save class labels
with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(train_gen.class_indices, f)

print("✅ Classes:", train_gen.class_indices)

# Load all images
X_batch, y_batch = next(train_gen)

X = X_batch.reshape(X_batch.shape[0], -1)   # flatten
y = np.argmax(y_batch, axis=1)

# -----------------------------
# Scale Inputs
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Train Logistic Regression
# -----------------------------
print("🧠 Training Logistic Regression...")

model = LogisticRegression(max_iter=2000)
model.fit(X_scaled, y)

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ Saved:", MODEL_PATH)
print("✅ Saved:", SCALER_PATH)

print("🎉 Training complete!")
