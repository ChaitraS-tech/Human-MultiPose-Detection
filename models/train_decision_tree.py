import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# -------------------------
# Paths
# -------------------------
DATASET_PATH = "datasets/yoga_poses/train"
MODEL_SAVE_PATH = "models/decision_tree_model.pkl"
CSV_SAVE_PATH = "datasets/yoga_keypoints_dt.csv"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

# -------------------------
# Extract keypoints
# -------------------------
def extract_keypoints(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        return None

    keypoints = []
    for lm in results.pose_landmarks.landmark:
        keypoints.extend([lm.x, lm.y, lm.z])

    return keypoints


print("📂 Extracting pose keypoints from yoga dataset...")

data = []
labels = []
classes = os.listdir(DATASET_PATH)

for cls in classes:
    cls_path = os.path.join(DATASET_PATH, cls)

    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)

        kp = extract_keypoints(img_path)
        if kp:
            data.append(kp)
            labels.append(cls)

df = pd.DataFrame(data)
df["label"] = labels

df.to_csv(CSV_SAVE_PATH, index=False)
print(f"💾 Keypoints CSV saved: {CSV_SAVE_PATH}")

# -------------------------
# Train Decision Tree
# -------------------------
print("🌳 Training Decision Tree model...")

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=15)
model.fit(X_train, y_train)

joblib.dump(model, MODEL_SAVE_PATH)
print(f"✅ Model saved: {MODEL_SAVE_PATH}")

# -------------------------
# Accuracy
# -------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Decision Tree Accuracy: {acc * 100:.2f}%")
