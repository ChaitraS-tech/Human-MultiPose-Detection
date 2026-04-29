import os
import numpy as np
import mediapipe as mp
import cv2
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns

# -------------------------------
# 📂 Dataset Folder
# -------------------------------
DATASET = "datasets/yoga_poses/train"   # CHANGE if needed

# -------------------------------
# 🧍 Mediapipe Pose
# -------------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)
mp_draw = mp.solutions.drawing_utils

# -------------------------------
# 📌 Extract Pose Keypoints
# -------------------------------
def extract_keypoints(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    
    if not result.pose_landmarks:
        return None
    
    landmarks = result.pose_landmarks.landmark
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()

# -------------------------------
# 📥 Load Dataset
# -------------------------------
X = []
y = []

classes = os.listdir(DATASET)
label_map = {cls: idx for idx, cls in enumerate(classes)}

print("📥 Extracting features...")

for cls in classes:
    folder = os.path.join(DATASET, cls)
    for img_name in os.listdir(folder):
        if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(folder, img_name)
            keypoints = extract_keypoints(img_path)
            if keypoints is not None:
                X.append(keypoints)
                y.append(label_map[cls])

X = np.array(X)
y = np.array(y)

print("✅ Feature Extraction Complete!")
print("Total Samples:", len(X))

# -------------------------------
# ✂ Split Data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 🎯 Train Random Forest
# -------------------------------
print("\n🌳 Training Random Forest...")
rf = RandomForestClassifier(n_estimators=200)
rf.fit(X_train, y_train)

# Save the model
joblib.dump(rf, "models/rf_model.pkl")
print("💾 Saved as models/rf_model.pkl")

# -------------------------------
# 🔍 Predictions
# -------------------------------
y_pred = rf.predict(X_test)

# -------------------------------
# 📊 Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, cmap="Greens", fmt="d",
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("models/rf_confusion_matrix.png")
plt.show()

print("📸 Saved confusion matrix as: models/rf_confusion_matrix.png")

# -------------------------------
# 📢 Classification Report
# -------------------------------
print("\n📢 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=classes))
