import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic_regression_model.pkl")
DATASET_DIR = os.path.join(BASE_DIR, "..", "datasets", "yoga_poses", "test")

# ----------------------------
# Load Model
# ----------------------------
print("📦 Loading Logistic Regression Model...")
model = joblib.load(MODEL_PATH)

# ----------------------------
# Load Dataset
# ----------------------------
print("📂 Loading Test Dataset...")

datagen = ImageDataGenerator(rescale=1.0/255)
test_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(128, 128),
    color_mode="rgb",
    batch_size=470,
    shuffle=False
)

X_test, y_test = next(test_gen)
class_names = list(test_gen.class_indices.keys())

# ----------------------------
# FLATTEN IMAGE FOR LOGISTIC REGRESSION
# ----------------------------
print("🔧 Flattening images for logistic regression...")
X_test_flat = X_test.reshape(len(X_test), -1)

# ----------------------------
# Predict
# ----------------------------
print("🔍 Predicting...")

if hasattr(model, "predict_proba"):
    pred_probs = model.predict_proba(X_test_flat)
    y_pred = np.argmax(pred_probs, axis=1)
else:
    y_pred = model.predict(X_test_flat)

# ----------------------------
# Results
# ----------------------------
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")

SAVE_PATH = os.path.join(BASE_DIR, "logistic_confusion_matrix.png")
plt.savefig(SAVE_PATH)
plt.close()

print(f"\n✅ Confusion Matrix Saved at: {SAVE_PATH}")
print("🎉 Evaluation Complete!")
