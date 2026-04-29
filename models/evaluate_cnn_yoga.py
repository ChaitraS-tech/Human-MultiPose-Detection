import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yoga_model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "yoga_class_indices.json")
TEST_PATH = os.path.join(BASE_DIR, "..", "datasets", "yoga_poses", "test")

# ----------------------------
# Load model + class labels
# ----------------------------
print("📦 Loading CNN Model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_indices = json.load(f)

class_names = list(class_indices.keys())
print("Classes:", class_names)

# ----------------------------
# Load dataset
# ----------------------------
print("📂 Loading Test Dataset...")

datagen = ImageDataGenerator(rescale=1.0/255)

test_gen = datagen.flow_from_directory(
    TEST_PATH,
    target_size=(128, 128),
    color_mode="rgb",
    class_mode="categorical",
    batch_size=500,     # load all images at once
    shuffle=False
)

X_test, y_test = next(test_gen)
y_true = np.argmax(y_test, axis=1)

# ----------------------------
# Predict using CNN
# ----------------------------
print("🔍 Predicting…")
pred_probs = model.predict(X_test)
y_pred = np.argmax(pred_probs, axis=1)

# ----------------------------
# Classification Report
# ----------------------------
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# ----------------------------
# Confusion Matrix
# ----------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
            xticklabels=class_names, yticklabels=class_names)

plt.title("Confusion Matrix - CNN Yoga Pose Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")

SAVE_PATH = os.path.join(BASE_DIR, "cnn_confusion_matrix.png")
plt.savefig(SAVE_PATH)
plt.close()

print(f"\n✅ Confusion Matrix Saved At: {SAVE_PATH}")
print("🎉 CNN Evaluation Complete!")
