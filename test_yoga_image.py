import cv2
import numpy as np
import tensorflow as tf
import json
import os

# =============== 🧘 Load Model & Labels ===============
print("📦 Loading Yoga Model...")
model = tf.keras.models.load_model("models/yoga_model.h5")

with open("models/yoga_class_indices.json", "r") as f:
    class_indices = json.load(f)
classes = {v: k for k, v in class_indices.items()}

# =============== 🖼️ Test Folder ===============
TEST_FOLDER = "test_images"

# Get all images in the folder
images = [img for img in os.listdir(TEST_FOLDER) if img.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not images:
    print("❌ No images found in test_images folder.")
    exit()

# =============== 🔍 Predict for Each Image ===============
for img_name in images:
    img_path = os.path.join(TEST_FOLDER, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f"⚠️ Skipping unreadable image: {img_name}")
        continue

    # Preprocess
    img_resized = cv2.resize(img, (128, 128)) / 255.0
    img_array = np.expand_dims(img_resized, axis=0)

    # Predict
    pred = model.predict(img_array, verbose=0)
    pose_idx = np.argmax(pred)
    pose_name = classes[pose_idx]
    confidence = np.max(pred) * 100

    print(f"🧘 Image: {img_name}")
    print(f"   ➤ Predicted Pose: {pose_name}")
    print(f"   🎯 Confidence: {confidence:.2f}%\n")

    # Display result
    display_img = cv2.putText(img.copy(), f"{pose_name} ({confidence:.1f}%)",
                              (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    cv2.imshow("Prediction", display_img)
    cv2.waitKey(1000)  # Show each image for 1 second

cv2.destroyAllWindows()
print("✅ All images tested successfully!")
