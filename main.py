import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import json
import pandas as pd
import time

# ========================
# 🎯 Load Models
# ========================
print("📦 Loading models...")
yoga_model = tf.keras.models.load_model("models/yoga_model.h5")
with open("models/yoga_class_indices.json", "r") as f:
    yoga_labels = json.load(f)
yoga_classes = {v: k for k, v in yoga_labels.items()}

with open("models/fitness_model.pkl", "rb") as f:
    fitness_model = pickle.load(f)

# ========================
# 🧍 MediaPipe Setup
# ========================
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ========================
# ⚙️ Mode Selection
# ========================
print("\nSelect Mode:")
print("1️⃣  Yoga Pose Detection")
print("2️⃣  Fitness Exercise Detection")
mode = input("Enter choice (1 or 2): ").strip()

# ========================
# 🎥 Camera Setup
# ========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not found. Please check your webcam connection.")
    exit()

prev_time = 0

# ========================
# 🧘 Yoga Mode
# ========================
if mode == "1":
    print("\n🧘 Yoga Pose Detection Mode Activated")
    print("🚀 Starting camera... Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        # Draw landmarks
        if result.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

        # Predict yoga pose
        img_resized = cv2.resize(rgb, (128, 128)) / 255.0
        img_array = np.expand_dims(img_resized, axis=0)
        pred = yoga_model.predict(img_array, verbose=0)
        pose_idx = np.argmax(pred)
        pose_name = yoga_classes[pose_idx]
        confidence = np.max(pred) * 100

        # Feedback
        if confidence > 85:
            feedback = "🔥 Excellent!"
            color = (0, 255, 0)
        elif confidence > 60:
            feedback = "💪 Good!"
            color = (0, 255, 255)
        else:
            feedback = "⚠️ Adjust Pose!"
            color = (0, 0, 255)

        # Display info
        cv2.putText(frame, f"Pose: {pose_name}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        cv2.putText(frame, f"Confidence: {confidence:.1f}%", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, feedback, (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # FPS display
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("🧘 Yoga Pose Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ========================
# 🏋️ Fitness Mode
# ========================
elif mode == "2":
    print("\n🏋️ Fitness Exercise Detection Mode Activated")
    print("🚀 Starting camera... Press 'q' to quit.\n")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            landmarks = results.pose_landmarks.landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()

            if len(keypoints) == 99:
                X = pd.DataFrame([keypoints])
                prediction = fitness_model.predict(X)[0]
                confidence = np.max(fitness_model.predict_proba(X)) * 100

                # Display prediction
                cv2.putText(frame, f"🏋️ {prediction}", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.putText(frame, f"Confidence: {confidence:.2f}%", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                # Dynamic feedback
                if confidence > 85:
                    feedback = "Excellent form!"
                    color = (0, 255, 0)
                elif confidence > 60:
                    feedback = "Good posture!"
                    color = (0, 255, 255)
                else:
                    feedback = "Adjust position!"
                    color = (0, 0, 255)

                cv2.putText(frame, feedback, (30, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("🏋️ Fitness Pose Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ========================
# 🛑 Cleanup
# ========================
cap.release()
cv2.destroyAllWindows()
print("👋 Camera closed successfully.")

