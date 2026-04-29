import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import cv2

# Load MoveNet Thunder model
print("📦 Loading MoveNet Thunder model...")
model = hub.load("https://tfhub.dev/google/movenet/singlepose/thunder/4")
print("✅ Model loaded successfully!\n")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not detected")
    exit()

print("🏋️ MoveNet Fitness Pose Detection Started")
print("🚀 Press 'q' to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip and prepare image
    frame = cv2.flip(frame, 1)
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = tf.image.resize_with_pad(tf.expand_dims(img, axis=0), 256, 256)
    input_img = tf.cast(img, dtype=tf.int32)

    # Run inference
    outputs = model(input_img)
    keypoints = outputs['output_0'].numpy()[0][0]

    # Draw keypoints
    h, w, _ = frame.shape
    for kp in keypoints:
        y, x, conf = kp
        if conf > 0.4:
            cv2.circle(frame, (int(x * w), int(y * h)), 6, (0, 255, 0), -1)

    cv2.putText(frame, "🏋️ MoveNet Fitness Tracking", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("MoveNet Fitness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Camera closed successfully.")
