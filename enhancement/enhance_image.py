import cv2
import numpy as np
import tensorflow as tf
from enhancement.zero_dce_model import ZeroDCE

def enhance_frame(frame):
    model = ZeroDCE()
    frame_resized = cv2.resize(frame, (256, 256))
    input_tensor = tf.convert_to_tensor(frame_resized / 255.0, dtype=tf.float32)
    input_tensor = tf.expand_dims(input_tensor, axis=0)

    enhanced = model(input_tensor)
    enhanced = tf.squeeze(enhanced, axis=0).numpy()
    enhanced = np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(enhanced, (frame.shape[1], frame.shape[0]))
