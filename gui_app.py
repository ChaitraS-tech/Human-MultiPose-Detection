import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import time
import os
from tkinter import *
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ============================
#  🔹 Paths (SAFE – same as before)
# ============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOGA_MODEL_PATH = os.path.join(BASE_DIR, "models", "yoga_model.h5")
YOGA_CLASSES_PATH = os.path.join(BASE_DIR, "models", "yoga_class_indices.json")

# ============================
#  🔹 Load Model & Labels
# ============================
print("📦 Loading Yoga model for GUI...")
try:
    yoga_model = tf.keras.models.load_model(YOGA_MODEL_PATH)
    with open(YOGA_CLASSES_PATH, "r") as f:
        yoga_labels = json.load(f)
    yoga_classes = {v: k for k, v in yoga_labels.items()}
    MODEL_READY = True
    print("✅ Yoga model loaded successfully.")
except Exception as e:
    print("❌ Error loading yoga model:", e)
    MODEL_READY = False

# ============================
#  🔹 MediaPipe Pose Setup
# ============================
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ============================
#  🔹 GUI Application Class
# ============================
class PoseGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Human Multi-Pose Detection – GUI")
        self.root.geometry("1000x700")
        self.root.configure(bg="#121212")

        # State
        self.cap = None
        self.running = False
        self.mode = StringVar(value="Yoga")
        self.current_pose = StringVar(value="Pose: -")
        self.current_conf = StringVar(value="Confidence: -")
        self.current_fps = StringVar(value="FPS: -")

        # Pose solution
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # ---------- TOP TITLE ----------
        title = Label(
            self.root,
            text="Human Multi-Pose Detection System",
            font=("Segoe UI", 20, "bold"),
            bg="#121212",
            fg="#00E676"
        )
        title.pack(pady=10)

        # ---------- CONTROL FRAME ----------
        control_frame = Frame(self.root, bg="#1E1E1E", bd=2, relief=RIDGE)
        control_frame.pack(side=TOP, fill=X, padx=10, pady=5)

        # Mode selection (for future extension – now only Yoga is active)
        mode_label = Label(
            control_frame,
            text="Mode:",
            font=("Segoe UI", 11),
            bg="#1E1E1E",
            fg="#FFFFFF"
        )
        mode_label.pack(side=LEFT, padx=(10, 5), pady=5)

        self.mode_combo = ttk.Combobox(
            control_frame,
            textvariable=self.mode,
            values=["Yoga"],  # later you can add: "Fitness", "Decision Tree"
            state="readonly",
            width=15
        )
        self.mode_combo.pack(side=LEFT, padx=5, pady=5)

        # Start Button
        self.start_btn = Button(
            control_frame,
            text="▶ Start Detection",
            font=("Segoe UI", 11, "bold"),
            bg="#00C853",
            fg="white",
            activebackground="#00E676",
            activeforeground="white",
            command=self.start_detection
        )
        self.start_btn.pack(side=LEFT, padx=10, pady=5)

        # Stop Button
        self.stop_btn = Button(
            control_frame,
            text="■ Stop",
            font=("Segoe UI", 11, "bold"),
            bg="#D50000",
            fg="white",
            activebackground="#FF1744",
            activeforeground="white",
            command=self.stop_detection,
            state=DISABLED
        )
        self.stop_btn.pack(side=LEFT, padx=5, pady=5)

        # Exit Button
        self.exit_btn = Button(
            control_frame,
            text="✖ Exit",
            font=("Segoe UI", 11, "bold"),
            bg="#424242",
            fg="white",
            activebackground="#616161",
            activeforeground="white",
            command=self.on_close
        )
        self.exit_btn.pack(side=RIGHT, padx=10, pady=5)

        # ---------- VIDEO FRAME ----------
        video_frame = Frame(self.root, bg="#121212")
        video_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)

        self.video_label = Label(video_frame, bg="#000000")
        self.video_label.pack(fill=BOTH, expand=True)

        # ---------- INFO FRAME ----------
        info_frame = Frame(self.root, bg="#1E1E1E", bd=2, relief=RIDGE)
        info_frame.pack(side=BOTTOM, fill=X, padx=10, pady=5)

        pose_lbl = Label(
            info_frame,
            textvariable=self.current_pose,
            font=("Segoe UI", 11),
            bg="#1E1E1E",
            fg="#FFFFFF"
        )
        pose_lbl.pack(side=LEFT, padx=15, pady=5)

        conf_lbl = Label(
            info_frame,
            textvariable=self.current_conf,
            font=("Segoe UI", 11),
            bg="#1E1E1E",
            fg="#FFFFFF"
        )
        conf_lbl.pack(side=LEFT, padx=15, pady=5)

        fps_lbl = Label(
            info_frame,
            textvariable=self.current_fps,
            font=("Segoe UI", 11),
            bg="#1E1E1E",
            fg="#FFFFFF"
        )
        fps_lbl.pack(side=LEFT, padx=15, pady=5)

        # Footer
        footer = Label(
            self.root,
            text="Press 'Stop' to end detection | 'Exit' to close application",
            font=("Segoe UI", 9),
            bg="#121212",
            fg="#B0BEC5"
        )
        footer.pack(side=BOTTOM, pady=(0, 5))

        # FPS timing
        self.prev_time = 0

        # Safe close
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ========================
    #  Start detection
    # ========================
    def start_detection(self):
        if not MODEL_READY:
            messagebox.showerror("Model Error", "Yoga model not loaded properly.")
            return

        if self.running:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Unable to access webcam.")
            return

        self.running = True
        self.start_btn.config(state=DISABLED)
        self.stop_btn.config(state=NORMAL)
        self.current_pose.set("Pose: -")
        self.current_conf.set("Confidence: -")
        self.current_fps.set("FPS: -")

        self.update_frame()

    # ========================
    #  Stop detection
    # ========================
    def stop_detection(self):
        self.running = False
        self.start_btn.config(state=NORMAL)
        self.stop_btn.config(state=DISABLED)
        self.current_pose.set("Pose: -")
        self.current_conf.set("Confidence: -")
        self.current_fps.set("FPS: -")

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # Clear the video area
        self.video_label.config(image="")

    # ========================
    #  Main frame update loop
    # ========================
    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert to RGB for mediapipe and model
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Pose estimation
        results = self.pose.process(rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
            )

        # ---------- Yoga prediction (CNN on full frame) ----------
        img_resized = cv2.resize(rgb, (128, 128)) / 255.0
        img_array = np.expand_dims(img_resized, axis=0)
        pred = yoga_model.predict(img_array, verbose=0)
        pose_idx = int(np.argmax(pred))
        pose_name = yoga_classes.get(pose_idx, "Unknown")
        confidence = float(np.max(pred) * 100)

        # Feedback text (optional)
        if confidence > 85:
            feedback = "Excellent!"
        elif confidence > 60:
            feedback = "Good!"
        else:
            feedback = "Adjust Pose!"

        # Update labels
        self.current_pose.set(f"Pose: {pose_name}")
        self.current_conf.set(f"Confidence: {confidence:.1f}%")

        # FPS calculation
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time else 0
        self.prev_time = curr_time
        self.current_fps.set(f"FPS: {int(fps)}")

        # Put overlay text on frame (optional)
        cv2.putText(frame, f"{pose_name} ({confidence:.1f}%)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2)
        cv2.putText(frame, feedback,
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if confidence > 60 else (0, 0, 255), 2)

        # Convert frame (BGR→RGB) for Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        img_pil = img_pil.resize((900, 500))  # resize to fit GUI
        imgtk = ImageTk.PhotoImage(image=img_pil)

        # Show in label
        self.video_label.imgtk = imgtk  # keep reference
        self.video_label.configure(image=imgtk)

        # Schedule next frame
        self.root.after(10, self.update_frame)

    # ========================
    #  Proper close of app
    # ========================
    def on_close(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


# ============================
#  🔹 Main
# ============================
if __name__ == "__main__":
    root = Tk()
    app = PoseGUI(root)
    root.mainloop()
