import os
import csv
import mediapipe as mp
import cv2

DATASET_DIR = "datasets/yoga_poses"
OUTPUT_CSV = "datasets/yoga_keypoints_dt.csv"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

header = []
for i in range(33):
    header += [f"x{i}", f"y{i}", f"z{i}"]
header.append("label")

rows = []

print("⏳ Extracting keypoints...")

for folder in ["train", "test"]:
    folder_path = os.path.join(DATASET_DIR, folder)

    for pose_name in os.listdir(folder_path):
        pose_folder = os.path.join(folder_path, pose_name)

        for img_name in os.listdir(pose_folder):
            img_path = os.path.join(pose_folder, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if not result.pose_landmarks:
                continue

            keypoints = []
            for lm in result.pose_landmarks.landmark:
                keypoints += [lm.x, lm.y, lm.z]

            keypoints.append(pose_name)
            rows.append(keypoints)

print(f"📝 Writing CSV: {OUTPUT_CSV}")

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print("✅ Keypoint extraction complete!")
print(f"Total samples saved: {len(rows)}")
