import cv2
import json
from mediapipe_utils.pose_detection import PoseDetector
from mediapipe_utils.angle_calculation import calculate_angle

with open("datasets/posture_correction/reference_angles.json", "r") as f:
    reference_data = json.load(f)

def compare_angles(current, reference):
    total_diff = 0
    count = 0
    for key in reference.keys():
        if key in current:
            total_diff += abs(reference[key] - current[key])
            count += 1
    if count == 0:
        return 0
    avg_diff = total_diff / count
    return max(0, 100 - avg_diff)

def posture_correction(pose_name="Tadasana"):
    detector = PoseDetector()
    cap = cv2.VideoCapture(0)
    print(f"📸 Starting Posture Correction Mode for {pose_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.detect_pose(frame)
        if results.pose_landmarks:
            h, w, _ = frame.shape
            lm = results.pose_landmarks.landmark

            points = lambda *idx: [ [lm[i].x * w, lm[i].y * h] for i in idx ]
            Lshoulder, Lelbow, Lwrist = points(11,13,15)
            Rshoulder, Relbow, Rwrist = points(12,14,16)
            Lhip, Lknee, Lankle = points(23,25,27)
            Rhip, Rknee, Rankle = points(24,26,28)

            angles = {
                "left_elbow": calculate_angle(Lshoulder, Lelbow, Lwrist),
                "right_elbow": calculate_angle(Rshoulder, Relbow, Rwrist),
                "left_knee": calculate_angle(Lhip, Lknee, Lankle),
                "right_knee": calculate_angle(Rhip, Rknee, Rankle)
            }

            ref = reference_data.get(pose_name, {})
            correctness = compare_angles(angles, ref)
            frame = detector.draw_landmarks(frame, results)
            cv2.putText(frame, f"Correctness: {correctness:.1f}%", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Posture Correction", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
