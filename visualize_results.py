import matplotlib.pyplot as plt
import numpy as np
import cv2
from enhancement.enhance_image import enhance_frame

# ========== 1️⃣ Accuracy Comparison Chart ==========
def plot_accuracy_comparison(yoga_acc=0.91, fitness_acc=0.95):
    modes = ['Yoga Pose Model', 'Fitness Exercise Model']
    accuracy = [yoga_acc * 100, fitness_acc * 100]

    plt.figure(figsize=(6,4))
    plt.bar(modes, accuracy, color=['#7E57C2', '#66BB6A'])
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()

# ========== 2️⃣ Posture Correction Chart ==========
def plot_posture_correction(correctness_scores):
    poses = list(correctness_scores.keys())
    scores = list(correctness_scores.values())

    plt.figure(figsize=(7,4))
    plt.bar(poses, scores, color='#42A5F5')
    plt.title("Posture Correction Accuracy (Correctness %)")
    plt.ylabel("Correctness (%)")
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()

# ========== 3️⃣ Before vs After Enhancement ==========
def visualize_enhancement_effect(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Image not found.")
        return

    enhanced = enhance_frame(img)

    combined = np.hstack((cv2.resize(img, (300,300)), cv2.resize(enhanced, (300,300))))
    cv2.putText(combined, "Original", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    cv2.putText(combined, "Enhanced", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Lighting Enhancement Comparison", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ========== DEMO USAGE ==========
if __name__ == "__main__":
    print("📊 Visualization Module Running...")

    # Example 1: Accuracy comparison
    plot_accuracy_comparison(yoga_acc=0.91, fitness_acc=0.94)

    # Example 2: Posture correction correctness chart
    posture_results = {"Tadasana": 92, "Warrior": 87, "Tree": 80}
    plot_posture_correction(posture_results)

    # Example 3: Visual comparison (use any test image)
    visualize_enhancement_effect("sample_lowlight.jpg")
