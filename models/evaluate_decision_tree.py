import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

CSV_PATH = "datasets/yoga_keypoints_dt.csv"
MODEL_PATH = "models/decision_tree_model.pkl"

print("📂 Loading data...")
df = pd.read_csv(CSV_PATH)

X = df.drop("label", axis=1)
y = df["label"]

print("📦 Loading model...")
model = joblib.load(MODEL_PATH)

print("🔍 Predicting...")
y_pred = model.predict(X)

# Confusion Matrix
cm = confusion_matrix(y, y_pred, labels=sorted(y.unique()))

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=sorted(y.unique()),
            yticklabels=sorted(y.unique()))
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("models/decision_tree_confusion_matrix.png", dpi=300)
plt.show()

print("\n📊 Classification Report:")
print(classification_report(y, y_pred))
print("✅ Confusion matrix saved as PNG!")
