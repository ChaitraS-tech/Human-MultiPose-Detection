import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump
import os
import pickle

# -------------------------------
# ⚙️ Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "datasets", "fitness_poses", "fitness_poses_csvs_out_full_list.csv")

# -------------------------------
# 📂 Load Dataset
# -------------------------------
print("📂 Loading dataset...")
data = pd.read_csv(DATA_PATH)
data = data.dropna()

# Fix column names
data.columns = ['image_name', 'pose'] + [f'feature_{i}' for i in range(1, len(data.columns) - 1)]

# Extract features and labels
X = data.drop(['image_name', 'pose'], axis=1)
y = data['pose']

print(f"✅ Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"🧩 Unique poses detected: {len(y.unique())}")

# -------------------------------
# ✂️ Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# 🧠 Train Model
# -------------------------------
print("🚀 Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# 📊 Evaluate
# -------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Model Accuracy: {acc * 100:.2f}%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 💾 Save Model
# -------------------------------
MODEL_DIR = os.path.join(BASE_DIR)
os.makedirs(MODEL_DIR, exist_ok=True)

# Save in both formats
pickle_path = os.path.join(MODEL_DIR, "fitness_model.pkl")
joblib_path = os.path.join(MODEL_DIR, "fitness_model.joblib")

# ✅ Save as Pickle
with open(pickle_path, "wb") as f:
    pickle.dump(model, f)

# ✅ Save as Joblib
dump(model, joblib_path)

print("✅ Model saved successfully:")
print(f"   - {pickle_path}")
print(f"   - {joblib_path}")
