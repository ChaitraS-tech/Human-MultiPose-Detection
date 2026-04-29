import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from PIL import ImageFile

# ✅ Fix truncated image loading error
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -------------------------------
# 🗂️ Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "datasets", "yoga_poses")
MODEL_PATH = os.path.join(BASE_DIR, "yoga_model.h5")
CLASS_INDEX_PATH = os.path.join(BASE_DIR, "yoga_class_indices.json")

# -------------------------------
# ⚙️ Data Preparation
# -------------------------------
print("📂 Preparing Yoga dataset...")

train_dir = os.path.join(DATA_PATH, "train")
test_dir = os.path.join(DATA_PATH, "test")

# Image data generator (with augmentations)
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

# ✅ Removed `validate_filenames` (older TF versions don’t support it)
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

# Save class labels
with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(train_gen.class_indices, f)
print(f"💾 Class indices saved at: {CLASS_INDEX_PATH}")
print(f"✅ Classes found: {len(train_gen.class_indices)} -> {list(train_gen.class_indices.keys())}")

# -------------------------------
# 🧠 Build CNN Model
# -------------------------------
print("🚀 Building CNN model...")

model = Sequential([
    tf.keras.Input(shape=(128, 128, 3)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(len(train_gen.class_indices), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# -------------------------------
# 🏋️‍♀️ Training
# -------------------------------
print("🏋️ Training started...")

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    train_gen,
    epochs=10,
    validation_data=test_gen,
    callbacks=[early_stop]
)

# -------------------------------
# 💾 Save Model
# -------------------------------
model.save(MODEL_PATH)
print(f"✅ Model saved successfully at: {MODEL_PATH}")

# -------------------------------
# 📊 Evaluate
# -------------------------------
loss, acc = model.evaluate(test_gen)
print(f"🎯 Final Accuracy: {acc * 100:.2f}%")
print("🏁 Training Complete!")
