# backend/train_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import os, json

# ✅ Correct dataset path
train_path = "../final_styles/"
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 5

# ===== 1️⃣ Load Data =====
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical',
    subset='validation'
)

print("\n✅ Dataset Loaded:")
print(" - Training samples:", train_gen.samples)
print(" - Validation samples:", val_gen.samples)
print(" - Classes:", train_gen.class_indices)

# ===== 2️⃣ Build Model =====
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(train_gen.class_indices), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ===== 3️⃣ Train Model =====
if train_gen.samples > 0 and val_gen.samples > 0:
    history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
else:
    print("❌ No images found — check dataset path.")
    exit()

# ===== 4️⃣ Save Model =====
model_dir = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(model_dir, exist_ok=True)

model.save(os.path.join(model_dir, "interior_style_model.h5"))
with open(os.path.join(model_dir, "labels.json"), "w") as f:
    json.dump(train_gen.class_indices, f)

print("\n✅ Model training complete!")
print("✅ Model and labels saved in:", model_dir)

