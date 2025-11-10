import tensorflow as tf
import json

model_path = "model/interior_style_model.h5"
labels_path = "model/labels.json"

# Load model
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded successfully!")
model.summary()

# Load label map
with open(labels_path, "r") as f:
    labels = json.load(f)
print("\n✅ Labels loaded:", labels)
