from flask import Flask, render_template, request
import os
import tensorflow as tf
import json
from style_transfer import apply_style
import random

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model + labels
model = tf.keras.models.load_model("model/interior_style_model.h5")
with open("model/labels.json", "r") as f:
    label_map = json.load(f)
labels = list(label_map.keys())

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "❌ No file uploaded"
    file = request.files["file"]
    if file.filename == "":
        return "❌ Empty filename"
    
    # Save upload
    upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(upload_path)

    # Preprocess for prediction
    img = tf.keras.preprocessing.image.load_img(upload_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = tf.expand_dims(img_array, 0)

    # Predict style
    preds = model.predict(img_array)
    predicted_label = labels[tf.argmax(preds[0])]
    print("✅ Detected style:", predicted_label)

    # Select random style reference image
    style_dir = os.path.join("../final_styles", predicted_label)
    style_images = [f for f in os.listdir(style_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not style_images:
        return "❌ No style reference images found!"
    style_image = random.choice(style_images)
    style_image_path = os.path.join(style_dir, style_image)

    # Output path
    output_path = os.path.join(UPLOAD_FOLDER, f"styled_{file.filename}")
    apply_style(upload_path, style_image_path, output_path)

    return render_template("result.html",
                           uploaded_image=file.filename,
                           styled_image=f"styled_{file.filename}",
                           detected_style=predicted_label)

if __name__ == "__main__":
    app.run(debug=True)
