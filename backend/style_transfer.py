import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import PIL.Image

def load_img(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, (512, 512))
    img = img[tf.newaxis, :]
    return img

def tensor_to_image(tensor):
    tensor = tensor * 255
    tensor = np.array(tensor, dtype=np.uint8)
    if np.ndim(tensor) > 3:
        tensor = tensor[0]
    return PIL.Image.fromarray(tensor)

def apply_style(content_image_path, style_image_path, output_path):
    content_image = load_img(content_image_path)
    style_image = load_img(style_image_path)

    print("🔄 Loading style transfer model (TensorFlow Hub)...")
    hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

    stylized_image = hub_model(tf.constant(content_image), tf.constant(style_image))[0]
    result_image = tensor_to_image(stylized_image)
    result_image.save(output_path)
    print(f"✅ Styled image saved to {output_path}")
    return output_path
