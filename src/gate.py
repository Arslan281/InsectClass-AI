"""Shared detector preprocessing for validation and API requests."""
import numpy as np
import tensorflow as tf


def prepare(image, method):
    image = image.convert("RGB")
    if method == "pillow":
        pixels = np.asarray(image.resize((128, 128)), dtype=np.float32)
    elif method == "bilinear":
        pixels = tf.image.resize(np.asarray(image), (128, 128)).numpy()
    else:
        raise ValueError("Unknown detector resize")
    return tf.keras.applications.mobilenet_v2.preprocess_input(pixels)
