
from pathlib import Path
import json
from src.approval import load_approved

from src.descriptors import representations
from src.gate import prepare

import numpy as np
import tensorflow as tf
from PIL import Image

# -----------------------------------
# 1. PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

DETECTOR_PATH = (
    BASE_DIR
    / "experiments"
    / "insect_detector"
    / "models"
    / "insect_detector_v3.keras"
)

RELEASE = MODEL_DIR / "protected_v1"
gate_config = json.loads((RELEASE / "gate.json").read_text())
DETECTION_THRESHOLD = gate_config["threshold"]

mapping = json.loads((DATA_DIR / "class_mapping.json").read_text(encoding="utf8"))
class_names = [mapping[str(i)]["name"] for i in range(15)]
models, release = load_approved(class_names)
input_kinds = {
    key: info.get("kind", "pixels" if key == "custom_cnn" else "original")
    for key, info in release["metrics"].items()
}

# -----------------------------------
# 4. LOAD INSECT DETECTION GATE
# -----------------------------------

print("Loading Insect Detection Gate V3...")

detector = tf.keras.models.load_model(
    DETECTOR_PATH,
    compile=False
)

print("Insect Detection Gate V3 loaded successfully!")

# -----------------------------------
# 5. PREPROCESS FOR INSECT DETECTOR
# -----------------------------------

def preprocess_detector_image(image: Image.Image):

    return prepare(image, gate_config["method"])[None, ...]

# -----------------------------------
# 6. CHECK WHETHER IMAGE HAS AN INSECT
# -----------------------------------

def detect_insect(image: Image.Image):

    processed_image = preprocess_detector_image(image)

    score = float(
        detector(
            processed_image,
            training=False
        ).numpy().reshape(-1)[0]
    )

    if not 0 <= score <= 1:
        raise RuntimeError("Invalid detector probability")

    return {
        "is_insect": score >= DETECTION_THRESHOLD,
        "insect_score": round(score, 4),
        "threshold": DETECTION_THRESHOLD
    }

# -----------------------------------
# 7. PREPROCESS FOR CLASSIFIERS
# -----------------------------------

def preprocess_image(image: Image.Image):

    image = image.convert("RGB")
    image = image.resize((64, 64))

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    return np.expand_dims(image_array, axis=0)

# -----------------------------------
# 8. RUN CLASSIFIERS
# -----------------------------------

def predict_insect(image: Image.Image):

    processed_image = preprocess_image(image)

    features = representations(processed_image, set(input_kinds.values()))
    results = {}

    for model_name, model in models.items():

        inputs = features[input_kinds[model_name]]
        probabilities = model(inputs, training=False).numpy()[0]
        if not np.isclose(probabilities.sum(), 1, atol=1e-5) or np.any(probabilities < 0):
            raise RuntimeError(f"Invalid probabilities from {model_name}")

        top_indices = np.argsort(-probabilities, kind="stable")[:3]

        top_predictions = []

        for index in top_indices:

            top_predictions.append({
                "insect": class_names[int(index)],
                "confidence": round(
                    float(probabilities[index]) * 100,
                    2
                )
            })

        results[model_name] = {
            "predicted_insect": class_names[
                int(np.argmax(probabilities))
            ],
            "top_predictions": top_predictions
        }

        if model_name == "custom_cnn":
            results[model_name]["probabilities"] = probabilities.tolist()

    return results

# -----------------------------------
# 9. COMPLETE PREDICTION PIPELINE
# -----------------------------------

def analyze_image(image: Image.Image):

    detection = detect_insect(image)

    # Reject images without a detected insect
    if not detection["is_insect"]:

        return {
            "is_insect": False,
            "insect_score": detection["insect_score"],
            "message": (
                "No insect detected. Please upload "
                "a clear photograph containing an insect."
            ),
            "predictions": None
        }

    # Insect detected: run available classifiers
    predictions = predict_insect(image)

    return {
        "is_insect": True,
        "insect_score": detection["insect_score"],
        "message": "Insect detected successfully.",
        "predictions": predictions
    }
