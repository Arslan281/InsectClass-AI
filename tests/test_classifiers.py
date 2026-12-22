"""Integration checks using the saved models and public gallery."""
import json
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.predictor import models, preprocess_image, preprocess_detector_image, release, DETECTION_THRESHOLD
from src.features import describe

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "frontend/public"
client = TestClient(app)


def upload(data, mime="image/jpeg"):
    return client.post("/predict", files={"file": ("sample.jpg", data, mime)},
                       headers={"Origin": "http://localhost:5173"})


class ClassifierTests(unittest.TestCase):
    def test_models(self):
        classes = client.get("/classes").json()["classes"]
        self.assertEqual(len(classes), 15)
        counts = {name: sum(int(np.prod(w.shape)) for w in model.trainable_weights)
                  for name, model in models.items()}
        print("Trainable parameters", counts)
        self.assertEqual(counts, {key: item["trainable_parameters"] for key, item in release["metrics"].items()})
        self.assertEqual(client.get("/").json()["models"], list(models))
        response = upload((PUBLIC / "insects/insect_00_1.jpg").read_bytes())
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
        results = response.json()["predictions"]
        self.assertEqual(set(results), set(models))
        for item in results.values():
            self.assertEqual(len(item["top_predictions"]), 3)
            self.assertEqual(item["predicted_insect"], item["top_predictions"][0]["insect"])
        scores = results["custom_cnn"]["probabilities"]
        self.assertEqual(len(scores), 15)
        self.assertAlmostEqual(sum(scores), 1, places=5)
        self.assertEqual(classes[np.argmax(scores)], results["custom_cnn"]["predicted_insect"])

    def test_preprocessing(self):
        image = Image.new("RGB", (86, 79), (0, 127, 255))
        pixels = preprocess_image(image)
        self.assertEqual(pixels.shape, (1, 64, 64, 3))
        np.testing.assert_allclose(pixels[0, 0, 0], [0, 127/255, 1])
        gate = preprocess_detector_image(image)
        self.assertEqual(gate.shape, (1, 128, 128, 3))
        np.testing.assert_allclose(gate[0, 0, 0], [-1, 127/127.5-1, 1], atol=1e-6)
        raw = np.random.default_rng(12).integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
        self.assertEqual(describe(raw).shape, (2, 610))
        np.testing.assert_allclose(describe(raw)[0], describe(raw[:1].astype(np.float32)/255)[0])

    def test_release(self):
        out = ROOT / "results/classifiers_v2"
        dashboard = json.loads((ROOT / "frontend/src/data/evaluation.json").read_text())
        self.assertEqual(dashboard, release["metrics"])
        self.assertEqual(dashboard, json.loads((out / "metrics.json").read_text()))
        self.assertEqual(DETECTION_THRESHOLD, json.loads((ROOT / "results/optimized/gate_selection.json").read_text())["threshold"])
        for key, metrics in dashboard.items():
            def read(suffix):
                return json.loads((out / f"{key}_{suffix}.json").read_text())
            matrix = np.array(read("matrix"))
            self.assertEqual(matrix.shape, (15, 15))
            self.assertEqual(matrix.sum(), 7841)
            self.assertAlmostEqual(metrics["accuracy"], matrix.trace() / matrix.sum())
            index = metrics["best_epoch"] - 1
            self.assertAlmostEqual(metrics["validation"]["accuracy"], read("history")["val_accuracy"][index], places=5)
            if "trial" in metrics:
                self.assertAlmostEqual(metrics["validation"]["f1"], read("history")["val_macro_f1"][index], places=5)
            for field in ("precision", "recall", "f1"):
                name = "f1-score" if field == "f1" else field
                self.assertAlmostEqual(metrics[field], read("report")["macro avg"][name])
            for suffix in ("history.json", "test_cm.png"):
                file = f"{key}_{suffix}"
                self.assertEqual((out / file).read_bytes(), (PUBLIC / "evaluation/classifiers_v2" / file).read_bytes())

    def test_gate(self):
        buffer = BytesIO()
        Image.new("RGB", (128, 128), "white").save(buffer, "PNG")
        result = upload(buffer.getvalue(), "image/png").json()
        self.assertFalse(result["is_insect"])
        self.assertIsNone(result["predictions"])

    def test_invalid(self):
        self.assertEqual(upload(b"broken").status_code, 400)
        self.assertEqual(upload(b"text", "text/plain").status_code, 400)
        self.assertEqual(upload(bytes(10 * 1024 * 1024 + 1)).status_code, 413)

    def test_metrics(self):
        def read(key):
            return json.loads((ROOT / f"results/metrics/custom_cnn_{key}.json").read_text())

        matrix = np.array(read("matrix"))
        self.assertEqual(matrix.shape, (15, 15))
        self.assertEqual(matrix.sum(), 7841)
        metrics = read("metrics")
        self.assertAlmostEqual(metrics["accuracy"], matrix.trace() / matrix.sum())
        self.assertEqual(metrics["best_epoch"], np.argmax(read("history")["val_accuracy"]) + 1)
        for key in ("precision", "recall", "f1"):
            self.assertAlmostEqual(metrics[key], read("report")["macro avg"]["f1-score" if key == "f1" else key])
        for key in ("history", "metrics"):
            self.assertEqual(read(key), json.loads((PUBLIC / f"evaluation/custom_cnn_{key}.json").read_text()))
