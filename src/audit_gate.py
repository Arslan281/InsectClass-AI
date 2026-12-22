"""Compare preprocessing and thresholds on detector validation, then evaluate once."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from src.gate import prepare
from src.optimize import configure, ROOT, MODELS, write

BASE = ROOT / "experiments/insect_detector"


def records(split):
    return json.loads((BASE / f"{split}_manifest.json").read_text())


def predict(model, rows, method):
    scores = []
    for start in range(0, len(rows), 16):
        images = []
        for row in rows[start:start+16]:
            with Image.open(row["path"]) as image:
                images.append(prepare(image, method))
        scores.extend(model(np.stack(images), training=False).numpy().ravel())
    return np.asarray(scores)


def measure(rows, scores, method, threshold):
    y = [r["label"] for r in rows]
    pred = scores >= threshold
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    return dict(method=method, threshold=threshold, matrix=confusion_matrix(y, pred).tolist(),
                accuracy=report["accuracy"], f1=report["macro avg"]["f1-score"], report=report)


def main():
    configure()
    model = keras.models.load_model(BASE / "models/insect_detector_v3.keras", compile=False)
    official = {line.split()[0] for line in (ROOT / "data/ip102_v1.1/train.txt").read_text().splitlines() if line}
    seen = set()

    def checked(split):
        rows = records(split)
        for row in rows:
            p = Path(row["path"])
            if p in seen or (row["label"] and p.name not in official):
                raise ValueError(f"Check detector split provenance: {p}")
            seen.add(p)
        return rows

    checked("train")
    validation = checked("val")
    trials = []
    for method in ("pillow", "bilinear"):
        scores = predict(model, validation, method)
        for threshold in (0.5, 0.4, 0.6, 0.3, 0.7):
            trial = measure(validation, scores, method, threshold)
            trials.append(trial)
            print(method, threshold, trial["matrix"])
    baseline = trials[0]
    eligible = [t for t in trials if t["matrix"][1][0] <= baseline["matrix"][1][0]]
    best = max(eligible, key=lambda t: t["f1"])
    write("gate_validation", trials)
    write("gate_selection", best)
    (MODELS / "gate.json").write_text(json.dumps({k: best[k] for k in ("method", "threshold")}))
    test = checked("test")
    results = []
    for method in dict.fromkeys([baseline["method"], best["method"]]):
        scores = predict(model, test, method)
        for threshold in dict.fromkeys(t["threshold"] for t in (baseline, best) if t["method"] == method):
            results.append(measure(test, scores, method, threshold))
    write("gate_test", results)
    print("Test", [(r["method"], r["threshold"], r["matrix"]) for r in results])


if __name__ == "__main__":
    main()
