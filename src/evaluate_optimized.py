"""Finalize validation winners and export their dashboard data. No model selection here."""
import json
import shutil
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

from src.features import extract
from src.optimize import BASE, DATA, MODELS, OUT, ROOT, configure, read_mapping, split, write

PUBLIC = ROOT / "frontend/public/evaluation/optimized"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def main():
    configure()
    selections = {key: read(key + "_validation") for key in BASE}
    if not all(r["selected"] for r in selections.values()):
        raise RuntimeError("Keep the previous release. A candidate failed validation.")
    mapping = read_mapping(DATA)
    names = [mapping[str(i)]["name"] for i in range(15)]
    paths = {key: MODELS / f"{key}.keras" for key in selections}
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    write("selection", dict(names=names, hashes=hashes, validation=selections))
    x, y = split(DATA, "test", 7841)
    features = extract(x)
    PUBLIC.mkdir(exist_ok=True)
    summary = {}
    for key, record in selections.items():
        model = keras.models.load_model(paths[key], compile=False)
        inputs = x if key == "custom_cnn" else features
        predictions = model.predict(inputs, batch_size=64, verbose=0).argmax(1)
        report = classification_report(y, predictions, target_names=names, output_dict=True, zero_division=0)
        matrix = confusion_matrix(y, predictions)
        write(key + "_report", report)
        write(key + "_matrix", matrix.tolist())
        with (OUT / f"{key}_summary.txt").open("w", encoding="utf8") as f:
            model.summary(print_fn=lambda line: print(line, file=f))
        avg = report["macro avg"]
        summary[key] = dict(accuracy=report["accuracy"], precision=avg["precision"], recall=avg["recall"],
                            f1=avg["f1-score"], train_seconds=record["train_seconds"],
                            trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
                            total_parameters=model.count_params(), best_epoch=record["best_epoch"],
                            validation=record["candidate"], sha256=hashes[key])
        print(key, summary[key])
        fig, ax = plt.subplots(figsize=(15, 13))
        ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, xticks_rotation=90, cmap="Greens", colorbar=False)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_test_cm.png", dpi=130)
        plt.close(fig)
        for suffix in ("_history.json", "_test_cm.png"):
            shutil.copyfile(OUT / (key + suffix), PUBLIC / (key + suffix))
    write("metrics", summary)
    shutil.copyfile(OUT / "metrics.json", ROOT / "frontend/src/data/evaluation.json")
    for key, path in paths.items():
        shutil.copyfile(path, MODELS / f"{key}_final.keras")
    (MODELS / "release.json").write_text(json.dumps(dict(names=names, metrics=summary), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
