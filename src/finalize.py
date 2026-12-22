"""Final evaluation of a frozen selection, followed by atomic manifest activation."""
import shutil
import time
from itertools import combinations
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from src.approval import load_checked
from src.descriptors import representations
from src.freeze import RELEASE, RESULTS
from src.stage import BASE, KEYS, ROOT, DATA, read_mapping, read, write, setup, split

PUBLIC = ROOT / "frontend/public/evaluation/classifiers_v2"


def audit(parts):
    mapping = {item["original_id"]: int(i) for i, item in read_mapping(DATA).items()}
    filenames, pixels, log = {}, {}, {}
    for name, (x, y) in parts.items():
        rows = (ROOT / "data/ip102_v1.1" / f"{name}.txt").read_text().splitlines()
        records = [(f, mapping[int(k)]) for f, k in map(str.split, rows) if int(k) in mapping]
        filenames[name] = {f for f, _ in records}
        expected = np.array([k for _, k in records])
        if name == "train":
            expected = expected[np.random.default_rng(42).permutation(len(expected))]
        if not np.array_equal(expected, y) or len(filenames[name]) != len(y):
            raise ValueError(f"Official labels or image count mismatch for {name}")
        hashes = {}
        conflicts = 0
        for image, label in zip(x, y):
            raw = image if image.dtype == np.uint8 else np.rint(image*255).astype(np.uint8)
            key = sha256(raw).digest()
            conflicts += int(hashes.setdefault(key, label) != label)
        pixels[name] = set(hashes)
        log[name] = dict(count=len(y), class_counts=np.bincount(y).tolist(), duplicate_pixels=len(y)-len(hashes),
                         conflicting_labels=conflicts, labels_match=True)
    for a, b in combinations(parts, 2):
        counts = [len(d[a] & d[b]) for d in (filenames, pixels)]
        if any(counts):
            raise ValueError(f"Overlap in {a} and {b}")
        log[a+"_"+b] = dict(filenames=counts[0], pixels=counts[1])
    write(RESULTS / "audit.json", log)


def benchmark(model, x):
    times = []
    for i in range(26):
        start = time.perf_counter()
        model(x[i:i+1], training=False).numpy()
        times.append(1000*(time.perf_counter()-start))
    return float(np.median(times[1:]))


def evaluate(key, model, inputs, y, names, info):
    pred = model.predict(inputs, batch_size=64, verbose=0).argmax(1)
    report = classification_report(y, pred, target_names=names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, pred)
    write(RESULTS / f"{key}_report.json", report)
    write(RESULTS / f"{key}_matrix.json", matrix.tolist())
    with (RESULTS / f"{key}_summary.txt").open("w", encoding="utf8") as stream:
        model.summary(expand_nested=True, print_fn=lambda line: print(line, file=stream))
    avg = report["macro avg"]
    info.update(accuracy=report["accuracy"], precision=avg["precision"], recall=avg["recall"],
                f1=avg["f1-score"], trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
                total_parameters=model.count_params(), median_ms=benchmark(model, inputs))
    fig, ax = plt.subplots(figsize=(15, 13))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, xticks_rotation=90, cmap="Greens", colorbar=False)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{key}_test_cm.png", dpi=130)
    plt.close(fig)
    print(key, info)


def main():
    if (RELEASE / "approved.json").exists():
        raise RuntimeError("Release already approved")
    plan = read(RESULTS / "frozen.json")
    old = read(BASE / "release.json")
    train, val = setup()
    test = split(DATA, "test", 7841)
    audit(dict(train=train, val=val, test=test))
    x, y = test
    kinds = {item["kind"] for item in plan["metrics"].values()}
    start = time.perf_counter()
    inputs = {"pixels": x}
    required = kinds - {"pixels"}
    if required:
        chunks = [representations(x[i:i+64], required) for i in range(0, len(x), 64)]
        inputs.update({k: np.vstack([chunk[k] for chunk in chunks]) for k in required})
        del chunks
    elapsed = time.perf_counter()-start
    times = []
    for i in range(26):
        start = time.perf_counter()
        representations(x[i:i+1], required)
        times.append(1000*(time.perf_counter()-start))
    write(RESULTS / "preprocessing.json", {"batch_seconds": elapsed, "median_ms": float(np.median(times[1:]))})
    PUBLIC.mkdir(exist_ok=True)
    dashboard = {}
    for key in KEYS:
        info = plan["metrics"].get(key)
        if info is None:
            dashboard[key] = old["metrics"][key]
            for suffix in ("_history.json", "_test_cm.png", "_report.json", "_matrix.json", "_summary.txt"):
                shutil.copyfile(ROOT / "results/optimized" / (key+suffix), RESULTS / (key+suffix))
        else:
            model = load_checked(RELEASE, key, info)
            evaluate(key, model, inputs[info["kind"]], y, plan["names"], info)
            dashboard[key] = info
        for suffix in ("_history.json", "_test_cm.png"):
            shutil.copyfile(RESULTS / (key+suffix), PUBLIC / (key+suffix))
    write(RESULTS / "metrics.json", dashboard)
    write(RELEASE / "approved.json", plan)
    write(ROOT / "frontend/src/data/evaluation.json", dashboard)


if __name__ == "__main__":
    main()
