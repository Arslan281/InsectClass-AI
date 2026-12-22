"""Prepare an isolated validation-only experiment directory."""
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report
from src.train_custom_cnn import DATA, ROOT, read_mapping, split
from src.features import extract

BASE = ROOT / "models/protected_v1"
WORK = ROOT / "experiments/classifiers_v2"
TRAIN = Path(os.getenv("INSECT_TRAIN_DIR", r"D:\Claude_InsectClass\data\processed"))
KEYS = ("single_layer", "multilayer", "custom_cnn")
MINORITY = (10, 11, 12, 13, 14)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup():
    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(123)
    WORK.mkdir(exist_ok=True)
    manifest = read(BASE / "release.json")
    mapping = read_mapping(DATA)
    if mapping != read_mapping(TRAIN) or [mapping[str(i)]["name"] for i in range(15)] != manifest["names"]:
        raise ValueError("Mapping mismatch")
    for key in KEYS:
        if digest(BASE / f"{key}_final.keras") != manifest["metrics"][key]["sha256"]:
            raise ValueError("Protected checkpoint changed")
    return split(TRAIN, "train_full", 15662), split(DATA, "val", 2608)


def metrics(y, pred):
    report = classification_report(y, pred, labels=list(range(15)), output_dict=True, zero_division=0)
    tail = [float(report[str(i)]["f1-score"]) for i in MINORITY]
    return dict(accuracy=report["accuracy"], f1=report["macro avg"]["f1-score"],
                minority=float(np.mean(tail)), tail=tail, report=report)


def backbone():
    weights = Path.home() / ".keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_128_no_top.h5"
    net = keras.applications.MobileNetV2(input_shape=(128, 128, 3), alpha=0.35,
                                        include_top=False, weights=str(weights) if weights.exists() else "imagenet")
    mid = keras.layers.AveragePooling2D(2)(net.get_layer("block_13_expand_relu").output)
    high = net.get_layer("block_16_project_BN").output
    trunk = keras.Model(net.input, keras.layers.Concatenate()([mid, high]), name="imagenet_features")
    trunk.trainable = False
    return keras.Sequential([keras.Input((64, 64, 3)), keras.layers.Resizing(128, 128),
                             keras.layers.Rescaling(2, offset=-1), trunk], name="frozen_mobilenet")


def cache_maps(model, x, name):
    target = WORK / f"{name}_maps.npy"
    if target.exists():
        return
    temp = target.with_suffix(".partial")
    cache = np.lib.format.open_memmap(temp, mode="w+", dtype="float32", shape=(len(x), *model.output_shape[1:]))
    run = tf.function(lambda batch: model(batch, training=False), reduce_retracing=True)
    for i in range(0, len(x), 32):
        batch = x[i:i+32].astype("float32")
        if x.dtype == np.uint8:
            batch /= 255.
        cache[i:i+32] = run(batch).numpy()
        if i % 2048 == 0:
            print(name, i)
    del cache
    temp.replace(target)


def main():
    (x, y), (v, labels) = setup()
    print("Train distribution", np.bincount(y))
    if set(np.argsort(np.bincount(y))[:5]) != set(MINORITY):
        raise ValueError("Unexpected tail classes")
    vf = extract(v)
    np.save(WORK / "val_original.npy", vf)
    for key in KEYS:
        model = keras.models.load_model(BASE / f"{key}_final.keras", compile=False)
        pred = model.predict(v if key == "custom_cnn" else vf, batch_size=64, verbose=0).argmax(1)
        score = metrics(labels, pred)
        print(key, score["accuracy"], score["f1"], score["minority"])
        write(WORK / f"{key}_baseline.json", score)
    model = backbone()
    print("Frozen output", model.output_shape)
    model.save(WORK / "trunk.keras")
    start = time.perf_counter()
    cache_maps(model, v, "val")
    cache_maps(model, x, "train")
    write(WORK / "cache.json", {"map_seconds": time.perf_counter()-start})


if __name__ == "__main__":
    main()
