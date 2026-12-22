"""Validation-only training. Run from the repository root with python -m src.optimize."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score
from src.train_custom_cnn import DATA, ROOT, batches, read_mapping, split

OUT = ROOT / "results/optimized"
MODELS = ROOT / "models/optimized"
BASE = {"single_layer": "improved_single_layer_s_full_noaug.keras",
        "multilayer": "improved_multilayer_m_final_512.keras", "custom_cnn": "custom_cnn_final.keras"}


def configure():
    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(73)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)


def write(name, data):
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=2), encoding="utf8")


def scores(model, x, y):
    pred = model.predict(x, batch_size=64, verbose=0).argmax(1)
    return dict(accuracy=float(np.mean(y == pred)), f1=float(f1_score(y, pred, average="macro")))


def fit(key, model, train, val, epochs, lr, labels, power):
    counts = np.bincount(labels)
    weights = (len(labels) / (15 * counts)) ** power
    weights /= np.average(weights, weights=counts)
    print(key, counts, "weights", weights)
    model.compile(keras.optimizers.Adam(lr, clipnorm=2), "sparse_categorical_crossentropy", metrics=["accuracy"])
    options = dict(monitor="val_accuracy", mode="max")
    checkpoint = MODELS / (key + ".keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=True, **options),
        keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, **options),
        keras.callbacks.EarlyStopping(patience=5, **options),
        keras.callbacks.CSVLogger(str(OUT / (key + ".csv"))),
    ]
    start = time.perf_counter()
    history = model.fit(train, validation_data=val, epochs=epochs, shuffle=False, verbose=2,
                        callbacks=callbacks, class_weight=dict(enumerate(weights.tolist()))).history
    elapsed = time.perf_counter() - start
    write(key + "_history", history)
    winner = keras.models.load_model(checkpoint, compile=False)
    x, y = split(DATA, "val", 2608)
    baseline = scores(keras.models.load_model(ROOT / "models" / BASE[key], compile=False), x, y)
    candidate = scores(winner, x if key == "custom_cnn" else val, y)
    selected = all(candidate[k] > baseline[k] for k in baseline)
    record = dict(baseline=baseline, candidate=candidate, selected=selected,
                  train_seconds=elapsed, best_epoch=int(np.argmax(history["val_accuracy"])) + 1)
    write(key + "_validation", record)
    print(key, record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["cnn", "dense"])
    parser.add_argument("--train-dir", type=Path, default=DATA)
    args = parser.parse_args()
    configure()
    if read_mapping(args.train_dir) != read_mapping(DATA):
        raise ValueError("Training mapping mismatch")
    train = split(args.train_dir, "train_full", 15662)
    val = split(DATA, "val", 2608)
    if args.group == "cnn":
        model = keras.models.load_model(ROOT / "models" / BASE["custom_cnn"], compile=False)
        fit("custom_cnn", model, batches(train, 64, True), batches(val, 64), 12, 0.00035, train[1], 0.35)
    else:
        from src.dense import train_dense
        train_dense(train, val, fit)


if __name__ == "__main__":
    main()
