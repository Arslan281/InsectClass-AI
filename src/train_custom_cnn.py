"""Train on the full improved-ANN split and publish the validation winner."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/metrics"
PUBLIC = ROOT / "frontend/public/evaluation"
BEST = ROOT / "models/custom_cnn_best.keras"


def read_mapping(folder):
    return json.loads((folder / "class_mapping.json").read_text(encoding="utf8"))


def split(folder, name, count):
    x, y = [np.load(folder / f"{key}_{name}.npy", mmap_mode="r") for key in ("X", "y")]
    if x.shape != (count, 64, 64, 3) or y.shape != (count,) or set(y) != set(range(15)):
        raise ValueError(f"Unexpected {name} split")
    if x.dtype == np.uint8:
        return x, y
    if x.dtype != np.float32 or not (0 <= x.min() <= x.max() <= 1):
        raise ValueError(f"Unexpected {name} range")
    return x, y


def batches(pair, batch, shuffle=False):
    x, y = pair

    def generate():
        indices = np.random.permutation(len(y)) if shuffle else np.arange(len(y))
        for start in range(0, len(y), batch):
            ids = indices[start:start + batch]
            images = x[ids].astype(np.float32)
            if x.dtype == np.uint8:
                images /= 255
            yield images, y[ids]

    signature = (tf.TensorSpec((None, 64, 64, 3), tf.float32), tf.TensorSpec((None,), tf.int32))
    ds = tf.data.Dataset.from_generator(generate, output_signature=signature)
    return ds.apply(tf.data.experimental.assert_cardinality((len(y) + batch - 1) // batch)).prefetch(1)


def build():
    model = keras.Sequential(name="custom_cnn")
    model.add(keras.Input((64, 64, 3)))
    model.add(layers.RandomFlip("horizontal"))
    for width in (16, 32, 64, 96):
        model.add(layers.Conv2D(width, 3, padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)))
    model.add(layers.Dropout(0.35))
    model.add(layers.Dense(15, activation="softmax"))
    model.compile(keras.optimizers.Adam(0.001), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def save(name, data, publish=False):
    for directory in ([OUT, PUBLIC] if publish else [OUT]):
        path = directory / f"custom_cnn_{name}.json"
        path.with_suffix(".tmp").write_text(json.dumps(data, indent=2), encoding="utf8")
        path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=DATA)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    mapping = read_mapping(DATA)
    if read_mapping(args.train_dir) != mapping:
        raise ValueError("Training class mapping differs")
    names = [mapping[str(i)]["name"] for i in range(15)]
    train = batches(split(args.train_dir, "train_full", 15662), args.batch, True)
    val = batches(split(DATA, "val", 2608), args.batch)
    OUT.mkdir(parents=True, exist_ok=True)
    BEST.parent.mkdir(exist_ok=True)
    model = build()
    with (OUT / "custom_cnn_summary.txt").open("w", encoding="utf8") as file:
        model.summary(print_fn=lambda line: print(line, file=file))
    options = dict(monitor="val_accuracy", mode="max")
    callbacks = [
        keras.callbacks.ModelCheckpoint(BEST, save_best_only=True, **options),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, **options),
        keras.callbacks.EarlyStopping(patience=5, **options),
        keras.callbacks.CSVLogger(OUT / "custom_cnn_epochs.csv"),
    ]
    start = time.perf_counter()
    history = model.fit(train, shuffle=False, validation_data=val, epochs=args.epochs, callbacks=callbacks, verbose=2).history
    seconds = time.perf_counter() - start
    save("history", history, True)
    winner = keras.models.load_model(BEST, compile=False)
    test = split(DATA, "test", 7841)
    predicted = winner.predict(batches(test, args.batch), verbose=0).argmax(axis=1)
    report = classification_report(test[1], predicted, target_names=names, output_dict=True, zero_division=0)
    save("report", report)
    matrix = confusion_matrix(test[1], predicted)
    save("matrix", matrix.tolist())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    from shutil import copyfile

    fig, ax = plt.subplots(figsize=(15, 13))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, xticks_rotation=90, cmap="Greens", colorbar=False)
    fig.tight_layout()
    plots = ROOT / "results/plots"
    plots.mkdir(exist_ok=True)
    png = plots / "custom_cnn_test_cm.png"
    fig.savefig(png, dpi=130)
    copyfile(png, PUBLIC / png.name)
    copyfile(BEST, BEST.with_name("custom_cnn_final.keras"))
    avg = report["macro avg"]
    metrics = dict(accuracy=report["accuracy"], precision=avg["precision"], recall=avg["recall"],
                   f1=avg["f1-score"], train_seconds=seconds, batch=args.batch,
                   best_epoch=int(np.argmax(history["val_accuracy"])) + 1,
                   trainable_parameters=sum(int(np.prod(w.shape)) for w in winner.trainable_weights))
    save("metrics", metrics, True)
    print(metrics)


if __name__ == "__main__":
    main()
