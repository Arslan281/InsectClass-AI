"""Isolated trials. No production writes or test data access."""
import argparse
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

from src.descriptors import compact
from src.approval import qualifies
from src.stage import BASE, WORK, setup, metrics, write, read, digest
from src.train_custom_cnn import batches

# family, input, hidden units, activation, dropout, optimizer, LR, class exponent, smoothing, epochs
TRIALS = {
    "smooth": ("single_layer", "compact", [], "linear", .18, "adamw", .001, .28, .01, 30),
    "balanced": ("multilayer", "compact", [320, 160], "gelu", .42, "adamw", .001, .35, .01, 36),
    "tune": ("custom_cnn", "pixels", [], "gelu", .3, "adamw", .000045, .35, .0, 5),
    "compact": ("single_layer", "compact", [], "linear", .12, "adam", .0015, .35, .0, 22),
    "texture": ("single_layer", "extended", [], "linear", .2, "adamw", .001, .4, .015, 24),
    "gelu": ("multilayer", "extended", [384, 192], "gelu", .4, "adamw", .001, .35, .02, 30),
    "deep": ("multilayer", "compact", [384, 192, 96], "relu", .3, "adam", .001, .4, .0, 28),
    "transfer": ("custom_cnn", "maps", [], "gelu", .3, "adamw", .001, .35, .025, 18),
    "continue": ("custom_cnn", "pixels", [], "relu", .35, "adamw", .00012, .4, .0, 6),
    "hybrid": ("hybrid", "hybrid", [256, 128], "gelu", .4, "adamw", .001, .35, .02, 22),
}


def objective(score):
    return (score["accuracy"] + score["f1"]) / 2


def load(name, kind):
    if kind == "maps":
        return np.load(WORK / f"{name}_maps.npy", mmap_mode="r")
    x = np.load(WORK / f"{name}_extended.npy", mmap_mode="r")
    if kind == "hybrid":
        return np.hstack([x[:, :610], load(name, "maps").mean((1, 2))])
    if kind == "compact":
        return compact(x)
    return x


def dense(x, widths, activation, drop):
    model = keras.Sequential([keras.Input(x.shape[1:]),
                              L.Normalization(mean=x.mean(0), variance=np.maximum(x.var(0), .0001)),
                              L.Dropout(.12 if widths else drop)])
    for width in widths:
        model.add(L.Dense(width, use_bias=False))
        model.add(L.BatchNormalization())
        model.add(L.Activation(activation))
        model.add(L.Dropout(drop))
    model.add(L.Dense(15, activation="softmax", kernel_regularizer=keras.regularizers.l2(.0005)))
    return model


def residual_head(shape):
    inputs = keras.Input(shape)
    x = L.BatchNormalization()(inputs)
    shortcut = L.Conv2D(96, 1, use_bias=False)(x)
    x = L.Activation("gelu")(L.BatchNormalization()(shortcut))
    x = L.SpatialDropout2D(.15)(x)
    x = L.Conv2D(96, 3, padding="same", use_bias=False)(x)
    x = L.Activation("gelu")(L.BatchNormalization()(x))
    x = L.Conv2D(96, 1, use_bias=False)(x)
    x = L.Activation("gelu")(L.BatchNormalization()(L.Add()([shortcut, x])))
    x = L.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, L.Dense(15, activation="softmax")(L.Dropout(.3)(x)), name="residual_head")


class Select(keras.callbacks.Callback):
    def __init__(self, path, val, y, baseline):
        super().__init__()
        self.path, self.val, self.y, self.baseline = path, val, y, baseline
        self.best = None
        self.epoch = None
        self.eligible = False

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.val, batch_size=128, verbose=0).argmax(1)
        score = metrics(self.y, pred)
        logs["val_macro_f1"] = score["f1"]
        logs["val_minority"] = score["minority"]
        logs["val_score"] = objective(score)
        eligible = self.baseline is None or qualifies(score, self.baseline)
        if self.best is None or (eligible, objective(score)) > (self.eligible, objective(self.best)):
            self.model.save(self.path)
            self.best, self.eligible, self.epoch = score, eligible, epoch+1


def transfer_model(tune=False):
    frozen = keras.models.load_model(WORK / "trunk.keras", compile=False)
    head = keras.models.load_model(WORK / "transfer.keras", compile=False)
    if not tune:
        return keras.Sequential([keras.Input((64, 64, 3)), frozen, head])
    frozen.trainable = True
    trunk = frozen.get_layer("imagenet_features")
    for layer in trunk.layers:
        layer.trainable = layer.name.startswith(("block_15_", "block_16_")) and not isinstance(layer, L.BatchNormalization)
    inputs = keras.Input((64, 64, 3))
    x = L.RandomFlip("horizontal")(inputs)
    x = L.RandomTranslation(.035, .035, fill_mode="reflect")(x)
    return keras.Model(inputs, head(frozen(x, training=False)), name="tuned_residual")


def run(name, train, val):
    keras.backend.clear_session()
    keras.utils.set_random_seed(123)
    key, kind, widths, activation, drop, opt, lr, power, smoothing, epochs = TRIALS[name]
    result = WORK / f"{name}.json"
    checkpoint = WORK / f"{name}.keras"
    if result.exists():
        if read(result)["sha256"] != digest(checkpoint):
            raise ValueError(f"Changed trial {name}")
        print("Already complete", name)
        return
    y, labels = train[1], val[1]
    if kind == "pixels":
        model = transfer_model(True) if name == "tune" else keras.models.load_model(BASE / "custom_cnn_final.keras", compile=False)
        ds, valid, v = batches(train, 64, True), batches(val, 64), val[0]
        loss = "sparse_categorical_crossentropy"
    else:
        x, v = load("train", kind), load("val", kind)
        model = residual_head(x.shape[1:]) if kind == "maps" else dense(x, widths, activation, drop)
        ds = tf.data.Dataset.from_tensor_slices((x, tf.one_hot(y, 15))).shuffle(15662, seed=123).batch(128)
        valid = (v, tf.one_hot(labels, 15))
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=smoothing)
    optimizer = (keras.optimizers.AdamW(lr, weight_decay=.001, clipnorm=2)
                 if opt == "adamw" else keras.optimizers.Adam(lr, clipnorm=2))
    model.compile(optimizer, loss, metrics=["accuracy"])
    baseline = None if key == "hybrid" else read(WORK / f"{key}_baseline.json")
    selector = Select(checkpoint, v, labels, baseline)
    options = dict(monitor="val_score", mode="max")
    callbacks = [selector, keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5, **options),
                 keras.callbacks.EarlyStopping(patience=5, **options),
                 keras.callbacks.CSVLogger(str(WORK / f"{name}.csv"))]
    weights = np.bincount(y).astype(float) ** -power
    weights /= np.mean(weights[y])
    start = time.perf_counter()
    print(name, model.input_shape, model.count_params())
    history = model.fit(ds, validation_data=valid, epochs=epochs, shuffle=False, verbose=2,
                        callbacks=callbacks, class_weight=dict(enumerate(weights.tolist()))).history
    elapsed = time.perf_counter() - start
    best = keras.models.load_model(checkpoint, compile=False)
    score = metrics(labels, best.predict(v, batch_size=128, verbose=0).argmax(1))
    if score != selector.best:
        raise ValueError("Restored checkpoint mismatch")
    record = dict(name=name, key=key, kind=kind, recipe=TRIALS[name], best_epoch=selector.epoch,
                  eligible=selector.eligible, validation=score, train_seconds=elapsed,
                  history=history, sha256=digest(checkpoint))
    write(result, record)
    print(name, selector.eligible, selector.epoch, score["accuracy"], score["f1"], score["minority"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trials", nargs="+", choices=list(TRIALS))
    args = parser.parse_args()
    for trial in args.trials:
        # Check the immutable protected snapshot before every attempt.
        run(trial, *setup())
