import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.features import extract


def train_dense(train, val, fit):
    start = time.perf_counter()
    x = extract(train[0])
    v = extract(val[0])
    print("Feature dimensions and shared extraction seconds", x.shape, time.perf_counter() - start)
    mu = x.mean(0)
    var = np.maximum(x.var(0), 0.0001)
    for key, deep in (("single_layer", False), ("multilayer", True)):
        model = keras.Sequential([
            keras.Input((x.shape[1],)),
            layers.Normalization(mean=mu, variance=var),
            layers.Dropout(0.08),
        ])
        if deep:
            for units in (256, 128):
                model.add(layers.Dense(units, use_bias=False, kernel_regularizer=keras.regularizers.l2(0.0001)))
                model.add(layers.BatchNormalization())
                model.add(layers.Activation("relu"))
                model.add(layers.Dropout(0.35))
        model.add(layers.Dense(15, activation="softmax", kernel_regularizer=keras.regularizers.l2(0.0005)))
        ds = tf.data.Dataset.from_tensor_slices((x, train[1])).shuffle(len(x), seed=73).batch(128)
        valid = tf.data.Dataset.from_tensor_slices((v, val[1])).batch(128)
        fit(key, model, ds, valid, 35, 0.001 if deep else 0.002, train[1], 0.3)
