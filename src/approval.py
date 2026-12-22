"""Shared release policy. No experimental file paths are accepted by inference."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
KEYS = ("single_layer", "multilayer", "custom_cnn")
SHAPES = {"original": (610,), "compact": (1186,), "extended": (1954,), "pixels": (64, 64, 3)}


def qualifies(a, b):
    return (a["accuracy"] >= b["accuracy"] + .002 and a["f1"] >= b["f1"] + .002
            and a["minority"] >= b["minority"]
            and min(x-y for x, y in zip(a["tail"], b["tail"], strict=True)) >= -.05)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_checked(folder, key, info):
    path = folder / f"{key}_final.keras"
    if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch for {key}")
    kind = info.get("kind", "pixels" if key == "custom_cnn" else "original")
    shape = SHAPES[kind]
    if (kind == "pixels") != (key == "custom_cnn"):
        raise ValueError("Wrong feature pipeline")
    model = keras.models.load_model(path, compile=False)
    if model.input_shape != (None, *shape) or model.output_shape != (None, 15):
        raise ValueError(f"Invalid shape for {key}")
    out = model(np.zeros((1, *shape), np.float32), training=False).numpy()[0]
    if np.any(out < 0) or not np.isclose(out.sum(), 1):
        raise ValueError(f"Invalid output for {key}")
    return model


def load_approved(names, root=MODELS):
    import logging

    fallback = root / "protected_v1"
    old = read(fallback / "release.json")
    if names != old["names"]:
        raise RuntimeError("Mapping mismatch")
    current = root / "classifiers_v2"
    try:
        approved = read(current / "approved.json")
        if approved["names"] != names:
            raise ValueError("Mapping mismatch")
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("No valid v2 manifest. Restoring protected classifiers")
        approved = {}
    models, metrics = {}, {}
    for key in KEYS:
        previous = old["metrics"][key]
        try:
            info = approved.get("metrics", {}).get(key)
            if info is not None:
                if info["parent_sha256"] != previous["sha256"] or not qualifies(
                        info["validation"], approved["baselines"][key]):
                    raise ValueError("Validation or parent check failed")
                models[key] = load_checked(current, key, info)
                metrics[key] = info
                continue
        except Exception:
            logging.exception("Cannot use %s. Restoring its protected checkpoint", key)
        models[key] = load_checked(fallback, key, previous)
        metrics[key] = previous
    return models, dict(names=names, metrics=metrics)
