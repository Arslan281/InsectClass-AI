"""Choose each classifier independently. This module never loads the test set."""
import shutil

from src.stage import BASE, WORK, KEYS, ROOT, digest, setup, metrics, write, read
from src.trials import objective, TRIALS, transfer_model, load
from src.approval import qualifies, load_checked

RELEASE = ROOT / "models/classifiers_v2"
RESULTS = ROOT / "results/classifiers_v2"


def shortlist(score):
    return {k: score[k] for k in ("accuracy", "f1", "minority", "tail")}


def collect():
    trials = []
    for name, recipe in TRIALS.items():
        path = WORK / f"{name}.json"
        if not path.exists():
            continue
        run = read(path)
        if run["recipe"] != list(recipe) or run["sha256"] != digest(WORK / f"{name}.keras"):
            raise ValueError(f"Stale or corrupt experiment: {name}")
        trials.append(run)
    return trials


def select(trials, key, baseline):
    candidates = [r for r in trials if r["key"] == key and qualifies(r["validation"], baseline)]
    return max(candidates, key=lambda r: objective(r["validation"]), default=None)


def main():
    if (RELEASE / "approved.json").exists() or (RESULTS / "frozen.json").exists():
        raise RuntimeError("Immutable release. Use a new release directory for future experiments.")
    RELEASE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    _, (v, labels) = setup()
    old = read(BASE / "release.json")
    trials = collect()
    baselines = {key: shortlist(read(WORK / f"{key}_baseline.json")) for key in KEYS}
    plan = dict(names=old["names"], baselines=baselines, metrics={})
    for key in KEYS:
        choice = select(trials, key, baselines[key])
        if choice is None:
            print("Retained", key)
            continue
        name = choice["name"]
        target = RELEASE / f"{key}_final.keras"
        if name == "transfer":
            transfer_model().save(target)
        else:
            shutil.copyfile(WORK / f"{name}.keras", target)
        kind = "pixels" if key == "custom_cnn" else choice["kind"]
        seconds = choice["train_seconds"]
        if name == "tune":
            seconds += read(WORK / "transfer.json")["train_seconds"]
        info = dict(trial=name, kind=kind, sha256=digest(target), parent_sha256=old["metrics"][key]["sha256"],
                    best_epoch=choice["best_epoch"], train_seconds=seconds,
                    validation=shortlist(choice["validation"]), recipe=choice["recipe"])
        model = load_checked(RELEASE, key, info)
        inputs = v if kind == "pixels" else load("val", kind)
        restored = metrics(labels, model.predict(inputs, batch_size=64, verbose=0).argmax(1))
        if not qualifies(restored, baselines[key]) or abs(objective(restored)-objective(info["validation"])) > .0001:
            raise ValueError(f"Restored {name} failed revalidation")
        info["validation"] = shortlist(restored)
        info["input_size"] = model.input_shape[-1]
        info["architecture"] = {
            "widths": choice["recipe"][2], "activation": choice["recipe"][3],
            "dropout": choice["recipe"][4], "input_dropout": .12 if key == "multilayer" else choice["recipe"][4],
            "transfer": name in ("transfer", "tune"), "fine_tuned": name == "tune"
        }
        plan["metrics"][key] = info
        write(RESULTS / f"{key}_history.json", choice["history"])
        write(RESULTS / f"{key}_validation.json", restored)
        print("Frozen", key, name, info["validation"])
    write(RESULTS / "trials.json", [{k: v for k, v in r.items() if k != "history"} for r in trials])
    write(RESULTS / "frozen.json", plan)


if __name__ == "__main__":
    main()
