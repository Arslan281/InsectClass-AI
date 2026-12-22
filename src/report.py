"""Render the final comparisons from immutable metric artifacts, without running inference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/classifiers_v2"
WORK = ROOT / "experiments/classifiers_v2"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [header, ["---"] + ["---:"]*(len(header)-1), *rows])


def pct(number):
    return f"{number:.2%}"


def delta(a, b):
    return f"{100*(a-b):+.2f}"


def main():
    names = dict(single_layer="Single-Layer ANN", multilayer="MLP", custom_cnn="Custom CNN")
    old = read(ROOT / "models/protected_v1/release.json")
    new = read(OUT / "metrics.json")
    frozen = read(OUT / "frozen.json")
    trials = read(OUT / "trials.json")
    chosen = {item["trial"] for item in frozen["metrics"].values()}
    comparisons, resources, validation, tests = [], [], [], []
    for key, title in names.items():
        a, b = new[key], old["metrics"][key]
        comparisons.append([title, pct(b["accuracy"]), pct(a["accuracy"]), delta(a["accuracy"], b["accuracy"]),
                            pct(b["f1"]), pct(a["f1"]), delta(a["f1"], b["f1"])])
        resources.append([title, f'{a["trainable_parameters"]:,}', f'{a["total_parameters"]:,}',
                          f'{a["train_seconds"]:.1f}', f'{a["median_ms"]:.2f}'])
        tests.append([title] + [pct(a[field]) for field in ("accuracy", "precision", "recall", "f1")])
        for label, item in (("protected", frozen["baselines"][key]), (a.get("trial", "retained"), a["validation"])):
            validation.append([title, label, pct(item["accuracy"]), pct(item["f1"]), pct(item["minority"])])
    lines = ["# InsectClass classifier evaluation", "## Held-out results",
             "The same 7,841 test images were used for each classifier. Differences use unrounded scores in percentage points. The screening gate is evaluated separately.",
             table(["Model", "Prior accuracy", "Accuracy", "Change", "Prior macro F1", "Macro F1", "Change"], comparisons),
             table(["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1"], tests),
             "## Resource use", table(["Model","Trainable","Total","Fit seconds","Median ms/image"], resources),
             "Inference uses one image at a time on CPU, with one warm-up and 25 timed calls. This excludes decoding, screening, shared ANN feature extraction and HTTP. The CNN includes its backbone.",
             f'Shared ANN feature extraction took {read(OUT / "preprocessing.json")["median_ms"]:.2f} ms per image (median). Training caches took {read(WORK / "descriptors.json")["elapsed"]:.1f} seconds for descriptors and {read(WORK / "cache.json")["map_seconds"]:.1f} seconds for frozen maps. Fit times include validation and checkpoints. A fine-tuned transfer model includes the initial head fit.',
             "## Validation", table(["Model","Run","Accuracy","Macro F1","Minority F1"], validation),
             "Minority F1 averages the five least frequent training categories. See the [selection policy and training guide](advanced-training.md)."]
    rows = []
    for run in trials:
        v = run["validation"]
        status = ("Separate experiment" if run["key"] == "hybrid" else "Selected" if run["name"] in chosen
                  else "Lower score" if run["eligible"] else "Failed criteria")
        rows.append([run["name"], run["best_epoch"], pct(v["accuracy"]), pct(v["f1"]),
                     pct(v["minority"]), f'{run["train_seconds"]:.1f}', status])
    lines.append(table(["Trial","Best epoch","Accuracy","Macro F1","Minority F1","Fit s","Outcome"], rows))
    audit = read(OUT / "audit.json")
    lines.extend(["## Partition audit", "Official label sequences matched the prepared arrays. Cross-partition filename and 64 × 64 RGB hash intersections were empty. This check cannot detect near duplicates or establish correctness of the original human annotations.",
                  table(["Split","Samples","Repeated pixels","Conflicting labels"],
                        [[k, audit[k]["count"], audit[k]["duplicate_pixels"], audit[k]["conflicting_labels"]]
                         for k in ("train","val","test")])])
    for key, title in names.items():
        report = read(OUT / f"{key}_report.json")
        before = read(ROOT / f"results/optimized/{key}_report.json")
        rows = []
        for label in old["names"]:
            s = report[label]
            rows.append([label, int(s["support"]), pct(s["precision"]), pct(s["recall"]), pct(s["f1-score"]),
                         delta(s["f1-score"], before[label]["f1-score"])])
        lines.extend(["## " + title, table(["Class","Images","Precision","Recall","F1","F1 change (pp)"], rows),
                      f"![{title} confusion matrix](../results/classifiers_v2/{key}_test_cm.png)"])
    (ROOT / "docs/classifier-results.md").write_text("\n\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
