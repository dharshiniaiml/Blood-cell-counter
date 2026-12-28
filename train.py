"""Train the network and evaluate it once on the test images. Run: python train.py"""
import json
import sys

import numpy as np

from bloodcells.data import CLASSES, augment, heatmap, names, read
from bloodcells.model import MODEL_PATH, build, find_peaks, focal_loss

EPOCHS, BATCH, SEED = 45, 8, 42


def match(found, truth):
    """Pair each detection with at most one labelled cell whose box contains it."""
    used, hits = set(), 0
    for x, y, _ in found:
        options = [(np.hypot(x - c[1], y - c[2]), i) for i, c in enumerate(truth)
                   if i not in used and abs(x - c[1]) <= c[3] / 2 and abs(y - c[2]) <= c[4] / 2]
        if options:
            used.add(min(options)[1])
            hits += 1
    return hits


def evaluate(maps, cells, thresholds):
    report = {}
    peaks = [find_peaks(m, thresholds) for m in maps]
    for k, name in enumerate(CLASSES):
        truth = [c[c[:, 0] == k] for c in cells]
        found = [p[name] for p in peaks]
        hits = sum(match(f, t) for f, t in zip(found, truth))
        nf, nt = sum(map(len, found)), sum(map(len, truth))
        report[name] = {"labelled": nt, "found": nf, "precision": round(hits / max(nf, 1), 4),
                        "recall": round(hits / max(nt, 1), 4), "f1": round(2 * hits / max(nf + nt, 1), 4),
                        "count_error": round(float(np.mean([abs(len(f) - len(t)) for f, t in zip(found, truth)])), 3)}
    return report


def choose_thresholds(maps, cells):
    """Pick the best F1 threshold per class, using validation images only."""
    best = {}
    for name in CLASSES:
        scores = {t: evaluate(maps, cells, {**dict.fromkeys(CLASSES, .5), name: t})[name]["f1"]
                  for t in np.round(np.arange(.15, .75, .05), 2).tolist()}
        best[name] = max(scores, key=scores.get)
    return best


def main():
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    sets = {s: [read(n) for n in names(s)] for s in ("train", "val", "test")}

    class Batches(keras.utils.PyDataset):
        def __len__(self):
            return len(sets["train"]) // BATCH

        def __init__(self):
            super().__init__()
            self.on_epoch_begin()

        def on_epoch_begin(self):
            self.order = rng.permutation(len(sets["train"]))

        def __getitem__(self, i):
            rows = [augment(*sets["train"][j], rng) for j in self.order[i * BATCH:(i + 1) * BATCH]]
            return np.stack([r[0] for r in rows]).astype(np.float32), np.stack([heatmap(r[1]) for r in rows])

    def arrays(split):
        return np.stack([r[0] for r in sets[split]]).astype(np.float32), [r[1] for r in sets[split]]

    vx, vcells = arrays("val")
    model = build()
    print("parameters", model.count_params())
    steps = len(sets["train"]) // BATCH * EPOCHS
    model.compile(keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(2e-3, steps), weight_decay=1e-4),
                  loss=focal_loss)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    keep = keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True)
    model.fit(Batches(), epochs=EPOCHS, validation_data=(vx, np.stack([heatmap(c) for c in vcells])),
              validation_batch_size=8, callbacks=[keep], verbose=2)
    model = keras.models.load_model(MODEL_PATH, compile=False)
    model.save(MODEL_PATH)  # drop the optimiser state
    thresholds = choose_thresholds(model.predict(vx, verbose=0), vcells)
    (MODEL_PATH.parent / "thresholds.json").write_text(json.dumps(thresholds))

    tx, tcells = arrays("test")
    result = evaluate(model.predict(tx, verbose=0), tcells, thresholds)
    for k, name in enumerate(CLASSES):
        usual = np.median([(c[:, 0] == k).sum() for _, c in sets["train"]])
        result[name]["count_error_if_guessing_usual_count"] = round(
            float(np.mean([abs((c[:, 0] == k).sum() - usual) for c in tcells])), 3)
    report = {"images": {s: len(v) for s, v in sets.items()}, "parameters": model.count_params(),
              "thresholds": thresholds, "test": result}
    with open("reports/metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
