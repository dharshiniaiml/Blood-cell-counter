"""Write the files docs/index.html needs, so the real network runs in a browser.

Run after train.py: python export_web.py
"""
import base64
import json
from pathlib import Path

import numpy as np

from bloodcells.data import CLASSES, ROOT, names, read
from bloodcells.model import MODEL_PATH

DOCS = Path(__file__).resolve().parent / "docs"
PHOTOS = ["BloodImage_00366", "BloodImage_00284", "BloodImage_00233", "BloodImage_00319",
          "BloodImage_00021", "BloodImage_00161", "BloodImage_00327", "BloodImage_00016"]


def text(array):
    return base64.b64encode(array.tobytes()).decode()


def export_weights(model):
    """Fold each batch normalisation into the convolution before it. Fewer steps, same answer."""
    layers, i = [], 0
    weighted = [layer for layer in model.layers if layer.weights]
    while i < len(weighted):
        kernel, *bias = (w.numpy() for w in weighted[i].weights)
        if bias:
            bias = bias[0]
            i += 1
        else:
            gamma, beta, mean, var = (w.numpy() for w in weighted[i + 1].weights)
            scale = gamma / np.sqrt(var + weighted[i + 1].epsilon)
            kernel, bias = kernel * scale, beta - mean * scale
            i += 2
        layers.append({"shape": kernel.shape, "k": text(kernel.astype("<f2")), "b": text(bias.astype("<f4"))})
    return layers


def main():
    from tensorflow import keras

    from train import evaluate
    model = keras.models.load_model(MODEL_PATH, compile=False)
    thresholds = json.loads((MODEL_PATH.parent / "thresholds.json").read_text())
    test = names("test")
    rows = [read(n) for n in test]
    maps = model.predict(np.stack([r[0] for r in rows]).astype(np.float32), verbose=0)
    cells = [r[1] for r in rows]
    scores = {name: [] for name in CLASSES}
    for t in np.arange(.10, .81, .05).round(2).tolist():
        for name, r in evaluate(maps, cells, dict.fromkeys(CLASSES, t)).items():
            scores[name].append([t, r["found"], r["precision"], r["recall"], r["f1"], r["count_error"]])
    photos = []
    for n in PHOTOS:
        i = test.index(n)
        photos.append({"src": "data:image/jpeg;base64," + base64.b64encode((ROOT / "JPEGImages" / f"{n}.jpg").read_bytes()).decode(),
                       "map": text((maps[i] * 255).round().astype(np.uint8)),
                       "cells": [[int(c[0]), *(round(float(v), 1) for v in c[1:])] for c in cells[i]]})
    DOCS.mkdir(exist_ok=True)
    data = {"photos": photos, "thresholds": thresholds, "scores": scores, "tested": len(test),
            "labelled": {name: int(sum((c[:, 0] == k).sum() for c in cells)) for k, name in enumerate(CLASSES)}}
    (DOCS / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    (DOCS / "weights.js").write_text("window.WEIGHTS = " + json.dumps(export_weights(model), separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
