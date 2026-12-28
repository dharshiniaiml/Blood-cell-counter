"""A small network that marks the centre of each cell, and the counting code around it."""
from pathlib import Path

import cv2
import numpy as np

from .data import CLASSES, HEIGHT, STRIDE, WIDTH

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "cells.keras"
# Closest two peaks of one class may be, in input pixels.
MIN_GAP = {"RBC": 14, "WBC": 30, "Platelets": 10}


def build():
    from tensorflow import keras
    from tensorflow.keras import layers as L

    def block(x, filters, stride=1):
        for s in (stride, 1):
            x = L.Conv2D(filters, 3, strides=s, padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.ReLU()(x)
        return x

    image = keras.Input((HEIGHT, WIDTH, 3))
    x = L.Rescaling(1 / 127.5, offset=-1)(image)
    a = block(x, 16, 2)     # 1/2 size
    b = block(a, 32, 2)     # 1/4
    c = block(b, 64, 2)     # 1/8
    d = block(c, 128, 2)    # 1/16
    d = block(L.Dropout(0.2)(d), 128)
    up = L.UpSampling2D(interpolation="bilinear")(d)
    up = block(L.Concatenate()([up, c]), 64)
    up = L.UpSampling2D(interpolation="bilinear")(up)
    up = block(L.Concatenate()([up, b]), 48)
    out = L.Conv2D(len(CLASSES), 1, activation="sigmoid", dtype="float32",
                   bias_initializer=keras.initializers.Constant(-4.0))(up)
    return keras.Model(image, out)


def focal_loss(target, predicted):
    """Focus on cell centres, which are rare compared with background."""
    import tensorflow as tf
    p = tf.clip_by_value(predicted, 1e-5, 1 - 1e-5)
    centre = tf.cast(target > 0.999, tf.float32)
    found = centre * (1 - p) ** 2 * tf.math.log(p)
    empty = (1 - centre) * (1 - target) ** 4 * p ** 2 * tf.math.log(1 - p)
    return -tf.reduce_sum(found + empty) / tf.maximum(tf.reduce_sum(centre), 1.0)


def find_peaks(maps, thresholds):
    """Return {class: [(x, y, score)]} in model input pixels."""
    result = {}
    for k, name in enumerate(CLASSES):
        layer = maps[..., k]
        local_max = layer == cv2.dilate(layer, np.ones((3, 3), np.uint8))
        ys, xs = np.where(local_max & (layer >= thresholds[name]))
        points = sorted(((float((x + .5) * STRIDE), float((y + .5) * STRIDE), float(layer[y, x]))
                         for y, x in zip(ys, xs)), key=lambda p: -p[2])
        kept = []
        for p in points:
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= MIN_GAP[name] ** 2 for q in kept):
                kept.append(p)
        result[name] = kept
    return result


class Counter:
    def __init__(self, path=MODEL_PATH):
        import json
        from tensorflow import keras
        self.model = keras.models.load_model(path, compile=False)
        self.thresholds = json.loads((Path(path).parent / "thresholds.json").read_text())

    def count(self, image):
        """Take an RGB image. Return its cells in the image's own pixels."""
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 100:
            raise ValueError("Use a colour image at least 100 pixels wide and tall")
        small = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
        maps = self.model(small[None], training=False).numpy()[0]
        sx, sy = image.shape[1] / WIDTH, image.shape[0] / HEIGHT
        return {name: [(x * sx, y * sy, s) for x, y, s in cells]
                for name, cells in find_peaks(maps, self.thresholds).items()}


COLOURS = {"RBC": (190, 40, 40), "WBC": (40, 60, 200), "Platelets": (0, 130, 90)}


def draw(image, cells):
    out = image.copy()
    r = max(image.shape[1] // 80, 4)
    for name, points in cells.items():
        for x, y, _ in points:
            cv2.circle(out, (int(x), int(y)), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), r, COLOURS[name], -1, cv2.LINE_AA)
    return out
