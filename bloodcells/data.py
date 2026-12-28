"""Download microscope images and turn box labels into training targets."""
import io
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SOURCE = "https://codeload.github.com/Shenggan/BCCD_Dataset/zip/refs/heads/master"
ROOT = DATA_DIR / "BCCD_Dataset-master" / "BCCD"
CLASSES = ["RBC", "WBC", "Platelets"]
WIDTH, HEIGHT = 320, 240  # model input size
STRIDE = 4                # one output cell covers 4 x 4 input pixels


def download():
    if not ROOT.exists():
        print("Downloading blood cell images")
        with urllib.request.urlopen(SOURCE) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR)


def names(split):
    download()
    return (ROOT / "ImageSets" / "Main" / f"{split}.txt").read_text().split()


def read(name):
    """Return an RGB image at model size and its cells as (class, x, y, width, height)."""
    image = cv2.cvtColor(cv2.imread(str(ROOT / "JPEGImages" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
    sx, sy = WIDTH / image.shape[1], HEIGHT / image.shape[0]
    cells = []
    for item in ET.parse(ROOT / "Annotations" / f"{name}.xml").getroot().iter("object"):
        x1, y1, x2, y2 = (float(item.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            cells.append((CLASSES.index(item.find("name").text), (x1 + x2) / 2 * sx,
                          (y1 + y2) / 2 * sy, (x2 - x1) * sx, (y2 - y1) * sy))
    small = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return small, np.array(cells, np.float32).reshape(-1, 5)


def heatmap(cells):
    """Draw a soft peak at the centre of every cell, on one layer per class."""
    h, w = HEIGHT // STRIDE, WIDTH // STRIDE
    target = np.zeros((h, w, len(CLASSES)), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for kind, x, y, bw, bh in cells:
        cx = min(int(x / STRIDE), w - 1)
        cy = min(int(y / STRIDE), h - 1)
        sigma = max((bw + bh) / 2 / STRIDE / 10, 0.8)
        peak = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        target[..., int(kind)] = np.maximum(target[..., int(kind)], peak)
    return target


def augment(image, cells, rng):
    image, cells = image.copy(), cells.copy()
    if rng.random() < 0.5:
        image, cells[:, 1] = image[:, ::-1], WIDTH - 1 - cells[:, 1]
    if rng.random() < 0.5:
        image, cells[:, 2] = image[::-1], HEIGHT - 1 - cells[:, 2]
    scale = rng.uniform(0.85, 1.15)
    dx, dy = rng.uniform(-20, 20, 2)
    m = np.array([[scale, 0, WIDTH / 2 * (1 - scale) + dx], [0, scale, HEIGHT / 2 * (1 - scale) + dy]], np.float32)
    image = cv2.warpAffine(np.ascontiguousarray(image), m, (WIDTH, HEIGHT), borderMode=cv2.BORDER_CONSTANT,
                           borderValue=tuple(float(v) for v in np.median(image, axis=(0, 1))))
    cells[:, 1] = cells[:, 1] * scale + m[0, 2]
    cells[:, 2] = cells[:, 2] * scale + m[1, 2]
    cells[:, 3:] *= scale
    inside = (cells[:, 1] > 0) & (cells[:, 1] < WIDTH) & (cells[:, 2] > 0) & (cells[:, 2] < HEIGHT)
    colour = image.astype(np.float32) * rng.uniform(0.9, 1.1, 3) * rng.uniform(0.85, 1.15)
    return colour.clip(0, 255), cells[inside]
