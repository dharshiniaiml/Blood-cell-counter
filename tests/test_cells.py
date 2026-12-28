from pathlib import Path

import cv2
import numpy as np
import pytest

from bloodcells.data import CLASSES, HEIGHT, STRIDE, WIDTH, augment, heatmap
from bloodcells.model import Counter, find_peaks

CELLS = np.array([[0, 100, 80, 40, 40], [1, 200, 120, 80, 80], [2, 40, 200, 14, 14]], np.float32)


def test_centres_survive_the_round_trip():
    peaks = find_peaks(heatmap(CELLS), dict.fromkeys(CLASSES, .5))
    for kind, x, y, *_ in CELLS:
        (px, py, score), = peaks[CLASSES[int(kind)]]
        assert abs(px - x) <= STRIDE and abs(py - y) <= STRIDE and score > .99


def test_two_peaks_too_close_count_once():
    maps = np.zeros((HEIGHT // STRIDE, WIDTH // STRIDE, 3), np.float32)
    maps[20, 20, 0], maps[20, 22, 0] = .9, .8
    assert len(find_peaks(maps, dict.fromkeys(CLASSES, .5))["RBC"]) == 1


def test_augmentation_keeps_centres_inside_and_input_unchanged():
    image, before = np.full((HEIGHT, WIDTH, 3), 200, np.uint8), CELLS.copy()
    for seed in range(20):
        _, cells = augment(image, CELLS, np.random.default_rng(seed))
        assert ((cells[:, 1] > 0) & (cells[:, 1] < WIDTH)).all()
    assert np.array_equal(CELLS, before)


@pytest.fixture(scope="module")
def counter():
    return Counter()


def test_sample_has_red_and_white_cells(counter):
    path = sorted((Path(__file__).parent.parent / "samples").glob("*.jpg"))[0]
    cells = counter.count(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
    assert len(cells["RBC"]) > 3 and len(cells["WBC"]) >= 1


def test_blank_image_has_no_white_cells(counter):
    assert not counter.count(np.full((480, 640, 3), 225, np.uint8))["WBC"]


def test_grey_image_is_rejected(counter):
    with pytest.raises(ValueError):
        counter.count(np.zeros((480, 640), np.uint8))
