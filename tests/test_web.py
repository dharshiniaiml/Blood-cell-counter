"""The web page must find the same cells as the Python model."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bloodcells.data import CLASSES, HEIGHT, WIDTH
from bloodcells.model import Counter, find_peaks

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_network_matches_python():
    import cv2
    counter = Counter()
    photo = cv2.cvtColor(cv2.imread(str(ROOT / "samples" / "sample_1.jpg")), cv2.COLOR_BGR2RGB)
    small = cv2.resize(photo, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    expected = counter.model(small[None], training=False).numpy()[0]
    code = f"""
      global.window = global; const d = {json.dumps(str(ROOT / 'docs'))};
      window.tf = require(d + '/vendor/tf.min.js'); require(d + '/weights.js'); require(d + '/cells.js');
      const rgb = Float32Array.from(JSON.parse(require('fs').readFileSync(0)));
      tf.setBackend('cpu').then(() => Cells.run(rgb)).then(m => console.log(JSON.stringify(
        {{map: Array.from(m), peaks: Cells.peaks(m, {json.dumps(counter.thresholds)})}})));"""
    run = subprocess.run(["node", "-e", code], input=json.dumps(small.ravel().tolist()),
                         capture_output=True, text=True, check=True)
    result = json.loads(run.stdout.strip().splitlines()[-1])
    assert np.abs(np.array(result["map"]).reshape(expected.shape) - expected).max() < 0.01
    python = find_peaks(expected, counter.thresholds)
    assert {k: len(v) for k, v in result["peaks"].items()} == {k: len(python[k]) for k in CLASSES}
