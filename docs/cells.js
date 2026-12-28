// Finds cells in the browser. Mirrors bloodcells/model.py.
window.Cells = (() => {
  const NAMES = ["RBC", "WBC", "Platelets"], W = 80, H = 60, STRIDE = 4;
  const GAP = { RBC: 14, WBC: 30, Platelets: 10 };
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

  // Peaks in model pixels (320 x 240): local maxima above the limit, strongest first, not too close.
  function peaks(map, limits) {
    const out = {};
    NAMES.forEach((name, k) => {
      const at = (x, y) => x < 0 || y < 0 || x >= W || y >= H ? -1 : map[(y * W + x) * 3 + k], found = [];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const v = at(x, y);
        if (v < limits[name]) continue;
        let top = true;
        for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) if (at(x + a, y + b) > v) top = false;
        if (top) found.push([(x + .5) * STRIDE, (y + .5) * STRIDE, v]);
      }
      found.sort((a, b) => b[2] - a[2]);
      const kept = [];
      for (const p of found) if (kept.every(q => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= GAP[name] ** 2)) kept.push(p);
      out[name] = kept;
    });
    return out;
  }

  function halfToFloat(half) {
    return Float32Array.from(half, h => {
      const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023;
      return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -24 * f;
    });
  }

  let net;
  // rgb: Float32Array of 240 x 320 x 3 values from 0 to 255. Returns the 60 x 80 x 3 heatmaps.
  async function run(rgb) {
    const tf = window.tf;
    net ||= window.WEIGHTS.map(l => [tf.tensor(halfToFloat(new Uint16Array(bytes(l.k).buffer)), l.shape),
                                     tf.tensor(new Float32Array(bytes(l.b).buffer))]);
    const result = tf.tidy(() => {
      let i = 0;
      const conv = (x, s) => { const [k, b] = net[i++]; return x.conv2d(k, s, "same").add(b); };
      const block = (x, s = 1) => conv(conv(x, s).relu(), 1).relu();
      const double = x => tf.image.resizeBilinear(x, [x.shape[1] * 2, x.shape[2] * 2], false, true);
      const a = block(tf.tensor(rgb, [1, 240, 320, 3]).div(127.5).sub(1), 2);
      const b = block(a, 2), c = block(b, 2), d = block(block(c, 2));
      const e = block(tf.concat([double(d), c], 3));
      return conv(block(tf.concat([double(e), b], 3)), 1).sigmoid();
    });
    const map = await result.data();
    result.dispose();
    return map;
  }
  return { NAMES, bytes, peaks, run };
})();
