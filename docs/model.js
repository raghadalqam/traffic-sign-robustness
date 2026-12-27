/* model.js - the research pipeline in plain JavaScript (no library, nothing is sent to a server).
   Images are Uint8 arrays with 32 x 32 x 3 RGB values. */
"use strict";
const SIZE = 32;

/* ---------- degradations: same operations as src/degradations.py ---------- */
function roundEven(v) { const f = Math.floor(v), d = v - f; return d > 0.5 || (d === 0.5 && f % 2) ? f + 1 : f; }

function degrade(img, condition, p, data) {
  const out = new Uint8Array(img.length);
  if (condition === "clean") { out.set(img); return out; }
  if (condition === "dark" || condition === "fog") {
    const f32 = Math.fround, t = f32(p), veil = condition === "fog" ? f32(data.airlight * (1 - p)) : 0;
    for (let i = 0; i < img.length; i++) out[i] = Math.max(0, Math.min(255, roundEven(f32(f32(img[i] * t) + veil))));
    return out;
  }
  const k = data.blurKernels[p.toFixed(1)], r = k.length >> 1;       // fixed-point kernel of OpenCV
  const mirror = i => i < 0 ? -i : i >= SIZE ? 2 * SIZE - 2 - i : i;
  const mid = new Int32Array(img.length);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) for (let c = 0; c < 3; c++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += k[i + r] * img[(y * SIZE + mirror(x + i)) * 3 + c];
    mid[(y * SIZE + x) * 3 + c] = s;
  }
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) for (let c = 0; c < 3; c++) {
    let s = 32768;
    for (let i = -r; i <= r; i++) s += k[i + r] * mid[(mirror(y + i) * SIZE + x) * 3 + c];
    out[(y * SIZE + x) * 3 + c] = s >> 16;
  }
  return out;
}

/* ---------- HOG: 9 bins, 4x4 cells, 2x2 blocks, L2-Hys (as in scikit-image) ---------- */
function hogFeatures(img) {
  const N = SIZE, g = new Float64Array(N * N), hist = new Float64Array(8 * 8 * 9), out = new Float32Array(1764);
  for (let i = 0; i < N * N; i++) g[i] = (img[3 * i] * 9798 + img[3 * i + 1] * 19235 + img[3 * i + 2] * 3735 + 16384) >> 15;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const gy = y > 0 && y < N - 1 ? g[(y + 1) * N + x] - g[(y - 1) * N + x] : 0;
    const gx = x > 0 && x < N - 1 ? g[y * N + x + 1] - g[y * N + x - 1] : 0;
    let a = Math.atan2(gy, gx) * 180 / Math.PI % 180; if (a < 0) a += 180; if (a >= 180) a = 0;
    hist[((y >> 2) * 8 + (x >> 2)) * 9 + Math.floor(a / 20)] += Math.hypot(gx, gy) / 16;
  }
  const b = new Float64Array(36); let n = 0;
  for (let r = 0; r < 7; r++) for (let c = 0; c < 7; c++) {
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) for (let o = 0; o < 9; o++) b[(i * 2 + j) * 9 + o] = hist[((r + i) * 8 + c + j) * 9 + o];
    for (const clip of [true, false]) {
      let s = 1e-10; for (const v of b) s += v * v; s = Math.sqrt(s);
      for (let i = 0; i < 36; i++) b[i] = clip ? Math.min(b[i] / s, 0.2) : b[i] / s;
    }
    out.set(b, n); n += 36;
  }
  return out;
}

function svmScores(img, w) {
  const f = hogFeatures(img), s = new Float64Array(43);
  for (let c = 0; c < 43; c++) { let v = w[43 * 1764 + c]; for (let i = 0; i < 1764; i++) v += f[i] * w[c * 1764 + i]; s[c] = v; }
  return s;
}

/* ---------- small CNN ---------- */
function decodeFloat16(buffer) {
  const h = new Uint16Array(buffer), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const e = (h[i] >> 10) & 31, m = h[i] & 1023, v = e ? Math.pow(2, e - 15) * (1 + m / 1024) : Math.pow(2, -14) * m / 1024;
    f[i] = h[i] & 32768 ? -v : v;
  }
  return f;
}
function unpackCnn(buffer) {
  const f = decodeFloat16(buffer), out = []; let i = 0;
  for (const n of [864, 32, 9216, 32, 18432, 64, 36864, 64, 524288, 128, 5504, 43]) out.push(f.subarray(i, i += n));
  return out;
}
function conv(x, n, cin, cout, w, bias) {
  const out = new Float32Array(n * n * cout), acc = new Float32Array(cout);
  for (let y = 0; y < n; y++) for (let c = 0; c < n; c++) {
    acc.set(bias);
    for (let i = 0; i < 3; i++) { const yy = y + i - 1; if (yy < 0 || yy >= n) continue;
      for (let j = 0; j < 3; j++) { const xx = c + j - 1; if (xx < 0 || xx >= n) continue;
        for (let k = 0; k < cin; k++) {
          const v = x[(yy * n + xx) * cin + k]; if (v === 0) continue;
          const p = ((i * 3 + j) * cin + k) * cout;
          for (let o = 0; o < cout; o++) acc[o] += v * w[p + o];
        } } }
    const q = (y * n + c) * cout;
    for (let o = 0; o < cout; o++) out[q + o] = acc[o] > 0 ? acc[o] : 0;
  }
  return out;
}
function pool(x, n, ch) {
  const m = n / 2, out = new Float32Array(m * m * ch);
  for (let y = 0; y < m; y++) for (let c = 0; c < m; c++) for (let k = 0; k < ch; k++) {
    const a = (2 * y * n + 2 * c) * ch + k, b = a + n * ch;
    out[(y * m + c) * ch + k] = Math.max(x[a], x[a + ch], x[b], x[b + ch]);
  }
  return out;
}
function dense(x, nout, w, bias) {
  const out = Float32Array.from(bias);
  for (let i = 0; i < x.length; i++) { const v = x[i]; if (v !== 0) for (let o = 0; o < nout; o++) out[o] += v * w[i * nout + o]; }
  return out;
}
function cnnProbabilities(img, W) {
  let x = Float32Array.from(img, v => v / 255);
  x = conv(x, 32, 3, 32, W[0], W[1]); x = conv(x, 32, 32, 32, W[2], W[3]); x = pool(x, 32, 32);
  x = conv(x, 16, 32, 64, W[4], W[5]); x = conv(x, 16, 64, 64, W[6], W[7]); x = pool(x, 16, 64);
  x = dense(x, 128, W[8], W[9]).map(v => Math.max(0, v));
  x = dense(x, 43, W[10], W[11]);
  const top = Math.max(...x), e = Array.from(x, v => Math.exp(v - top)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
