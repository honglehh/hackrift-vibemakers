// Small vector helpers for the recognisers (plain arrays, like the numpy code they replace).

export const sub = (a, b) => a.map((v, i) => v - b[i]);
export const add = (a, b) => a.map((v, i) => v + b[i]);
export const scale = (a, k) => a.map((v) => v * k);
export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
export const norm = (a) => Math.sqrt(dot(a, a));
export const dist = (a, b) => norm(sub(a, b));
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const deg = (r) => (r * 180) / Math.PI;
export const mean = (xs) => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : NaN);
export const sum = (xs) => xs.reduce((s, v) => s + v, 0);

export function median(xs) {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** (63,) flat features -> 21 [x, y, z] points. */
export function pts3(features) {
  const p = [];
  for (let i = 0; i < 21; i++) p.push([features[3 * i], features[3 * i + 1], features[3 * i + 2]]);
  return p;
}

/** numpy.interp: piecewise-linear y(x) at each of xs (xp increasing; clamps at the ends). */
export function interp(xs, xp, fp) {
  const out = new Array(xs.length);
  let j = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i];
    if (x <= xp[0]) { out[i] = fp[0]; continue; }
    if (x >= xp[xp.length - 1]) { out[i] = fp[fp.length - 1]; continue; }
    while (j < xp.length - 2 && xp[j + 1] < x) j++;
    while (j > 0 && xp[j] > x) j--;
    const x0 = xp[j], x1 = xp[j + 1];
    out[i] = x1 === x0 ? fp[j] : fp[j] + ((fp[j + 1] - fp[j]) * (x - x0)) / (x1 - x0);
  }
  return out;
}

export const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => (n === 1 ? a : a + ((b - a) * i) / (n - 1)));

/** numpy.searchsorted(a, v) (side="left") on an increasing array. */
export function searchsorted(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (a[m] < v) lo = m + 1; else hi = m;
  }
  return lo;
}

/** Column k of a list of rows. */
export const col = (rows, k) => rows.map((r) => r[k]);
