// J and Z drawn in the air (asl/dynamic.py). Each letter: idle -> arming (handshape held still)
// -> drawing; the fingertip path is smoothed, resampled and compared with a template stroke,
// in the SIGNER's point of view.
import { cfg } from "./settings.js";
import { fingerExtension } from "./features.js";
import { clip, interp, linspace, mean, median, norm } from "./vec.js";

function resample(path, n = 64) {
  const seg = [];
  for (let i = 1; i < path.length; i++) seg.push(Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
  const total = seg.reduce((s, v) => s + v, 0);
  if (total < 1e-9) return Array.from({ length: n }, () => [...path[0]]);
  const cum = [0];
  for (const s of seg) cum.push(cum[cum.length - 1] + s);
  const t = linspace(0, total, n);
  const xs = interp(t, cum, path.map((p) => p[0])), ys = interp(t, cum, path.map((p) => p[1]));
  return xs.map((x, i) => [x, ys[i]]);
}

/** Moving average (k = 3, edges repeated): removes tracking jitter. */
export function smooth(path, k = 3) {
  if (path.length <= k) return path;
  const h = k >> 1;
  const pad = [...Array(h).fill(path[0]), ...path, ...Array(h).fill(path[path.length - 1])];
  const out = [];
  for (let i = 0; i < path.length; i++) {
    let x = 0, y = 0;
    for (let j = 0; j < k; j++) { x += pad[i + j][0]; y += pad[i + j][1]; }
    out.push([x / k, y / k]);
  }
  return out;
}

/** Centre and scale into a unit box, each axis separately (the smaller one at most 3x). */
function normalizeShape(path) {
  const mx = mean(path.map((p) => p[0])), my = mean(path.map((p) => p[1]));
  const p = path.map(([x, y]) => [x - mx, y - my]);
  const span = [0, 1].map((k) => Math.max(...p.map((q) => q[k])) - Math.min(...p.map((q) => q[k])));
  const big = Math.max(...span);
  if (big < 1e-9) return p;
  const d = span.map((s) => Math.max(s, big / 3));
  return p.map(([x, y]) => [x / d[0], y / d[1]]);
}

const template = (points) => normalizeShape(resample(points));
const J_POINTS = [[0, 0], [0, 0.45], [0, 0.8]].concat(
  linspace(0, Math.PI, 8).map((a) => [-0.25 + 0.25 * Math.cos(a), 0.8 + 0.25 * Math.sin(a)]));
const Z_POINTS = [[0, 0], [1, 0], [0, 1], [1, 1]];
export const TEMPLATES = { J: template(J_POINTS), Z: template(Z_POINTS) };
export const TRACKED_TIP = { J: 20, Z: 8 };
const SCORE_SCALE = 0.4;

export function handshapeOk(letter, [index, middle, ring, pinky]) {
  if (letter === "Z") return index && !ring && !pinky;
  if (letter === "J") return pinky && !index && !middle;
  return false;
}

/** Flip x into the signer's view? (camera mirroring, REVERSE_STROKES and left hands) */
export function signerMirror(handedness) {
  const left = String(handedness).toLowerCase().startsWith("l");
  let unmirrored = !cfg.FLIP_CAMERA;
  if (cfg.REVERSE_STROKES) unmirrored = !unmirrored;
  return unmirrored !== left;
}

class Track {
  constructor() { this.disarm(); }
  disarm() { this.arming = []; this.armed_at = null; this.frames = []; this.lost_since = null; }
}

export class DynamicRecognizer {
  constructor() { this.tracks = { J: new Track(), Z: new Track() }; }

  reset() { for (const tr of Object.values(this.tracks)) tr.disarm(); }

  /** raw: 21 [x,y,z] aspect-corrected; features: 63 normalised; pixels: 21 [x,y] (optional). */
  update(raw, features, handedness, t, pixels = null) {
    const pts = raw.map((p) => [p[0], p[1]]);
    let scale = 0;
    for (const p of pts) scale = Math.max(scale, Math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]));
    scale = scale || 1;
    if (signerMirror(handedness)) for (const p of pts) p[0] = -p[0];
    const ext = fingerExtension(features);
    for (const [letter, tr] of Object.entries(this.tracks)) {
      const i = TRACKED_TIP[letter];
      const ok = handshapeOk(letter, ext);
      const frame = { t, tip: pts[i], scale, px: pixels ? [pixels[i][0], pixels[i][1]] : null };
      if (tr.armed_at === null) this.updateArming(tr, ok, frame);
      else if (ok) { tr.lost_since = null; tr.frames.push(frame); }
      else {
        this.lost(tr, t);
        if (tr.armed_at !== null) tr.frames.push(frame);
      }
      while (tr.frames.length && t - tr.frames[0].t > cfg.DYNAMIC_MAX_STROKE_SECONDS) tr.frames.shift();
    }
  }

  updateArming(tr, ok, frame) {
    if (!ok) { tr.arming = []; return; }
    tr.arming.push([frame.t, [frame.tip[0] / frame.scale, frame.tip[1] / frame.scale], frame]);
    while (tr.arming.length && frame.t - tr.arming[0][0] > cfg.DYNAMIC_ARM_SECONDS) tr.arming.shift();
    const held = frame.t - tr.arming[0][0];
    const tips = tr.arming.map((a) => a[1]);
    const mx = mean(tips.map((p) => p[0])), my = mean(tips.map((p) => p[1]));
    const drift = tips.length ? Math.max(...tips.map((p) => Math.hypot(p[0] - mx, p[1] - my))) : 0;
    if (drift > cfg.DYNAMIC_ARM_STILLNESS) { tr.arming = tr.arming.slice(-1); return; }
    if (held >= cfg.DYNAMIC_ARM_SECONDS * 0.95) {
      tr.armed_at = frame.t;
      tr.frames = [frame];
      tr.arming = [];
    }
  }

  lost(tr, t) {
    if (tr.armed_at === null) { tr.arming = []; return; }
    tr.lost_since = tr.lost_since || t;
    if (t - tr.lost_since > cfg.DYNAMIC_GRACE_SECONDS) tr.disarm();
  }

  markGap(t) { for (const tr of Object.values(this.tracks)) this.lost(tr, t); }

  match(letter) {
    const frames = this.tracks[letter].frames;
    const n = frames.length;
    if (n < cfg.DYNAMIC_MIN_FRAMES) return 0;
    const scale = median(frames.map((f) => f.scale));
    const full = frames.map((f) => [f.tip[0] / scale, f.tip[1] / scale]);
    let best = 0;
    const step = Math.max(1, Math.floor(n / 15));
    for (let start = 0; start <= n - cfg.DYNAMIC_MIN_FRAMES; start += step) {
      const path = full.slice(start);
      let length = 0;
      for (let i = 1; i < path.length; i++) length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
      if (length < cfg.DYNAMIC_MIN_PATH) break;
      const cand = normalizeShape(resample(smooth(path)));
      const tpl = TEMPLATES[letter];
      const d = mean(cand.map((p, i) => norm([p[0] - tpl[i][0], p[1] - tpl[i][1]])));
      best = Math.max(best, 1 - d / SCORE_SCALE);
    }
    return clip(best, 0, 1);
  }

  scores() { return { J: this.match("J"), Z: this.match("Z") }; }

  detect() {
    const s = this.scores();
    const letter = s.J >= s.Z ? "J" : "Z";
    if (s[letter] >= cfg.DYNAMIC_MATCH_THRESHOLD) { this.reset(); return { letter, score: s[letter] }; }
    return null;
  }

  /** ['idle'|'arming'|'drawing', arming progress 0..1] */
  state(letter) {
    const tr = this.tracks[letter];
    if (tr.armed_at !== null) return ["drawing", 1];
    if (tr.arming.length) {
      const held = tr.arming[tr.arming.length - 1][0] - tr.arming[0][0];
      return ["arming", Math.min(1, held / cfg.DYNAMIC_ARM_SECONDS)];
    }
    return ["idle", 0];
  }

  trail(letter) { return this.tracks[letter].frames.filter((f) => f.px).map((f) => f.px); }
}
