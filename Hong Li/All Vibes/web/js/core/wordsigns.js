// ASL word signs (asl/wordsigns.py): the 50 signs, the handshape descriptor and the whole-movement
// recogniser. The sign definitions and templates come from data/wordsigns.json (exported from Python).
import { prefs, cfg } from "./settings.js";
import { signerMirror } from "./dynamic.js";
import { clip, cross, deg, interp, linspace, mean, median, norm, searchsorted, sub } from "./vec.js";

export const WS = { signs: [], byId: {}, trained: {}, thresholds: {}, places: {}, consts: {} };

export function setWordSignData(data) {
  WS.signs = data.signs;
  WS.byId = Object.fromEntries(data.signs.map((s) => [s.id, s]));
  WS.trained = data.trained || {};
  WS.thresholds = data.thresholds || {};
  WS.places = data.places;
  WS.consts = data.consts;
}

export const isWordSign = (id) => typeof id === "string" && id.length > 1 && id !== cfg.NONE_LABEL;
export const display = (id) => id.replace(/-/g, " ");
export const spelling = (word) => [...word.toUpperCase()].filter((c) => c >= "A" && c <= "Z");

// ---- handshape descriptor --------------------------------------------------------------------
const CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const P = (f, i) => [f[3 * i], f[3 * i + 1], f[3 * i + 2]];

export function descriptor(f) {
  const W = WS.consts.DESC_W;
  const palm = norm(sub(P(f, 9), P(f, 0))) || 1;
  const out = [];
  for (const ch of CHAINS) {
    let bones = 0;
    for (let i = 1; i < ch.length; i++) bones += norm(sub(P(f, ch[i]), P(f, ch[i - 1])));
    out.push(norm(sub(P(f, ch[ch.length - 1]), P(f, ch[0]))) / Math.max(bones, 1e-6));
  }
  out.push(Math.min(norm(sub(P(f, 4), P(f, 8))) / palm, 1.5));
  out.push(Math.min(norm(sub(P(f, 4), P(f, 12))) / palm, 1.5));
  const a = sub(P(f, 8), P(f, 5)), b = sub(P(f, 12), P(f, 9));
  const c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / Math.max(norm(a) * norm(b), 1e-6);
  out.push(deg(Math.acos(clip(c, -1, 1))) / 45);
  const d = sub(P(f, 9), P(f, 0)).slice(0, 2);
  const dn = Math.max(Math.hypot(d[0], d[1]), 1e-6);
  out.push(d[0] / dn, d[1] / dn);
  const n = cross(sub(P(f, 5), P(f, 0)), sub(P(f, 17), P(f, 0)));
  const nn = Math.max(norm(n), 1e-6);
  out.push(n[0] / nn, n[1] / nn, n[2] / nn);
  return out.map((v, i) => v * W[i]);
}

// ---- templates ---------------------------------------------------------------------------------
function timeResample(t, desc, pos, n) {
  const grid = linspace(t[0], t[t.length - 1], n);
  const dcols = desc[0].map((_, k) => interp(grid, t, desc.map((r) => r[k])));
  const d = grid.map((_, i) => dcols.map((c) => c[i]));
  const px = interp(grid, t, pos.map((p) => p[0])), py = interp(grid, t, pos.map((p) => p[1]));
  return [d, px.map((x, i) => [x, py[i]])];
}

const tmpl = (j) => ({ desc: j.desc, path: j.path, duration: j.dur, place_y: j.place, source: j.source });

/** Template from one of your recordings (frames {t, f, x, y, s, cy}): trimmed to where the hand signs. */
export function clipTemplate(frames, mirrorX = false) {
  const fr = frames.filter((f) => f.f && f.f.length);
  if (fr.length < 6) return null;
  const K = WS.consts.K;
  let t = fr.map((f) => f.t);
  const scale = median(fr.map((f) => f.s)) || 1;
  let pos = fr.map((f) => [(mirrorX ? -f.x : f.x) / scale, f.y / scale]);
  const cum = [0];
  for (let i = 1; i < pos.length; i++) cum.push(cum[i - 1] + Math.hypot(pos[i][0] - pos[i - 1][0], pos[i][1] - pos[i - 1][1]));
  const total = cum[cum.length - 1];
  let lo, hi;
  if (total > 0.3) {
    lo = t[searchsorted(cum, 0.05 * total)] - 0.15;
    hi = t[Math.min(t.length - 1, searchsorted(cum, 0.95 * total))] + 0.15;
  } else {
    const mid = (t[0] + t[t.length - 1]) / 2;
    lo = mid - 0.5; hi = mid + 0.5;
  }
  let keep = t.map((v) => v >= lo && v <= hi);
  if (keep.filter(Boolean).length < 4) keep = keep.map(() => true);
  const idx = keep.map((k, i) => (k ? i : -1)).filter((i) => i >= 0);
  t = idx.map((i) => fr[i].t);
  pos = idx.map((i) => pos[i]);
  const head = idx.slice(0, Math.max(2, Math.floor(idx.length / 3)));
  const cy = mean(head.map((i) => fr[i].cy ?? 0.5));
  const [desc, path] = timeResample(t, idx.map((i) => descriptor(fr[i].f)), pos, K);
  return { desc, path, duration: Math.max(0.4, t[t.length - 1] - t[0]), place_y: cy, source: "yours" };
}

/** DTW in a band: mean distance between two (K, d) handshape sequences, lined up in time. */
export function warped(a, b, band = WS.consts.WARP_BAND ?? 3) {
  const n = a.length, m = b.length;
  const acc = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(Infinity));
  acc[0][0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = Math.max(1, i - band); j <= Math.min(m, i + band); j++) {
      const ai = a[i - 1], bj = b[j - 1];
      let c = 0;
      for (let k = 0; k < ai.length; k++) { const d = ai[k] - bj[k]; c += d * d; }
      c = Math.sqrt(c);
      acc[i][j] = Math.min(acc[i - 1][j - 1] + 2 * c, acc[i - 1][j] + c, acc[i][j - 1] + c);
    }
  }
  return acc[n][m] / (n + m);
}

function extent(path) {
  const mx = mean(path.map((p) => p[0])), my = mean(path.map((p) => p[1]));
  const c = path.map(([x, y]) => [x - mx, y - my]);
  const ext = Math.max(Math.max(...c.map((p) => p[0])) - Math.min(...c.map((p) => p[0])),
    Math.max(...c.map((p) => p[1])) - Math.min(...c.map((p) => p[1])));
  return [c, ext];
}

/** Score 0..1 of one resampled window against one template (compare_many, one row). */
export function compare(desc, path, cy, tm) {
  const shapeD = warped(desc, tm.desc) / WS.consts.SHAPE_SCALE;
  const [c, extC] = extent(path);
  const [q, extT] = extent(tm.path);
  const held = extT < 0.25;
  const wm = held ? 0.5 : extT >= 0.6 ? 0.5 : 0.3;
  let motionD;
  if (held) motionD = Math.max(0, extC - 0.35) / 0.6;
  else if (extC < Math.max(0.2, 0.3 * extT)) motionD = 1;
  else {
    const ec = Math.max(extC, 1e-6), et = Math.max(extT, 1e-6);
    const shapeOfMove = mean(c.map((p, i) => Math.hypot(p[0] / ec - q[i][0] / et, p[1] / ec - q[i][1] / et))) / 0.45;
    motionD = shapeOfMove + 0.5 * (extC > 3.5 * extT ? 1 : 0);
  }
  const tol = tm.source === "yours" ? 0.12 : 0.2;
  const placeD = tm.place_y == null || cy == null || Number.isNaN(cy) ? 0
    : Math.max(0, Math.abs(cy - tm.place_y) - tol) / 0.2;
  const score = 1 - 0.6 * shapeD - wm * Math.min(motionD, 1.5) - 0.3 * Math.min(placeD, 1.5);
  return clip(score, 0, 1);
}

export function thresholdFor(id) {
  return prefs.word_trained ? (WS.thresholds[id] ?? WS.consts.MATCH_THRESHOLD) : WS.consts.MATCH_THRESHOLD;
}

// ---- live recogniser ------------------------------------------------------------------------------
export class WordSignRecognizer {
  constructor(clips = {}, history = 3.0) {
    this.history = history;
    this.frames = [];
    this.lastScore = [null, 0];
    this.setClips(clips);
  }

  /** (Re)build templates: built-in + trained + one per recording of yours. */
  setClips(clips) {
    this.clips = clips || {};
    this.templates = {};
    for (const s of WS.signs) this.templates[s.id] = [tmpl(s.template)];
    if (prefs.word_trained) {
      for (const [sid, list] of Object.entries(WS.trained)) {
        if (this.templates[sid]) this.templates[sid] = this.templates[sid].concat(list.map(tmpl));
      }
    }
    for (const [sid, recs] of Object.entries(this.clips)) {
      if (!this.templates[sid]) continue;
      for (const rec of recs) {
        const tm = clipTemplate(rec);
        if (tm) this.templates[sid].push(tm);
      }
    }
  }

  reset() { this.frames = []; }

  /** One frame as stored in a recording: wrist in the signer's view, hand size, height in the picture. */
  static measure(raw, features, handedness, t, frameH = null, pixels = null) {
    const pts = (pixels || raw).map((p) => [p[0], p[1]]);
    let scale = 0;
    for (const p of pts) scale = Math.max(scale, Math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]));
    scale = scale || 1;
    let x = pts[0][0];
    const y = pts[0][1];
    if (signerMirror(handedness)) x = -x;
    const cy = pixels && frameH ? mean(pixels.map((p) => p[1])) / frameH : mean(raw.map((p) => p[1]));
    return { t, f: Array.from(features), x, y, s: scale, cy };
  }

  update(raw, features, handedness, t, frameH = null, pixels = null, both = false) {
    const m = WordSignRecognizer.measure(raw, features, handedness, t, frameH, pixels);
    if (this.frames.length && t - this.frames[this.frames.length - 1].t > 0.4) this.frames = [];
    this.frames.push({ t, desc: descriptor(features), x: m.x, y: m.y, s: m.s, cy: m.cy, both: !!both });
    while (this.frames.length && t - this.frames[0].t > this.history) this.frames.shift();
    return m;
  }

  markGap(t) {
    if (this.frames.length && t - this.frames[this.frames.length - 1].t > 0.4) this.frames = [];
  }

  windows() {
    const fr = this.frames;
    if (fr.length < 5) return [];
    const K = WS.consts.K;
    const now = fr[fr.length - 1].t;
    const t = fr.map((f) => f.t);
    const scale = median(fr.map((f) => f.s)) || 1;
    const pos = fr.map((f) => [f.x / scale, f.y / scale]);
    const out = [];
    for (const dur of WS.consts.WINDOWS) {
      const i = searchsorted(t, now - dur);
      if (i === 0 && t[0] > now - 0.85 * dur) break;
      if (t.length - i < 5) continue;
      const [d, p] = timeResample(t.slice(i), fr.slice(i).map((f) => f.desc), pos.slice(i), K);
      const head = fr.slice(i, i + Math.max(2, Math.floor((t.length - i) / 3)));
      out.push({ dur, desc: d, path: p, cy: mean(head.map((f) => f.cy)), both: mean(fr.slice(i).map((f) => (f.both ? 1 : 0))) });
    }
    return out;
  }

  hasYours(id) { return (this.templates[id] || []).some((tm) => tm.source === "yours"); }

  /** Best match per sign; source "yours" uses only your recordings. */
  scores(ids = null, source = null) {
    const wins = this.windows();
    ids = ids || Object.keys(this.templates);
    const res = Object.fromEntries(ids.map((id) => [id, 0]));
    if (!wins.length) return res;
    for (const sid of ids) {
      const sign = WS.byId[sid];
      for (const tm of this.templates[sid] || []) {
        if (source && tm.source !== source) continue;
        for (const w of wins) {
          if (!(0.55 * tm.duration <= w.dur && w.dur <= 1.8 * tm.duration + 0.2)) continue;
          let v = compare(w.desc, w.path, w.cy, tm);
          if (sign && sign.two && v > 0.3) v = Math.min(1, v + WS.consts.BOTH_BONUS * Math.min(1, w.both / 0.6));
          if (v > res[sid]) res[sid] = v;
        }
      }
    }
    return res;
  }

  detect(target, threshold = null, source = null) {
    if (!this.templates[target]) return null;
    threshold = threshold ?? thresholdFor(target);
    const sc = this.scores([target], source)[target];
    this.lastScore = [target, sc];
    if (sc >= threshold) { this.reset(); return { letter: target, score: sc }; }
    return null;
  }
}

/** Word signs from both hands: the signing hand (main) and the other one; a sign's score is the better. */
export class PairedWordSigns {
  constructor(clips = {}, history = 3.0) {
    this.main = new WordSignRecognizer(clips, history);
    this.other = new WordSignRecognizer({}, history);
    this.other.templates = this.main.templates;
    this.lastScore = [null, 0];
  }
  get frames() { return this.main.frames; }
  get templates() { return this.main.templates; }
  setClips(clips) { this.main.setClips(clips); this.other.templates = this.main.templates; }
  hasYours(id) { return this.main.hasYours(id); }
  reset() { this.main.reset(); this.other.reset(); }
  swap() { [this.main.frames, this.other.frames] = [this.other.frames, this.main.frames]; }
  markGap(t) { this.main.markGap(t); this.other.markGap(t); }

  update(raw, features, handedness, t, frameH = null, pixels = null, otherHand = null) {
    const m = this.main.update(raw, features, handedness, t, frameH, pixels, !!otherHand);
    if (otherHand) {
      this.other.update(otherHand.raw, otherHand.features, otherHand.handedness, t, frameH, otherHand.pixels, true);
    } else this.other.markGap(t);
    return m;
  }

  scores(ids = null, source = null) {
    const res = this.main.scores(ids, source);
    if (this.other.frames.length >= 5) {
      for (const [sid, sc] of Object.entries(this.other.scores(ids, source))) res[sid] = Math.max(res[sid] ?? 0, sc);
    }
    return res;
  }

  detect(target, threshold = null, source = null) {
    if (!this.templates[target]) return null;
    threshold = threshold ?? thresholdFor(target);
    const sc = this.scores([target], source)[target];
    this.lastScore = [target, sc];
    if (sc >= threshold) { this.reset(); return { letter: target, score: sc }; }
    return null;
  }
}
