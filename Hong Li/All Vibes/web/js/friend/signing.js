// The Digital Friend's signing (friend/signing.py): two hands and arms animated through a phrase.
// The hand poses of every sign come precomputed from Python (data/friend.json "layouts"); this file does
// the timing, the blending between poses and the arm geometry.
import { DATA } from "../core/data.js";

export const FR = { consts: {}, body: {}, place: {}, push: {}, rest: null, layouts: {}, script: null, spellWords: [] };

export function setFriendData(d) {
  FR.consts = d.consts; FR.body = d.body; FR.place = d.place_xy; FR.push = d.push; FR.rest = d.rest;
  FR.layouts = d.layouts; FR.script = d.script; FR.spellWords = d.spell_words;
  FR.byId = Object.fromEntries(Object.entries(d.layouts).map(([w, l]) => [l.id, w]));
}

export const SIGN_WORDS = () => FR.layouts;           // "THANK YOU" -> layout (id, difficulty, ...)
export const spelling = (word) => [...String(word || "").toUpperCase()].filter((c) => c >= "A" && c <= "Z");

const smooth = (k) => { k = Math.min(1, Math.max(0, k)); return k * k * k * (k * (k * 6 - 15) + 10); };
const lerp = (a, b, k) => a + (b - a) * k;

export function palmLength(f) { return Math.hypot(f[27] - f[0], f[28] - f[1]); }

function signTravel(lay) { return lay.travel; }

function spline(path, u) {
  const n = path.length;
  if (n === 1) return path[0];
  const x = Math.min(Math.max(u, 0), 1) * (n - 1);
  const i = Math.min(Math.floor(x), n - 2), t = x - i;
  const p0 = path[Math.max(i - 1, 0)], p1 = path[i], p2 = path[i + 1], p3 = path[Math.min(i + 2, n - 1)];
  return [0, 1].map((d) => 0.5 * (2 * p1[d] + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t * t
    + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t ** 3));
}

export function itemLength(mode, word) {
  const C = FR.consts;
  if (mode === "spell") return spelling(word).length * C.LETTER_SECONDS + 0.8 / C.TEMPO;
  const lay = FR.layouts[word || ""];
  return lay ? C.SIGN_LEAD + signTravel(lay) + C.SIGN_TAIL : 0;
}

export function animationLength(items) {
  if (!items.length) return 0;
  return FR.consts.RAISE + items.reduce((s, [m, w]) => s + itemLength(m, w), 0) + FR.consts.MOVE * (items.length - 1);
}

// ---- rotations (Kabsch via Horn's quaternion method) ----------------------------------------------
function jacobiEigen(A) {          // symmetric 4x4 -> [values, vectors (columns)]
  const n = 4, a = A.map((r) => [...r]), v = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-15) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < n; k++) { const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq; }
    }
  }
  return [a.map((r, i) => r[i]), v];
}

/** Quaternion [w, x, y, z] of the rotation R with R a_i ~ b_i (best fit). */
function fitRotation(A, B) {
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < A.length; i++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[r][c] += A[i][r] * B[i][c];
  const [[Sxx, Sxy, Sxz], [Syx, Syy, Syz], [Szx, Szy, Szz]] = M;
  const N = [
    [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
    [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
    [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
    [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]];
  const [vals, vecs] = jacobiEigen(N);
  let best = 0;
  for (let i = 1; i < 4; i++) if (vals[i] > vals[best]) best = i;
  let q = [vecs[0][best], vecs[1][best], vecs[2][best], vecs[3][best]];
  if (q[0] < 0) q = q.map((x) => -x);
  return q;
}

function quatPow(q, k) {           // the same axis, k times the angle
  const ang = 2 * Math.acos(Math.min(1, Math.max(-1, q[0])));
  const s = Math.sqrt(Math.max(0, 1 - q[0] * q[0]));
  if (s < 1e-9) return [1, 0, 0, 0];
  const h = (ang * k) / 2, sh = Math.sin(h) / s;
  return [Math.cos(h), q[1] * sh, q[2] * sh, q[3] * sh];
}

function quatMat([w, x, y, z]) {
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
const mulMV = (R, v) => [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
  R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]];
const mulTV = (R, v) => [R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2], R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
  R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2]];
const pts = (f) => Array.from({ length: 21 }, (_, i) => [f[3 * i], f[3 * i + 1], f[3 * i + 2]]);

/** A hand k (0..1) of the way from features fa to fb: it turns while its fingers bend (no squashing). */
export function blendHands(fa, fb, k) {
  if (k <= 0) return fa;
  if (k >= 1) return fb;
  const A = pts(fa), B = pts(fb);
  const palm = [0, 5, 9, 13, 17];
  const a = palm.map((i) => [A[i][0] - A[0][0], A[i][1] - A[0][1], A[i][2] - A[0][2]]);
  const b = palm.map((i) => [B[i][0] - B[0][0], B[i][1] - B[0][1], B[i][2] - B[0][2]]);
  const q = fitRotation(a, b);
  const R = quatMat(q), Rk = quatMat(quatPow(q, k));
  const out = new Array(63);
  for (let i = 0; i < 21; i++) {
    const la = [A[i][0] - A[0][0], A[i][1] - A[0][1], A[i][2] - A[0][2]];
    const local = mulTV(R, [B[i][0] - B[0][0], B[i][1] - B[0][1], B[i][2] - B[0][2]]);
    const shape = la.map((v, d) => v + (local[d] - v) * k);
    const p = mulMV(Rk, shape);
    for (let d = 0; d < 3; d++) out[3 * i + d] = p[d] + A[0][d] + (B[0][d] - A[0][d]) * k;
  }
  return out;
}

/** Wrist -> landmark idx (or the lowest point when idx is null) in card px, as drawn. */
export function landmarkVec(f, idx, mirror = false) {
  const P = FR.consts.PALM / Math.max(palmLength(f), 1e-6);
  const v = (i) => [(f[3 * i] - f[0]) * P * (mirror ? -1 : 1), (f[3 * i + 1] - f[1]) * P];
  if (idx === null || idx === undefined) {
    let best = 0;
    for (let i = 1; i < 21; i++) if (f[3 * i + 1] > f[3 * best + 1]) best = i;
    return v(best);
  }
  return v(idx);
}

const restOther = () => [FR.rest, [0, 0], [-FR.place.rest[0], FR.place.rest[1]]];
const restFrame = () => ({ features: FR.rest, offset: [0, 0], letter: "", step: 0, total: 0, item: 0, place: "rest",
  anchor: FR.place.rest, two: false, other: restOther(), moving: false, trail: [], near: 1 });

function shapeAt(lay, k) {
  if (!lay.twist) return lay.start;
  const S = FR.consts.TWIST_STEPS;
  const x = Math.min(Math.max(k, 0), 1) * S;
  const i = Math.min(Math.floor(x), S - 1), u = x - i;
  return lay.twist[i].map((v, j) => v + (lay.twist[i + 1][j] - v) * u);
}

function itemFrame(mode, word, t) {
  const C = FR.consts;
  if (mode === "spell") {
    const steps = spelling(word);
    const i = Math.min(steps.length - 1, Math.floor(t / C.LETTER_SECONDS));
    const cur = DATA.signs[steps[i]].ref;
    const prevSign = i > 0 ? DATA.signs[steps[i - 1]] : null;
    const prev = prevSign ? prevSign.ref : cur;
    const k = smooth((t - i * C.LETTER_SECONDS) / C.LETTER_MORPH);
    const [sx, sy] = FR.place.face;
    const v = landmarkVec(cur, 9);
    return { features: blendHands(prev, cur, k), offset: [0, 0], letter: steps[i] === "J" || steps[i] === "Z" ? steps[i] : "",
      step: i, total: 0, item: 0, place: "face", anchor: [sx - v[0], sy - v[1]], two: false, other: restOther(),
      moving: false, trail: [], near: 1 };
  }
  const lay = FR.layouts[word];
  const raw = (t - C.SIGN_LEAD) / signTravel(lay);
  const pos = spline(lay.path, smooth(raw));
  const feats = shapeAt(lay, smooth(raw));
  const place = FR.place[lay.place] ? lay.place : "space";
  const v = landmarkVec(feats, lay.contact);
  const ax = lay.spot[0] - v[0], ay = lay.spot[1] - v[1];
  const off = [pos[0], pos[1]];
  let other;
  if (lay.base) other = [lay.base.f, lay.base.carried ? off : [0, 0], lay.base.anchor];
  else if (lay.two) other = [feats, [-off[0], off[1]], [-ax, ay]];
  else other = restOther();
  const near = 1 + (FR.push[lay.id] || 0) * smooth(Math.min(1, Math.max(0, raw) * 1.6));
  return { features: feats, offset: off, letter: "", step: 0, total: 0, item: 0, place, anchor: [ax, ay], two: lay.two,
    other, moving: raw > 0 && raw < 1, trail: [], near };
}

function blend(a, b, k, item) {
  k = smooth(k);
  const oa = a.other, ob = b.other;
  return { features: blendHands(a.features, b.features, k),
    offset: [lerp(a.offset[0], b.offset[0], k), lerp(a.offset[1], b.offset[1], k)], letter: "", step: 0, total: 0, item,
    place: k > 0.5 ? b.place : a.place, anchor: [lerp(a.anchor[0], b.anchor[0], k), lerp(a.anchor[1], b.anchor[1], k)],
    two: a.two || b.two,
    other: [blendHands(oa[0], ob[0], k), [lerp(oa[1][0], ob[1][0], k), lerp(oa[1][1], ob[1][1], k)],
      [lerp(oa[2][0], ob[2][0], k), lerp(oa[2][1], ob[2][1], k)]],
    moving: false, trail: [], near: lerp(a.near, b.near, k) };
}

function state(items, t) {
  const C = FR.consts, n = items.length;
  const edge = (idx, end) => { const [m, w] = items[idx]; return itemFrame(m, w, end ? itemLength(m, w) : 0); };
  if (t < C.RAISE) return blend(restFrame(), edge(0, false), t / C.RAISE, 0);
  let acc = C.RAISE;
  for (let idx = 0; idx < n; idx++) {
    const [mode, word] = items[idx];
    const len = itemLength(mode, word);
    if (t < acc + len) { const f = itemFrame(mode, word, t - acc); f.item = idx; return f; }
    acc += len;
    if (idx < n - 1) {
      if (t < acc + C.MOVE) { const k = (t - acc) / C.MOVE; return blend(edge(idx, true), edge(idx + 1, false), k, k < 0.5 ? idx : idx + 1); }
      acc += C.MOVE;
    }
  }
  const last = edge(n - 1, true);
  last.item = n - 1;
  return last;
}

function palmXY(f) {
  const v = landmarkVec(f.features, 9), k = FR.consts.PALM * FR.consts.MOTION;
  return [f.anchor[0] + f.offset[0] * k + v[0], f.anchor[1] + f.offset[1] * k + v[1]];
}

/** The friend's hands t seconds into signing a phrase [[mode, word], ...]: lift, sign, glide, settle, repeat. */
export function animate(items, t, loop = true) {
  const C = FR.consts;
  const total = animationLength(items);
  if (!items.length || total <= 0) return null;
  t = loop ? t % (total + C.LOOP_REST) : Math.min(t, total);
  if (t > total) {
    const f = blend(state(items, total), restFrame(), (t - total) / C.LOWER, items.length - 1);
    f.total = total;
    return f;
  }
  const f = state(items, t);
  f.total = total;
  if (f.moving) {
    const trail = [palmXY(f)];
    for (let k = 1; k < C.TRAIL_POINTS; k++) {
      const e = state(items, Math.max(0, t - k * C.TRAIL_STEP));
      if (!e.moving || e.item !== f.item) break;
      trail.push(palmXY(e));
    }
    f.trail = trail;
  }
  return f;
}

export { restFrame };

// ---- arms ------------------------------------------------------------------------------------------
const unit = (v) => { const n = Math.hypot(...v); return n > 1e-9 ? v.map((x) => x / n) : v; };
function slerp(a, b, k) {
  a = unit(a); b = unit(b);
  const d = Math.min(1, Math.max(-1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const om = Math.acos(d);
  if (om < 1e-4) return a;
  return unit(a.map((x, i) => (Math.sin((1 - k) * om) * x + Math.sin(k * om) * b[i]) / Math.sin(om)));
}

/** Which way the drawn hand points (wrist -> middle knuckle) in 3D: x right, y down, z toward you. */
export function handDirection(f, mirror = false) {
  const v = [f[27] - f[0], f[28] - f[1], f[29] - f[2]];
  return unit([mirror ? -v[0] : v[0], v[1], -v[2]]);
}

/** (shoulder, elbow, wrist) in 3D for an arm whose hand is drawn with its wrist at `wrist` (card px). */
export function armPose(wrist, side, along = null, cardW = FR.consts.CARD_W, bob = 0) {
  const C = FR.consts, [sx, sy] = FR.body.shoulder;
  const S = [cardW / 2 + side * sx, sy + bob, 0];
  const W2 = [wrist[0], wrist[1]];
  const L1 = C.UPPER_ARM, L2 = C.FOREARM_LEN;
  let u = unit([side * C.HANG[0], C.HANG[1], C.HANG[2]]);
  if (along) {
    let a = unit(along);
    a[1] = Math.min(a[1], 0.35);
    a[0] *= 0.5;
    a = unit(a);
    const f = unit([0.55 * a[0], 0.55 * a[1] - 0.3, 0.55 * a[2] + 0.55]);
    const eh = [W2[0] - L2 * f[0], W2[1] - L2 * f[1], 0.25 * L2];
    const d = unit([eh[0] - S[0], eh[1] - S[1], eh[2] - S[2]]);
    u = unit(u.map((x, i) => x * (1 - C.HAND_PULL) + d[i] * C.HAND_PULL));
  }
  const lift = Math.min(1, Math.max(0, (S[1] - W2[1]) / L2 + 0.3));
  u = unit([u[0] + side * C.ELBOW_OUT_RAISED * lift, u[1] - 0.25 * lift, u[2]]);
  if (-side * u[0] > C.ELBOW_IN) u[0] = -side * C.ELBOW_IN;
  u[1] = Math.max(u[1], 0.15);
  u = unit(u);
  const gap = (v) => { const e = [S[0] + L1 * v[0], S[1] + L1 * v[1], S[2] + L1 * v[2]]; return [Math.hypot(W2[0] - e[0], W2[1] - e[1]), e]; };
  let [d, E] = gap(u);
  if (d > 0.98 * L2) {
    const to = unit([W2[0] - S[0], W2[1] - S[1], 0.35 * L2]);
    let lo = 0, hi = 1;
    if (gap(slerp(u, to, 1))[0] <= 0.98 * L2) {
      for (let i = 0; i < 20; i++) { const mid = (lo + hi) / 2; if (gap(slerp(u, to, mid))[0] > 0.98 * L2) lo = mid; else hi = mid; }
    }
    [d, E] = gap(slerp(u, to, hi));
  }
  const dz = Math.sqrt(Math.max(0, L2 * L2 - Math.min(d, L2) ** 2));
  return [S, E, [W2[0], W2[1], E[2] + dz]];
}
