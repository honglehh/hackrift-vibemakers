// Guided word-sign tracking (asl/signguide.py): shape + place first, then the movement.
// Also free signing (every sign at once) and the thumbs-down "erase" gesture.
import { WS } from "./wordsigns.js";
import { clip, cross, deg, dot, mean, median, norm, sub } from "./vec.js";

const ARM_SECONDS = 0.25, ARM_SHARE = 0.3, LOST_SECONDS = 0.6, SHAPE_GRACE = 0.25;
const STALL_SECONDS = 3.0, HOLD_SECONDS = 0.7, SHAPE_TOL = 0.2, SHAPE_TOL_MAX = 0.42;
export { ARM_SHARE };
const CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const P = (f, i) => [f[3 * i], f[3 * i + 1], f[3 * i + 2]];

/** Straightness of thumb..pinky and the thumb-tip gaps to the index / middle tips (palm lengths). */
export function fingerProfile(f) {
  const palm = norm(sub(P(f, 9), P(f, 0))) || 1;
  const out = CHAINS.map((ch) => {
    let bones = 0;
    for (let i = 1; i < ch.length; i++) bones += norm(sub(P(f, ch[i]), P(f, ch[i - 1])));
    return norm(sub(P(f, ch[ch.length - 1]), P(f, ch[0]))) / Math.max(bones, 1e-6);
  });
  out.push(Math.min(norm(sub(P(f, 4), P(f, 8))) / palm, 1.5));
  out.push(Math.min(norm(sub(P(f, 4), P(f, 12))) / palm, 1.5));
  return out;
}

const profiles = new WeakMap();
function profile(f) {
  if (typeof f === "object" && f !== null) {
    let p = profiles.get(f);
    if (!p) { p = fingerProfile(f); profiles.set(f, p); }
    return p;
  }
  return fingerProfile(f);
}

export function shapeDistance(live, ref) {
  const a = profile(live), b = profile(ref);
  let fsum = 0, worst = 0;
  for (let i = 1; i < 5; i++) { const d = Math.abs(a[i] - b[i]); fsum += d; worst = Math.max(worst, d); }
  const thumb = Math.abs(a[0] - b[0]) * 0.5;
  const contacts = (Math.abs(a[5] - b[5]) + Math.abs(a[6] - b[6])) * 0.25;
  return [(fsum + thumb + contacts) / 6, worst];
}

export function shapeOk(live, ref, tol = SHAPE_TOL, tolMax = SHAPE_TOL_MAX) {
  const [m, w] = shapeDistance(live, ref);
  return m <= tol && w <= tolMax;
}

const PALM_TOL = 70, POINT_TOL = 65;

/** (palm normal, finger direction) with x made positive (left / right depends on hand and mirroring). */
export function facing(f) {
  const n = cross(sub(P(f, 5), P(f, 0)), sub(P(f, 17), P(f, 0)));
  const u = sub(P(f, 9), P(f, 0));
  return [n, u].map((v) => {
    const l = norm(v) || 1;
    return [Math.abs(v[0] / l), v[1] / l, v[2] / l];
  });
}

const ang = (a, b) => deg(Math.acos(clip(dot(a, b), -1, 1)));
export function orientOk(live, ref, palmTol = PALM_TOL, pointTol = POINT_TOL) {
  const [n1, u1] = facing(live), [n2, u2] = facing(ref);
  return ang(n1, n2) <= palmTol && ang(u1, u2) <= pointTol;
}

/** A pixel position in face units from the nose (face: {nose: [x, y], height}). */
const faceRel = (face, xy) => [(xy[0] - face.nose[0]) / face.height, (xy[1] - face.nose[1]) / face.height];
const faceAt = (face, u, v) => [face.nose[0] + u * face.height, face.nose[1] + v * face.height];

function smooth3(p) {
  if (p.length < 3) return p;
  const pad = [p[0], ...p, p[p.length - 1]];
  return p.map((_, i) => [(pad[i][0] + pad[i + 1][0] + pad[i + 2][0]) / 3, (pad[i][1] + pad[i + 1][1] + pad[i + 2][1]) / 3]);
}

const wrapPi = (a) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;

function newState() {
  return { stage: "shape", progress: 0, hint: "", shape_ok: false, place_ok: null, trail: [], aim: null, aim_radius: 0 };
}

export class SignGuide {
  constructor(signId, refStart = null, refEnd = null) {
    this.sign = WS.byId[signId];
    this.sign_id = signId;
    this.ref_start = refStart || this.sign.ref_start;
    this.ref_end = refEnd || this.sign.ref_end || null;
    this.motion = this.sign.motion;
    this.contact = this.sign.contact;
    this.place = WS.places[this.sign.place] || null;
    this.reset();
  }

  reset() {
    this.state = newState();
    this.armSince = null; this.seen = null; this.path = []; this.best = 0; this.bestAt = 0;
    this.endSeen = false; this.scale = 1; this.holdFrom = null; this.okAt = null; this.moves = 0; this.early = [];
  }

  placeOk(pix, face) {
    if (!this.place) return true;
    if (!face) return null;
    const [u, v] = faceRel(face, pix);
    const [lo, hi] = this.place.v;
    return lo <= v && v <= hi && Math.abs(u) <= this.place.u;
  }

  /** hand: {pixels, features, ...} or null; face: {nose, height} or null; mirror: flip x to the signer's view. */
  update(hand, face, t, mirror) {
    const st = this.state;
    if (this.place && face) {
      const [ax, ay] = this.place.aim;
      st.aim = faceAt(face, mirror ? -ax : ax, ay);
      st.aim_radius = this.place.r * face.height;
    } else st.aim = null;
    if (st.stage === "done") return st;
    if (!hand) {
      if (this.seen !== null && t - this.seen > LOST_SECONDS) {
        const { aim, aim_radius: r } = st;
        this.reset();
        Object.assign(this.state, { aim, aim_radius: r, hint: "show your hand" });
      }
      return this.state;
    }
    this.seen = t;
    const pix = hand.pixels[this.contact];
    if (shapeOk(hand.features, this.ref_start) && orientOk(hand.features, this.ref_start)) this.okAt = t;
    st.shape_ok = this.okAt !== null && t - this.okAt <= SHAPE_GRACE;
    st.place_ok = this.placeOk(pix, face);
    return st.stage === "shape" ? this.arming(hand, st, t, mirror, pix) : this.moving(hand, st, t, mirror, pix);
  }

  arming(hand, st, t, mirror, pix) {
    const good = st.shape_ok && st.place_ok !== false;
    if (!good) {
      this.armSince = null; this.early = []; st.progress = 0;
      st.hint = !st.shape_ok ? "make the starting hand shape (see the picture)" : `now put it at your ${this.place.name}`;
      return st;
    }
    this.armSince = this.armSince ?? t;
    this.early.push([t, [pix[0], pix[1]]]);
    const held = t - this.armSince;
    st.progress = ARM_SHARE * Math.min(1, held / ARM_SECONDS);
    st.hint = "good - hold it...";
    if (held >= ARM_SECONDS) {
      st.stage = "move";
      const px = hand.pixels;
      let s = 0;
      for (const p of px) s = Math.max(s, Math.hypot(p[0] - px[0][0], p[1] - px[0][1]));
      this.scale = s || 1;
      this.path = this.early.map(([te, [x, y]]) => [te, (mirror ? -x : x) / this.scale, y / this.scale]);
      st.trail = this.early.map(([, q]) => [q[0], q[1]]);
      this.early = [];
      this.best = 0; this.bestAt = t; this.holdFrom = t;
      st.hint = this.motion.hint + (this.ref_end && this.motion.kind !== "still" ? " and change the hand shape" : "");
      if (this.motion.kind === "still" && this.ref_end) st.hint = "now change the hand shape";
    }
    return st;
  }

  point(hand, t, mirror) {
    const [x, y] = hand.pixels[this.contact];
    return [t, (mirror ? -x : x) / this.scale, y / this.scale];
  }

  isEnd(f) {
    if (!(shapeOk(f, this.ref_end, 0.24, 0.5) && orientOk(f, this.ref_end))) return false;
    const dEnd = shapeDistance(f, this.ref_end)[0], dStart = shapeDistance(f, this.ref_start)[0];
    if (Math.abs(dEnd - dStart) > 0.02) return dEnd < dStart;
    const [n1, u1] = facing(f), [n2, u2] = facing(this.ref_end), [n3, u3] = facing(this.ref_start);
    return dot(n1, n2) + dot(u1, u2) > dot(n1, n3) + dot(u1, u3);
  }

  moving(hand, st, t, mirror, pix) {
    this.moves += 1;
    this.path.push(this.point(hand, t, mirror));
    st.trail.push([pix[0], pix[1]]);
    if (st.trail.length > 90) st.trail = st.trail.slice(-90);
    if (this.ref_end && this.moves > 3 && this.isEnd(hand.features)) this.endSeen = true;
    let frac = this.motionProgress(st, t);
    if (this.ref_end && !this.endSeen) frac = Math.min(frac, 0.8);
    if (frac > this.best + 0.02) { this.best = frac; this.bestAt = t; }
    else if (t - this.bestAt > STALL_SECONDS) {
      this.reset();
      this.state.hint = "start again: hand shape + place";
      return this.state;
    }
    st.progress = ARM_SHARE + (1 - ARM_SHARE) * Math.max(frac, this.best * 0.98);
    if (frac >= 1) { st.stage = "done"; st.progress = 1; st.hint = "yes!"; }
    return st;
  }

  motionProgress(st, t) {
    const m = this.motion;
    const p = smooth3(this.path.map(([, x, y]) => [x, y]));
    if (m.kind === "still") {
      if (this.ref_end) return this.endSeen ? 1 : 0.5;
      const moved = p.length ? Math.max(...p.map((q) => Math.hypot(q[0] - p[0][0], q[1] - p[0][1]))) : 0;
      if (moved > 0.6 || !st.shape_ok) this.holdFrom = t;
      return Math.min(1, (t - this.holdFrom) / HOLD_SECONDS);
    }
    if (p.length < 2) return 0;
    const steps = [];
    for (let i = 1; i < p.length; i++) steps.push([p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]]);
    if (m.kind === "line") {
      const last = p[p.length - 1];
      return clip(((last[0] - p[0][0]) * m.direction[0] + (last[1] - p[0][1]) * m.direction[1]) / m.need, 0, 1);
    }
    if (m.kind === "repeat") {
      const along = steps.map((s) => s[0] * m.axis[0] + s[1] * m.axis[1]);
      const travel = along.reduce((s, v) => s + Math.abs(v), 0);
      const mv = along.filter((v) => Math.abs(v) > 0.01);
      let flips = 0;
      for (let i = 1; i < mv.length; i++) if (Math.sign(mv[i]) !== Math.sign(mv[i - 1])) flips++;
      return Math.min(travel / m.need, flips >= 1 ? 1 : 0.85);
    }
    const travel = steps.reduce((s, v) => s + Math.hypot(v[0], v[1]), 0);
    const big = steps.filter((s) => Math.hypot(s[0], s[1]) > 0.015);
    let turned = 0;
    if (big.length > 1) {
      const a = big.map((s) => Math.atan2(s[1], s[0]));
      let cum = 0, mx = 0;
      for (let i = 1; i < a.length; i++) { cum += wrapPi(a[i] - a[i - 1]); mx = Math.max(mx, Math.abs(cum)); }
      turned = deg(mx);
    }
    const fracT = m.turn > 1 ? turned / m.turn : 1;
    return Math.min(travel / m.need, fracT, 1);
  }
}

// ---- free signing ----------------------------------------------------------------------------------
export const UNDO = "UNDO";

export class UndoGesture {
  constructor() { this.since = null; this.fired = 0; this.progress = 0; }
  static HOLD = 0.6;
  static REPEAT = 0.9;

  static isThumbsDown(hand) {
    const raw = hand.raw;
    const palm = Math.hypot(raw[9][0] - raw[0][0], raw[9][1] - raw[0][1]) || 1e-6;
    const prof = profile(hand.features);
    const curled = Math.max(prof[1], prof[2], prof[3], prof[4]) < 0.8;
    const th = [raw[4][0] - raw[2][0], raw[4][1] - raw[2][1]];
    const down = th[1] > 0.45 * palm && Math.abs(th[0]) < 0.8 * th[1];
    const below = raw[4][1] > Math.max(raw[5][1], raw[9][1], raw[13][1], raw[17][1]);
    return curled && down && below;
  }

  update(hand, t) {
    if (!hand || !UndoGesture.isThumbsDown(hand)) { this.since = null; this.fired = 0; this.progress = 0; return false; }
    if (this.since === null) this.since = t;
    const held = t - this.since;
    const due = UndoGesture.HOLD + this.fired * UndoGesture.REPEAT;
    this.progress = this.fired === 0 ? Math.min(1, held / UndoGesture.HOLD) : 1;
    if (held >= due) { this.fired += 1; return true; }
    return false;
  }

  get active() { return this.since !== null; }
}

function pointsAtCamera(hand) {
  const r = hand.raw;
  const full = Math.hypot(r[8][0] - r[5][0], r[8][1] - r[5][1], r[8][2] - r[5][2]) || 1e-6;
  return Math.hypot(r[8][0] - r[5][0], r[8][1] - r[5][1]) / full < 0.88;
}

export class FreeListener {
  static SETTLE = 0.4; static WINDOW = 1.8; static COOLDOWN = 0.4;
  static PLACE_BONUS = 0.2; static MOVE_BONUS = 0.08; static STILL_PENALTY = 0.25;
  static ORIENTED = new Set(["YOU", "ME"]);
  static SPELL_TRAVEL = 1.0; static TRAVEL_SPAN = 1.2; static SMOOTH = 0.35;
  static NOT_LETTERS = new Set(["YOU", "ME", "I-LOVE-YOU"]);

  constructor(signIds, refs = {}, scorer = null) {
    this.ids = [...signIds];
    this.guides = {};
    for (const sid of this.ids) if (WS.byId[sid]) this.guides[sid] = new SignGuide(sid, refs[sid] || null);
    this.scorer = scorer;
    this.spelling = false;
    this.track = [];
    this.undo = new UndoGesture();
    this.coolUntil = 0;
    this.reset();
  }

  reset() {
    for (const g of Object.values(this.guides)) g.reset();
    this.done = {};
    this.first = this.moved = null;
    this.peak = Object.fromEntries(Object.keys(this.guides).map((k) => [k, 0]));
    this.best = [null, 0];
    this.moving = false;
  }

  get pending() { return Object.keys(this.done).length > 0; }

  see(hand, t) {
    if (!hand) return;
    const px = hand.pixels;
    let c = [0, 5, 9, 13, 17].reduce((s, i) => [s[0] + px[i][0] / 5, s[1] + px[i][1] / 5], [0, 0]);
    const last = this.track[this.track.length - 1];
    if (last && t - last[0] < 0.25) c = [last[1][0] + FreeListener.SMOOTH * (c[0] - last[1][0]), last[1][1] + FreeListener.SMOOTH * (c[1] - last[1][1])];
    this.track.push([t, c, Math.hypot(px[9][0] - px[0][0], px[9][1] - px[0][1])]);
    while (this.track.length && t - this.track[0][0] > FreeListener.TRAVEL_SPAN) this.track.shift();
  }

  get travel() {
    if (this.track.length < 2) return 0;
    const xs = this.track.map((q) => q[1][0]), ys = this.track.map((q) => q[1][1]);
    const palm = median(this.track.map((q) => q[2])) || 1;
    return Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / palm;
  }

  rank(ids) {
    const scores = this.scorer ? this.scorer([...ids]) : {};
    const moved = ids.some((sid) => this.guides[sid].motion.kind !== "still");
    const out = {};
    for (const sid of ids) {
      const g = this.guides[sid];
      const still = g.motion.kind === "still";
      out[sid] = (scores[sid] || 0) + FreeListener.PLACE_BONUS * (g.place ? 1 : 0)
        + FreeListener.MOVE_BONUS * (still ? 0 : 1) - FreeListener.STILL_PENALTY * (still && moved ? 1 : 0);
    }
    return out;
  }

  /** -> list of events {letter, alts}; letter: the letter the classifier sees right now, if any. */
  update(hand, face, t, mirror, letter = null) {
    this.see(hand, t);
    if (this.undo.update(hand, t)) {
      this.reset();
      this.coolUntil = t + FreeListener.COOLDOWN;
      return [{ letter: UNDO, alts: [] }];
    }
    if (this.undo.active || t < this.coolUntil) {
      if (this.pending || this.moving) this.reset();
      return [];
    }
    const spellStay = () => this.spelling && this.travel < FreeListener.SPELL_TRAVEL;
    let best = [null, 0], moving = false, progressed = false;
    for (const [sid, g] of Object.entries(this.guides)) {
      if (sid in this.done) continue;
      const st = g.update(hand, face, t, mirror);
      if (st.stage === "done") {
        if (FreeListener.ORIENTED.has(sid) && hand && !pointsAtCamera(hand)) { g.reset(); continue; }
        if (letter && g.motion.kind === "still" && !g.ref_end && !WS.places[g.sign.place] && !FreeListener.NOT_LETTERS.has(sid)) {
          g.reset(); continue;
        }
        if (spellStay()) { g.reset(); continue; }
        this.done[sid] = t;
        progressed = true;
        this.first = this.first ?? t;
      } else if (st.stage === "move") {
        moving = moving || (st.progress > ARM_SHARE + 0.15 && !spellStay());
        if (st.progress > this.peak[sid] + 0.02) { this.peak[sid] = st.progress; progressed = true; }
        if (st.progress > best[1]) best = [sid, st.progress];
      }
    }
    if (progressed) this.moved = t;
    this.best = best; this.moving = moving;
    if (!this.pending || (t - this.moved < FreeListener.SETTLE && t - this.first < FreeListener.WINDOW)) return [];
    if (spellStay()) { this.reset(); return []; }
    const rank = this.rank(Object.keys(this.done));
    const order = Object.keys(rank).sort((a, b) => rank[b] - rank[a] || this.ids.indexOf(a) - this.ids.indexOf(b));
    const near = Object.entries(this.guides).filter(([sid, g]) => !(sid in rank) && g.state.progress >= 0.6).map(([sid]) => sid);
    const alts = order.slice(1).concat(near).slice(0, 3);
    this.reset();
    this.coolUntil = t + FreeListener.COOLDOWN;
    return [{ letter: order[0], alts }];
  }
}
