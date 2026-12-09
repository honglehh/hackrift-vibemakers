// Sign coach (asl/coach.py): compares your hand with the letter's reference hand and says what to fix.
import { FINGERS, THUMB } from "./features.js";
import { clip, deg, norm, sub } from "./vec.js";

const FINGER_NAMES = ["index", "middle", "ring", "pinky"];
const STRAIGHT_GAP = 0.22, TURN_DEGREES = 55, THUMB_GAP = 0.3;
const P = (f, i) => [f[3 * i], f[3 * i + 1], f[3 * i + 2]];

export function straightness(f, chain) {
  let bones = 0;
  for (let i = 1; i < chain.length; i++) bones += norm(sub(P(f, chain[i]), P(f, chain[i - 1])));
  return norm(sub(P(f, chain[chain.length - 1]), P(f, chain[0]))) / Math.max(bones, 1e-6);
}

function direction(f) {
  const v = [f[27] - f[0], f[28] - f[1]];
  const l = Math.max(Math.hypot(v[0], v[1]), 1e-6);
  return [v[0] / l, v[1] / l];
}

function describe(v) {
  const a = deg(Math.atan2(-v[1], v[0]));
  if (a >= 45 && a <= 135) return "up";
  if (a >= -135 && a <= -45) return "down";
  return "sideways";
}

function thumbAcross(f) {
  const d = sub(P(f, 17), P(f, 5));
  const palm = Math.max(norm(d), 1e-6);
  const u = d.map((v) => v / palm);
  const t = sub(P(f, THUMB[3]), P(f, 5));
  return (t[0] * u[0] + t[1] * u[1] + t[2] * u[2]) / palm;
}

function spread(f) {
  const a = [f[24] - f[15], f[25] - f[16]], b = [f[36] - f[27], f[37] - f[28]];
  const c = (a[0] * b[0] + a[1] * b[1]) / Math.max(Math.hypot(...a) * Math.hypot(...b), 1e-6);
  return deg(Math.acos(clip(c, -1, 1)));
}

const join = (n) => (n.length === 1 ? n[0] : `${n.slice(0, -1).join(", ")} and ${n[n.length - 1]}`);
const fingers = (n) => (n.length === 4 ? "all four fingers" : `your ${join(n)} finger${n.length > 1 ? "s" : ""}`);

/** Instructions, most important first (empty = the shape already matches). */
export function advice(live, ref, target = "", guess = null) {
  const out = [];
  const dl = direction(live), dr = direction(ref);
  const turn = deg(Math.acos(clip(dl[0] * dr[0] + dl[1] * dr[1], -1, 1)));
  if (turn > TURN_DEGREES && describe(dl) !== describe(dr)) out.push(`Point your fingers ${describe(dr)}`);
  const errs = [];
  FINGER_NAMES.forEach((name, i) => {
    const d = straightness(live, FINGERS[i]) - straightness(ref, FINGERS[i]);
    if (Math.abs(d) > STRAIGHT_GAP) errs.push([Math.abs(d), name, d]);
  });
  errs.sort((a, b) => b[0] - a[0] || (b[1] > a[1] ? 1 : b[1] < a[1] ? -1 : 0) || b[2] - a[2]);
  if (errs.length) {
    const order = (n) => FINGER_NAMES.indexOf(n);
    const bent = errs.filter((e) => e[2] > 0).map((e) => e[1]).sort((a, b) => order(a) - order(b));
    const straight = errs.filter((e) => e[2] < 0).map((e) => e[1]).sort((a, b) => order(a) - order(b));
    if (bent.length && (!straight.length || errs[0][2] > 0)) out.push(`Curl ${fingers(bent)}`);
    if (straight.length) out.push(`Straighten ${fingers(straight)}`);
  }
  const tl = thumbAcross(live), tr = thumbAcross(ref);
  if (tl < tr - THUMB_GAP) {
    out.push(tr > 0.15 ? "Bring your thumb in across your palm" : "Bring your thumb in beside your index finger");
  } else if (tl > tr + THUMB_GAP) {
    out.push(tr < -0.3 ? "Move your thumb out to the side" : "Move your thumb back beside your index finger");
  }
  if (straightness(ref, FINGERS[0]) > 0.85 && straightness(ref, FINGERS[1]) > 0.85) {
    const sl = spread(live), sr = spread(ref);
    if (sr > 20 && sl < sr - 14) out.push("Spread your index and middle fingers apart");
    else if (sr < 10 && sl > sr + 16) out.push("Press your index and middle fingers together");
  }
  if (guess && guess !== target && out.length) out[0] = `That looks like ${guess}. ${out[0]}`;
  return out;
}

/** Per-frame advice that doesn't flicker (a new hint must win for a moment, then stays a while). */
export class Coach {
  constructor(delay = 0.35, hold = 1.2) { this.delay = delay; this.hold = hold; this.reset(); }
  reset() { this.hint = null; this.candidate = null; this.shownAt = -Infinity; this.since = 0; }

  update(live, ref, target, pred = null, now = 0) {
    if (!live || !ref) { this.reset(); return null; }
    let guess = null;
    if (pred && ![null, undefined, target, "NONE"].includes(pred.top_label) && pred.confidence >= 0.6) guess = pred.top_label;
    const tips = advice(live, ref, target, guess);
    const nw = tips.length ? tips[0] : null;
    if (nw === this.hint) { this.candidate = null; return this.hint; }
    if (nw !== this.candidate) { this.candidate = nw; this.since = now; }
    if (now - this.since >= this.delay && (this.hint === null || now - this.shownAt >= this.hold)) {
      this.hint = nw; this.shownAt = now; this.candidate = null;
    }
    return this.hint;
  }
}
