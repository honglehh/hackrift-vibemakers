// Two hands in the picture: which one is signing? (asl/twohands.py)
import { cfg } from "./settings.js";
import { mean } from "./vec.js";

const STICK_FOR = 0.6, OVERLAP = 0.3, LEARN = 0.01;

function box(h) {
  const xs = h.pixels.map((p) => p[0]), ys = h.pixels.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
const size = (h) => Math.max(Math.hypot(h.pixels[9][0] - h.pixels[0][0], h.pixels[9][1] - h.pixels[0][1]), 1);

export function overlap(a, b) {
  const [ax0, ay0, ax1, ay1] = box(a), [bx0, by0, bx1, by1] = box(b);
  const iw = Math.max(0, Math.min(ax1, bx1) - Math.max(ax0, bx0));
  const ih = Math.max(0, Math.min(ay1, by1) - Math.max(ay0, by0));
  const smaller = Math.min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0));
  return smaller > 1e-6 ? (iw * ih) / smaller : 0;
}

export function sameHand(a, b) {
  const w = Math.hypot(a.pixels[0][0] - b.pixels[0][0], a.pixels[0][1] - b.pixels[0][1]);
  return w < 0.35 * Math.min(size(a), size(b)) && overlap(a, b) > 0.7;
}

export class HandPicker {
  constructor(prefer = null) { this.prefer = prefer; this.rightShare = 0.7; this.last = null; this.lastOther = null; }

  get signingHand() {
    const want = String(this.prefer || cfg.SIGNING_HAND || "auto");
    const w = want.charAt(0).toUpperCase() + want.slice(1).toLowerCase();
    if (w === "Right" || w === "Left") return w;
    return this.rightShare >= 0.5 ? "Right" : "Left";
  }

  reset() { this.last = this.lastOther = null; }

  /** -> {hand, other, overlap, switched} */
  pick(hands, t) {
    const merged = [];
    for (const h of [...(hands || [])].sort((a, b) => (b.score ?? 1) - (a.score ?? 1))) {
      if (!merged.some((k) => sameHand(h, k))) merged.push(h);
    }
    hands = merged.slice(0, 2);
    if (!hands.length) return { hand: null, other: null, overlap: false, switched: false };
    if (hands.length === 1) {
      const h = hands[0];
      const switched = this.nearOther(h, t);
      this.learn(h);
      this.remember(h, null, t);
      return { hand: h, other: null, overlap: false, switched };
    }
    const [a, b] = hands;
    const [hand, other] = this.score(a, b, t) >= this.score(b, a, t) ? [a, b] : [b, a];
    const switched = this.nearOther(hand, t);
    this.remember(hand, other, t);
    return { hand, other, overlap: overlap(hand, other) > OVERLAP, switched };
  }

  score(h, rival, t) {
    let s = 0;
    if (this.last && t - this.last.t <= STICK_FOR) {
      const d = Math.hypot(h.pixels[0][0] - this.last.x, h.pixels[0][1] - this.last.y) / this.last.size;
      s += 3 * Math.max(0, 1 - d / 1.5);
    }
    if (String(h.handedness).toLowerCase() === this.signingHand.toLowerCase()) s += 1;
    const my = mean(h.pixels.map((p) => p[1])), ry = mean(rival.pixels.map((p) => p[1]));
    if (ry - my > 0.3 * size(h)) s += 0.6;
    if (size(h) > 1.15 * size(rival)) s += 0.3;
    return s;
  }

  nearOther(h, t) {
    if (!this.last || !this.lastOther || t - this.last.t > STICK_FOR) return false;
    const w = h.pixels[0];
    const dSign = Math.hypot(w[0] - this.last.x, w[1] - this.last.y);
    const dOther = Math.hypot(w[0] - this.lastOther[0], w[1] - this.lastOther[1]);
    return dOther < dSign && dOther < this.last.size;
  }

  learn(h) {
    const right = String(h.handedness).toLowerCase().startsWith("r");
    this.rightShare += LEARN * ((right ? 1 : 0) - this.rightShare);
  }

  remember(hand, other, t) {
    this.last = { x: hand.pixels[0][0], y: hand.pixels[0][1], size: size(hand), t };
    this.lastOther = other ? [other.pixels[0][0], other.pixels[0][1]] : null;
  }
}
