// Hold-to-confirm spelling (game/multiplayer.py Speller): hold a letter HOLD_SECONDS, or perform J / Z or a
// word sign, to confirm a step. Shared by the Digital Friend and multiplayer.
import { cfg } from "./settings.js";
import { DATA } from "./data.js";

export class Speller {
  constructor() {
    this.wordIndex = -1; this.seq = []; this.step = 0; this.alt = null; this.signed = false;
    this.hold = 0; this.cooldownUntil = 0; this.lastT = null; this.letterStarted = 0;
  }
  setWord(wordIndex, seq, step, now, alt = null) {
    this.wordIndex = wordIndex; this.seq = [...seq]; this.step = step; this.alt = alt;
    this.hold = 0; this.lastT = null; this.letterStarted = now;
  }
  get target() { return this.step >= 0 && this.step < this.seq.length ? this.seq[this.step] : null; }
  advance(now) { this.step += 1; this.hold = 0; this.cooldownUntil = now + cfg.COOLDOWN_SECONDS; this.letterStarted = now; }
  /** true when the current step has just been confirmed. */
  update(snap, events, now) {
    const target = this.target;
    this.signed = false;
    if (target === null || !snap || now < this.cooldownUntil) { this.hold = 0; return false; }
    if (this.alt && events.some((e) => e.letter === this.alt)) { this.signed = true; return true; }
    const sign = DATA.signs[target];
    if (sign && (sign.motion === "dynamic" || sign.motion === "sign")) return events.some((e) => e.letter === target);
    if (this.lastT === snap.t) return false;
    const dt = this.lastT === null ? 0 : Math.min(snap.t - this.lastT, 0.1);
    this.lastT = snap.t;
    this.hold = snap.pred && snap.pred.label === target ? this.hold + dt : 0;
    return this.hold >= cfg.HOLD_SECONDS;
  }
  get progress() { return Math.min(1, this.hold / cfg.HOLD_SECONDS); }
}
