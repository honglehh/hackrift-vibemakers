// A fake camera for testing in a browser without one: a canvas stream instead of the webcam, and the
// hand tracker replays recorded frames (tests/golden.json) instead of running MediaPipe.
//   const sim = await import("/tests/sim.js"); await sim.install();
//   location.hash = "#/friend";   ...   await sim.playSign("HELLO");
import { Tracker } from "/js/core/tracker.js";
import { normalizeLandmarks } from "/js/core/features.js";

let golden = null;
const queue = [];

export async function install() {
  golden = golden || await fetch("/tests/golden.json").then((r) => r.json());
  const canvas = Object.assign(document.createElement("canvas"), { width: 640, height: 360 });
  const ctx = canvas.getContext("2d");
  let n = 0;
  setInterval(() => { ctx.fillStyle = `hsl(${(n++ * 3) % 360},40%,30%)`; ctx.fillRect(0, 0, 640, 360); }, 33);
  navigator.mediaDevices.getUserMedia = async () => canvas.captureStream(30);
  Tracker.prototype.init = async function () { this.hands = { close() {} }; this.faceDet = { close() {} }; };
  Tracker.prototype.processHands = function () {
    const fr = queue.shift();
    if (!fr) return [];
    const label = fr.label || "Right";
    return [{ raw: fr.raw, pixels: fr.px, features: fr.features || normalizeLandmarks(fr.raw, label), handedness: label, score: 1 }];
  };
  Tracker.prototype.processFace = function (video, now) {
    this.face = { nose: golden.face.nose, height: golden.face.height, box: [0, 0, 1, 1], t: now };
    return this.face;
  };
  return golden;
}

/** Queue a recorded word sign (golden.json "signs"), optionally held still for `hold` extra frames at the end. */
export function playSign(id, hold = 0) {
  const s = golden.signs.find((x) => x.id === id);
  if (!s) throw new Error(`no recorded sign ${id}`);
  queue.push(...s.frames);
  for (let i = 0; i < hold; i++) queue.push(s.frames[s.frames.length - 1]);
  return s.frames.length + hold;
}

/** Queue raw frames: [{raw, px, label?, features?}, ...] (features: use these instead of normalising raw). */
export function playFrames(frames) { queue.push(...frames); }
export const pending = () => queue.length;
export const clear = () => { queue.length = 0; };
