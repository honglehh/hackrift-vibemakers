// Landmark normalisation (asl/features.py): translation, scale and handedness invariance.
import { norm, sub } from "./vec.js";

export const NUM_LANDMARKS = 21;
export const FINGERS = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
export const THUMB = [1, 2, 3, 4];
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

/** MediaPipe landmarks -> 21 [x, y, z] with x and z aspect-corrected to y's units. */
export function landmarksToArray(lms, aspect = 1) {
  return lms.map((lm) => [lm.x * aspect, lm.y, lm.z * aspect]);
}

/** 21 raw points -> 63 floats: wrist at the origin, left hands mirrored, unit size. */
export function normalizeLandmarks(points, handedness = "Right") {
  const w = points[0];
  const left = handedness && handedness.toLowerCase().startsWith("l");
  const p = points.map((q) => {
    const d = sub(q, w);
    if (left) d[0] = -d[0];
    return d;
  });
  let s = 0;
  for (const q of p) s = Math.max(s, norm(q));
  const out = new Float64Array(63);
  if (s < 1e-6) return out;
  p.forEach((q, i) => { out[3 * i] = q[0] / s; out[3 * i + 1] = q[1] / s; out[3 * i + 2] = q[2] / s; });
  return out;
}

/** Which of index / middle / ring / pinky are extended (gates the J / Z detector). */
export function fingerExtension(features) {
  const d = [];
  for (let i = 0; i < 21; i++) d.push(Math.hypot(features[3 * i], features[3 * i + 1], features[3 * i + 2]));
  return FINGERS.map(([mcp, pip, , tip]) => d[tip] > d[pip] * 1.05 && d[tip] > d[mcp] * 1.25);
}

/** A tracked hand, as the recognisers expect it (asl/tracker.py HandObservation). */
export function makeHand(raw, pixels, handedness, score = 1) {
  return { raw, pixels, handedness, score, features: normalizeLandmarks(raw, handedness) };
}
