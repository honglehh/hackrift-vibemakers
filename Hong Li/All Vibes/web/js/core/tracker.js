// Webcam + MediaPipe Tasks for Web: hands (asl/tracker.py) and the face (asl/face.py), in the browser.
// The video is fed to MediaPipe as the camera sends it (not mirrored, like FLIP_CAMERA = False on the
// desktop), so MediaPipe's left / right labels are swapped back, exactly as the Python tracker does.
import { cfg } from "./settings.js";
import { landmarksToArray, normalizeLandmarks } from "./features.js";

export const MP_VERSION = "1.3.0";
const MP = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
let vision = null, fileset = null;

async function mediapipe() {
  if (!vision) {
    vision = await import(`${MP}/vision_bundle.mjs`);
    fileset = await vision.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  }
  return vision;
}

async function create(Kind, options) {
  for (const delegate of ["GPU", "CPU"]) {
    try {
      return await Kind.createFromOptions(fileset, { ...options, baseOptions: { ...options.baseOptions, delegate } });
    } catch (e) {
      if (delegate === "CPU") throw e;
    }
  }
  return null;
}

/** Face: {nose: [x, y] px, height px, box: [x, y, w, h], t} */
export const faceRel = (face, xy) => [(xy[0] - face.nose[0]) / face.height, (xy[1] - face.nose[1]) / face.height];
export const faceAt = (face, u, v) => [face.nose[0] + u * face.height, face.nose[1] + v * face.height];

export class Camera {
  constructor() { this.video = null; this.stream = null; }

  async open(width = 1280, height = 720) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(location.protocol === "http:" && location.hostname !== "localhost" && location.hostname !== "127.0.0.1"
        ? "The camera needs a secure (https://) address. Open the game from its https link, or on localhost."
        : "This browser has no camera access (try Chrome, Edge or Firefox).");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: width }, height: { ideal: height }, facingMode: "user", frameRate: { ideal: 30 } }, audio: false,
    });
    const v = this.video || document.createElement("video");
    v.playsInline = true; v.muted = true; v.autoplay = true;
    v.srcObject = this.stream;
    await v.play();
    if (!v.videoWidth) await new Promise((r) => v.addEventListener("loadeddata", r, { once: true }));
    this.video = v;
    return v;
  }

  get width() { return this.video?.videoWidth || 1280; }
  get height() { return this.video?.videoHeight || 720; }
  get ready() { return !!this.video && this.video.readyState >= 2; }

  close() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
  }
}

export class Tracker {
  /** numHands: 2 for the two-hand picker (like the desktop TWO_HANDS). */
  constructor({ numHands = 2, face = true, faceKeep = 1.5 } = {}) {
    this.numHands = numHands; this.wantFace = face; this.faceKeep = faceKeep;
    this.hands = null; this.faceDet = null; this.lastTs = -1; this.face = null; this.frame = 0;
  }

  async init() {
    const v = await mediapipe();
    this.hands = await create(v.HandLandmarker, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task" }, runningMode: "VIDEO", numHands: this.numHands,
      minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.6, minTrackingConfidence: 0.5,
    });
    if (this.wantFace) {
      this.faceDet = await create(v.FaceDetector, {
        baseOptions: { modelAssetPath: "/models/blaze_face_short_range.tflite" }, runningMode: "VIDEO", minDetectionConfidence: 0.5,
      });
    }
    return this;
  }

  ts() {
    const ts = Math.max(Math.floor(performance.now()), this.lastTs + 1);
    this.lastTs = ts;
    return ts;
  }

  /** -> hands, biggest first: {raw, pixels, features, handedness, score} */
  processHands(video) {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h || !this.hands) return [];
    const res = this.hands.detectForVideo(video, this.ts());
    const out = [];
    const swap = !cfg.FLIP_CAMERA;
    res.landmarks.forEach((lms, i) => {
      const cat = (res.handedness || res.handednesses)[i]?.[0] || { categoryName: "Right", score: 1 };
      let label = cat.categoryName;
      if (swap) label = label === "Right" ? "Left" : "Right";
      const raw = landmarksToArray(lms, w / h);
      const pixels = lms.map((lm) => [lm.x * w, lm.y * h]);
      out.push({ raw, pixels, features: normalizeLandmarks(raw, label), handedness: label, score: cat.score });
    });
    const area = (o) => {
      const xs = o.pixels.map((p) => p[0]), ys = o.pixels.map((p) => p[1]);
      return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
    };
    out.sort((a, b) => area(b) - area(a));
    return out;
  }

  /** Face, kept for faceKeep s when the hand hides it. now: seconds. */
  processFace(video, now) {
    if (!this.faceDet) return null;
    const w = video.videoWidth, h = video.videoHeight;
    const res = this.faceDet.detectForVideo(video, this.ts());
    let best = null;
    for (const d of res.detections || []) {
      const bb = d.boundingBox;
      if (!best || bb.width * bb.height > best.bb.width * best.bb.height) best = { bb, kps: d.keypoints };
    }
    if (best) {
      const { bb, kps } = best;
      const nose = kps && kps.length >= 3 ? [kps[2].x * w, kps[2].y * h] : [bb.originX + bb.width / 2, bb.originY + bb.height * 0.55];
      this.face = { nose, height: Math.max(bb.height, 1), box: [bb.originX, bb.originY, bb.width, bb.height], t: now };
    } else if (this.face && now - this.face.t > this.faceKeep) this.face = null;
    return this.face;
  }

  close() {
    this.hands?.close(); this.faceDet?.close();
    this.hands = this.faceDet = null;
  }
}

/** Draw the 21-point skeleton (asl/tracker.py draw_skeleton) on a canvas in video pixels. */
export function drawSkeleton(ctx, pixels, color = "#00DCFF", joint = "#FFFFFF", scale = 1) {
  const C = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = 3 * scale; ctx.lineCap = "round";
  ctx.beginPath();
  for (const [a, b] of C) { ctx.moveTo(pixels[a][0], pixels[a][1]); ctx.lineTo(pixels[b][0], pixels[b][1]); }
  ctx.stroke();
  pixels.forEach((p, i) => {
    ctx.beginPath(); ctx.arc(p[0], p[1], ([4, 8, 12, 16, 20].includes(i) ? 6 : 4) * scale, 0, 6.29);
    ctx.fillStyle = joint; ctx.fill(); ctx.lineWidth = 1 * scale; ctx.stroke();
  });
  ctx.restore();
}
