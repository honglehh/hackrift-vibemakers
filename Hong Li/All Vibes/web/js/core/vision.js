// Camera -> MediaPipe -> letters, J / Z, word signs, guided signs, free signing (game/learn.py VisionWorker).
// Shared by Learn, the Digital Friend and Battle Royale. Each animation frame: vision.step(now) returns a
// snapshot; events (recognised moving letters and signs) queue up in vision.events.
import { cfg } from "./settings.js";
import { DATA, minConfidence } from "./data.js";
import { SignClassifier } from "./classifier.js";
import { DynamicRecognizer, signerMirror } from "./dynamic.js";
import { PairedWordSigns, WS, thresholdFor } from "./wordsigns.js";
import { SignGuide, FreeListener } from "./signguide.js";
import { HandPicker } from "./twohands.js";
import { Camera, Tracker, drawSkeleton } from "./tracker.js";

export const WHOLE_MATCH = 0.62;
export const wholeNeed = (id) => Math.max(WHOLE_MATCH, thresholdFor(id));

export class Vision {
  constructor({ clips = {}, numHands = cfg.TWO_HANDS ? 2 : 1 } = {}) {
    this.camera = new Camera();
    this.tracker = new Tracker({ numHands, face: true });
    this.classifier = new SignClassifier(DATA.classifier);
    this.minConf = minConfidence();
    this.dynamic = new DynamicRecognizer();
    this.words = new PairedWordSigns(clips);
    this.picker = new HandPicker();
    this.trail_letter = null;     // J or Z: draw the stroke
    this.sign_target = null;      // the word sign being asked for
    this.sign_extra = [];         // more word signs that also count (no guide drawn)
    this.extraGuides = {};
    this.sign_quiet = false;      // the sign is only a shortcut: no ring until the hand is in shape
    this.sign_refs = {};          // sign id -> your own reference start hand
    this.sign_all = false;        // dev readout: every word-sign score
    this.sign_free = false;       // free signing (Digital Friend)
    this.free_signs = [];
    this.free_spelling = false;
    this.free = null;
    this.guide = null;
    this.face = null;
    this.faceTick = 0;
    this.clip = null;             // a word-sign recording (dev mode)
    this.rec = null;              // letter-sample recording {label, buf, target}
    this.devEvents = [];
    this.events = [];
    this.snapshot = null;
    this.fps = 0;
    this.lastT = null;
    this.lastVideoTime = -1;
  }

  async start(videoEl = null) {
    if (videoEl) this.camera.video = videoEl;
    await Promise.all([this.camera.open(), this.tracker.init()]);
    return this;
  }

  stop() { this.camera.close(); this.tracker.close(); }

  setModel(model) { this.classifier.setModel(model); this.classifier.reset(); }

  startRecording(label, count) { this.rec = { label, buf: [], target: count }; }
  cancelRecording() { this.rec = null; this.clip = null; }
  startClip(label, seconds = 2.5, lead = 1.5) {
    const t = performance.now() / 1000;
    this.clip = { label, start: t + lead, end: t + lead + seconds, frames: [] };
  }
  get recording() { return this.rec !== null || this.clip !== null; }
  popEvents() { const e = this.events; this.events = []; return e; }

  /** Process the newest camera frame (if there is one). ctx: overlay canvas in video pixels. */
  step(now, ctx = null) {
    const video = this.camera.video;
    if (!this.camera.ready) return this.snapshot;
    if (video.currentTime === this.lastVideoTime) return this.snapshot;   // no new frame
    this.lastVideoTime = video.currentTime;
    if (this.lastT !== null) this.fps = 0.9 * this.fps + 0.1 / Math.max(now - this.lastT, 1e-3);
    this.lastT = now;
    const W = video.videoWidth, H = video.videoHeight;
    if (ctx) {
      if (ctx.canvas.width !== W || ctx.canvas.height !== H) { ctx.canvas.width = W; ctx.canvas.height = H; }
      ctx.clearRect(0, 0, W, H);
    }
    const hands = this.tracker.processHands(video);
    const picked = this.picker.pick(hands, now);
    let pred = null, dynScores = {}, frameRec = null;
    const { hand, other } = picked;
    if (picked.switched) { this.classifier.reset(); this.dynamic.reset(); this.words.swap(); }
    if (hand) {
      pred = this.classifier.predict(hand.features, this.minConf);
      if (picked.overlap) {
        this.classifier.reset();
        pred = { ...pred, label: null, reason: "hands overlap - keep your other hand away" };
      }
      this.dynamic.update(hand.raw, hand.features, hand.handedness, now, hand.pixels);
      dynScores = this.dynamic.scores();
      const ev = this.dynamic.detect();
      if (ev) this.events.push(ev);
      frameRec = this.words.update(hand.raw, hand.features, hand.handedness, now, H, hand.pixels, other);
      if (this.sign_target && !this.clip) {
        const e = this.matchWhole(this.sign_target);
        if (e) { this.events.push(e); this.guide?.reset(); }
      }
      for (const extra of this.sign_extra) {
        if (this.clip) break;
        const e = this.matchWhole(extra);
        if (e) this.events.push(e);
      }
      const c = this.clip;
      if (c && c.start <= now && now <= c.end) c.frames.push(frameRec);
      if (this.rec) {
        this.rec.buf.push(Array.from(hand.features));
        if (this.rec.buf.length >= this.rec.target) {
          this.devEvents.push({ kind: "samples", label: this.rec.label, data: this.rec.buf });
          this.rec = null;
        }
      }
      if (ctx) {
        let color = pred.label ? "#3CDC82" : "#00C8FF";
        if (this.recording) color = "#FF4646";
        const s = H / 720;
        if (other) drawSkeleton(ctx, other.pixels, "#9696A0", "#C8C8CD", s);
        drawSkeleton(ctx, hand.pixels, color, "#FFFFFF", s);
        if (this.trail_letter) {
          const pts = this.dynamic.trail(this.trail_letter);
          if (pts.length > 1) polyline(ctx, pts, "#FFC43C", 6 * s);
        }
      }
    } else {
      this.classifier.reset();
      this.dynamic.markGap(now);
      this.words.markGap(now);
    }
    if (!this.sign_free) this.free = null;
    const free = this.sign_free ? this.freeStep(video, hand, now, pred) : null;
    const guide = this.sign_free ? null : this.guideStep(video, hand, now, ctx);
    const c = this.clip;
    if (c && now > c.end) { this.devEvents.push({ kind: "clip", label: c.label, data: c.frames }); this.clip = null; }
    const tgt = this.sign_target;
    let signScore = this.words.lastScore[0] === tgt ? this.words.lastScore[1] : 0;
    if (!this.words.frames.length) signScore = 0;
    if (guide) {
      const need = this.words.hasYours(tgt) ? WS.consts.MATCH_THRESHOLD : wholeNeed(tgt);
      signScore = Math.max(guide.progress, signScore > 0.45 ? Math.min(1, signScore / need) : 0);
    }
    let rec = null;
    if (this.rec) rec = { label: this.rec.label, done: this.rec.buf.length, total: this.rec.target };
    if (this.clip) {
      const total = this.clip.end - this.clip.start;
      rec = { label: this.clip.label, done: Math.max(0, Math.min(total, now - this.clip.start)), total,
        lead: Math.max(0, this.clip.start - now), clip: true };
    }
    this.snapshot = { t: now, size: [W, H], hand, other, overlap: picked.overlap, pred, dyn: dynScores,
      dyn_state: { J: this.dynamic.state("J"), Z: this.dynamic.state("Z") }, fps: this.fps, rec,
      sign_score: signScore, sign_all: this.sign_all && hands.length ? this.words.scores() : {}, guide, free,
      face: this.face };
    return this.snapshot;
  }

  matchWhole(id) {
    if (this.words.hasYours(id)) {
      const ev = this.words.detect(id, null, "yours");
      if (ev) return ev;
    }
    return this.words.detect(id, wholeNeed(id));
  }

  trackFace(video, now) {
    this.faceTick++;
    if (this.faceTick % 2 === 0 || !this.face) this.face = this.tracker.processFace(video, now);
  }

  freeStep(video, hand, now, pred) {
    const ids = this.free_signs.join(",");
    if (!this.free || this.free.idsKey !== ids) {
      this.free = new FreeListener(this.free_signs, this.sign_refs, (x) => this.words.scores(x));
      this.free.idsKey = ids;
    }
    this.free.spelling = this.free_spelling;
    this.trackFace(video, now);
    const mirror = hand ? signerMirror(hand.handedness) : false;
    for (const ev of this.free.update(hand, this.face, now, mirror, pred ? pred.label : null)) {
      this.events.push(ev);
      this.words.reset();
    }
    const [best, p] = this.free.best;
    return { best, progress: p, moving: this.free.moving, pending: this.free.pending,
      undo: this.free.undo.active ? this.free.undo.progress : 0 };
  }

  guideStep(video, hand, now, ctx) {
    const tgt = this.sign_target;
    if (!tgt || this.clip || !WS.byId[tgt]) { this.guide = null; return null; }
    if (!this.guide || this.guide.sign_id !== tgt) this.guide = new SignGuide(tgt, this.sign_refs[tgt] || null);
    this.trackFace(video, now);
    const mirror = hand ? signerMirror(hand.handedness) : false;
    const st = this.guide.update(hand, this.face, now, mirror);
    for (const extra of this.sign_extra) {
      if (!WS.byId[extra]) continue;
      const g = this.extraGuides[extra] || (this.extraGuides[extra] = new SignGuide(extra, this.sign_refs[extra] || null));
      if (g.update(hand, this.face, now, mirror).stage === "done") {
        this.events.push({ letter: extra, score: 1 });
        g.reset();
        this.words.reset();
      }
    }
    for (const k of Object.keys(this.extraGuides)) if (!this.sign_extra.includes(k)) delete this.extraGuides[k];
    const out = { stage: st.stage, progress: st.progress, hint: st.hint, shape_ok: st.shape_ok, place_ok: st.place_ok,
      face: !!this.face, needs_face: !!this.guide.place };
    if (st.stage === "done") {
      this.events.push({ letter: tgt, score: 1 });
      this.guide.reset();
      this.words.reset();
    }
    if (ctx && !(this.sign_quiet && st.stage === "shape" && !st.shape_ok)) drawGuide(ctx, st, video.videoHeight / 720);
    return out;
  }
}

function polyline(ctx, pts, color, w) {
  ctx.save();
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.stroke();
  const l = pts[pts.length - 1];
  ctx.beginPath(); ctx.arc(l[0], l[1], w * 1.6, 0, 6.29); ctx.fill();
  ctx.restore();
}

function drawGuide(ctx, st, s) {
  if (st.stage === "shape" && st.aim) {
    ctx.save();
    ctx.strokeStyle = st.place_ok ? "#3CDC82" : "#FFC43C";
    ctx.lineWidth = 4 * s;
    ctx.setLineDash([18 * s, 12 * s]);
    ctx.beginPath(); ctx.arc(st.aim[0], st.aim[1], Math.max(12, st.aim_radius), 0, 6.29); ctx.stroke();
    ctx.restore();
  }
  if (st.stage === "move" && st.trail.length > 1) polyline(ctx, st.trail, "#E64D8D", 6 * s);
}
