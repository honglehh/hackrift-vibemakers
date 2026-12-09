// Learn mode (game/learn.py): letters, words and word signs with a live coach, the hand outline,
// Start ASL videos, J / Z trails, a word picker - and developer mode (record your own signs, retrain).
import { cfg, prefs, savePrefs, WORD_STYLES } from "../core/settings.js";
import { DATA, saveOwnModel, forgetOwnModel, ownModel, reloadBaseModel } from "../core/data.js";
import { Vision, wholeNeed } from "../core/vision.js";
import { Coach } from "../core/coach.js";
import { WS } from "../core/wordsigns.js";
import { normalizeLandmarks } from "../core/features.js";
import { randomPrompt, allWords, allLetters, pickedRows, isWordSign, label } from "../core/prompts.js";
import { videoSign, embed } from "../core/startasl.js";
import * as store from "../core/store.js";
import { drawHand, drawDiagram, handFit } from "../ui/handart.js";
import { currentTheme } from "../ui/themes.js";
import { el, toast } from "../ui/dom.js";
import { go } from "../app.js";

const COACH_AFTER = 1.5;
const DEV_LETTERS = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ", "NONE"];
const CLIP_SECONDS = 2.5, CLIP_LEAD = 1.5, MIN_SAMPLES_FOR_REFERENCE = 10;
const PLACE_WORDS = { forehead: "at your forehead", face: "in front of your face", chin: "at your chin / mouth", chest: "on your chest" };
const LEVEL = { 1: "easy", 2: "medium", 3: "hard" };
const STYLE_FLASH = { spell: "Words: fingerspell them", sign: "Words: make their ASL sign", both: "Words: spell or sign" };

export function tipSteps(tip, most = 3) {
  let parts = (tip || "").split(/(?<=[.;!])\s+|,?\s+(?:and\s+)?then\s+/).map((p) => p.trim().replace(/^[ .;,]+|[ .;,]+$/g, "")).filter(Boolean)
    .map((p) => p[0].toUpperCase() + p.slice(1));
  if (parts.length > most) parts = parts.slice(0, most - 1).concat([parts.slice(most - 1).join("; ")]);
  return parts;
}

const now = () => performance.now() / 1000;

export async function open(root, params) {
  const L = new Learn(root, params.get("dev") === "1");
  await L.start();
  return L;
}

class Learn {
  constructor(root, dev) {
    this.root = root;
    this.devWanted = dev && cfg.DEV_TOOLS_AVAILABLE;
    this.difficulty = null;
    this.mode = null;                       // null = mixed | "alphabet" | "word"
    this.style = prefs.word_style;
    this.score = 0; this.streak = 0; this.best = 0; this.lettersDone = 0;
    this.coach = new Coach(); this.coachHint = null;
    this.showOverlay = true; this.ov = null; this.ovHand = false; this.ovMirror = false;
    this.flash = null;
    this.prompt = null;
    this.dev = false; this.devItem = "A"; this.devCounts = {}; this.devStatus = ["", "muted"]; this.clearArmed = 0; this.training = false;
    this.picked = new Set(prefs.learn_words);
    this.picker = null;
    this.alive = true;
    this.build();
  }

  // ---- page ------------------------------------------------------------------------------
  build() {
    const th = currentTheme();
    this.video = el("video", { playsinline: true, muted: true });
    this.overlay = el("canvas");
    this.outline = el("canvas");
    this.camMsg = el("div", { class: "overlay-msg" }, "Starting camera + hand tracker...",
      el("div", { class: "note" }, "Allow camera access when your browser asks."));
    this.flashEl = el("div", { class: "card learn-flash hidden" });
    this.recBar = el("div", { class: "rec-bar hidden" });
    this.countdown = el("div", { class: "card rec-count hidden" });
    this.devStrip = el("div", { class: "dev-strip hidden" });
    this.pill = el("div", { class: "cam-pill hidden" });
    this.cam = el("div", { class: "learn-cam" }, this.video, this.overlay, this.outline, this.devStrip, this.pill,
      this.flashEl, this.countdown, this.recBar, this.camMsg);
    // status
    this.stTile = el("div", { class: "st-tile" }, "-");
    this.stHead = el("div", { class: "st-head" }, "No hand in view");
    this.stSub = el("div", { class: "st-sub muted" }, "show one hand to the camera");
    this.stPct = el("div", { class: "st-pct" }, "0%");
    this.stBar = el("i");
    this.stNeed = el("div", { class: "st-need" });
    this.stDbg = el("div", { class: "st-dbg hidden" });
    const status = el("div", { class: "card learn-status" }, this.stTile,
      el("div", { class: "st-text" }, el("div", { class: "label" }, "Detected"), this.stHead, this.stSub),
      el("div", { class: "st-match" }, el("div", { class: "row" }, el("span", { class: "label" }, "Match"), this.stPct),
        el("div", { class: "bar" }, this.stBar, this.stNeed), el("div", { class: "note", style: "text-align:right" }, "line = needed")),
      this.stDbg);
    // panel
    this.kindChip = el("span", { class: "chip soft" });
    this.altPill = el("span", { class: "chip", style: "background:var(--accent2);color:#fff" });
    this.altBar = el("div", { class: "bar thin" }, el("i", { style: "background:var(--accent2)" }));
    this.tiles = el("div", { class: "tiles" });
    const promptCard = el("div", { class: "card learn-prompt" }, el("div", { class: "row between" }, this.kindChip,
      el("div", { class: "alt-wrap" }, this.altPill, this.altBar)), this.tiles);
    this.ring = el("canvas", { width: 360, height: 460, class: "ring-canvas" });
    // the dedicated Start ASL video space: shown whenever the current sign or word has a clip
    this.videoFrame = el("div", { class: "learn-video-frame" });
    this.videoCap = el("span", { class: "learn-video-cap" });
    this.videoCard = el("div", { class: "card learn-video hidden" },
      el("div", { class: "row between" }, el("span", { class: "label" }, "Watch how it's signed"), this.videoCap), this.videoFrame);
    this.videoSign = null;
    this.targetCard = el("div", { class: "card learn-target" }, this.ring);
    this.howCard = el("div", { class: "card learn-how" });
    this.devPanel = el("div", { class: "card learn-dev hidden" });
    this.footer = el("div", { class: "learn-footer" });
    this.scoreEl = el("span", { class: "chip" });
    this.streakEl = el("span", { class: "chip soft" });
    const top = el("div", { class: "topbar" },
      el("button", { class: "btn small", onclick: () => go("/") }, "‹ Menu"),
      el("div", { class: "title" }, "Learn"), this.scoreEl, this.streakEl, el("div", { class: "spacer" }),
      cfg.DEV_TOOLS_AVAILABLE ? el("button", { class: "btn small square", title: "Developer mode: record your own letters and word signs (F12)",
        onclick: () => this.toggleDev() }, "Record my own signs") : "");
    this.page = el("div", { class: "learn" }, top,
      el("div", { class: "learn-grid" },
        el("div", { class: "learn-left" }, this.cam, status),
        el("div", { class: "learn-right" }, promptCard, this.videoCard, this.targetCard, this.howCard, this.devPanel, this.footer)));
    this.root.append(this.page);
    this.onKey = (e) => this.key(e);
    addEventListener("keydown", this.onKey);
    this.renderFooter();
    void th;
  }

  async start() {
    await applyStoredRefs();
    const [clips, refs] = await Promise.all([store.loadClips(), store.wordRefs()]);
    this.vision = new Vision({ clips });
    this.vision.sign_refs = refs;
    this.nextPrompt();
    try {
      await this.vision.start(this.video);
    } catch (e) {
      this.camMsg.replaceChildren(el("div", { style: "color:var(--bad)" }, "Camera / tracker problem"),
        el("div", {}, String(e.message || e)), el("div", { class: "note" }, "Check the browser's camera permission (the icon in the address bar), then reload."));
      return;
    }
    this.camMsg.classList.add("hidden");
    if (this.devWanted) this.toggleDev();
    const loop = () => {
      if (!this.alive) return;
      try { this.frame(now()); } catch (e) { console.error(e); }
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    removeEventListener("keydown", this.onKey);
    this.vision?.stop();
    this.picker?.remove();
  }

  // ---- prompt flow ----------------------------------------------------------------------
  get target() {
    return this.prompt && this.step < this.prompt.sequence.length ? this.prompt.sequence[this.step] : null;
  }

  nextPrompt() {
    const t = now();
    this.step = 0; this.hold = 0; this.cooldownUntil = 0; this.letterStarted = t; this.wordDoneAt = null; this.lastT = null;
    if (this.dev) {
      const L = this.devItem;
      this.prompt = { id: -1, text: L, type: isWordSign(L) ? "word" : "alphabet", difficulty: 0, sequence: L === "NONE" ? [] : [L], alt_sign: null };
    } else {
      this.prompt = randomPrompt(this.difficulty, this.mode, this.prompt ? this.prompt.id : null, this.style, this.picked);
    }
    this.renderPrompt();
    this.renderVideo();
  }

  completeLetter(t) {
    if (this.dev) {
      this.step += 1; this.hold = 0; this.wordDoneAt = t;
      this.say(`${label(this.devItem)} recognised`, "good", 1.0);
      this.renderPrompt();
      return;
    }
    this.score += cfg.POINTS_PER_LETTER + Math.max(0, Math.floor(5 - (t - this.letterStarted)));
    this.lettersDone += 1; this.step += 1; this.hold = 0;
    this.cooldownUntil = t + cfg.COOLDOWN_SECONDS; this.letterStarted = t;
    if (this.step >= this.prompt.sequence.length) {
      if (this.prompt.type === "word") this.score += cfg.WORD_BONUS_PER_LETTER * this.prompt.sequence.length;
      this.streak += 1; this.best = Math.max(this.best, this.streak); this.wordDoneAt = t;
      this.say(this.prompt.type === "alphabet" ? "Nice!" : "Word complete!", "good", 1.2);
    }
    this.renderPrompt();
  }

  completeWordBySign(id, t) {
    const left = this.prompt.sequence.length - this.step;
    this.score += left * cfg.POINTS_PER_LETTER + Math.max(0, Math.floor(5 - (t - this.letterStarted)));
    this.score += cfg.WORD_BONUS_PER_LETTER * this.prompt.sequence.length;
    this.lettersDone += left; this.step = this.prompt.sequence.length; this.hold = 0;
    this.streak += 1; this.best = Math.max(this.best, this.streak); this.wordDoneAt = t;
    this.say(`Signed it: ${label(id)}!`, "good", 1.2);
    this.renderPrompt();
  }

  skip() {
    if (this.dev) return;
    this.streak = 0;
    this.say("Skipped", "warn", 0.8);
    this.nextPrompt();
  }

  update(snap, events, t) {
    if (this.wordDoneAt !== null) {
      if (t - this.wordDoneAt > 1.2) this.nextPrompt();
      return;
    }
    const target = this.target;
    if (!target || !snap) return;
    const sign = DATA.signs[target];
    const alt = this.prompt.alt_sign;
    if (alt && !this.dev && t >= this.cooldownUntil) {
      if (events.some((e) => e.letter === alt)) { this.completeWordBySign(alt, t); return; }
    }
    this.updateCoach(snap, sign, target, t);
    if (sign && (sign.motion === "dynamic" || sign.motion === "sign")) {
      const ev = events.find((e) => e.letter === target);
      if (ev && t >= this.cooldownUntil) {
        this.say(`${label(target)} ${sign.motion === "sign" ? "sign" : "motion"} recognised (${ev.score.toFixed(2)})`, "good", 0.9);
        this.completeLetter(t);
      }
      return;
    }
    if (this.lastT === snap.t) return;
    const dt = this.lastT === null ? 0 : Math.min(snap.t - this.lastT, 0.1);
    this.lastT = snap.t;
    const valid = snap.pred && snap.pred.label === target && t >= this.cooldownUntil;
    this.hold = valid ? this.hold + dt : 0;
    if (this.hold >= cfg.HOLD_SECONDS) this.completeLetter(t);
  }

  signingAlt(snap) {
    if (!(this.prompt && this.prompt.alt_sign && !this.dev)) return false;
    const g = (snap && snap.guide) || {};
    return !!(g.shape_ok || g.stage === "move" || (snap && snap.sign_score > 0.25));
  }

  updateCoach(snap, sign, target, t) {
    const hand = snap.hand, pred = snap.pred;
    const trying = t - this.letterStarted > COACH_AFTER && t >= this.cooldownUntil;
    const right = pred && pred.label === target;
    if (!sign || !hand || !trying || right || this.dev || sign.motion === "sign") {
      this.coach.reset(); this.coachHint = null;
      return;
    }
    this.coachHint = this.coach.update(hand.features, sign.ref, target, pred, t);
  }

  // ---- every frame ---------------------------------------------------------------------------
  frame(t) {
    const v = this.vision;
    const ctx = this.overlay.getContext("2d");
    const snap = v.step(t, ctx);
    const events = v.popEvents();
    this.devPoll();
    if (!this.picker) this.update(snap, events, t);
    const tgt = this.target;
    v.trail_letter = tgt === "J" || tgt === "Z" ? tgt : null;
    const alt = this.prompt && !this.dev ? this.prompt.alt_sign : null;
    v.sign_target = isWordSign(tgt) ? tgt : (alt && tgt ? alt : null);
    v.sign_quiet = !!alt && !isWordSign(tgt);
    if (!snap) return;
    this.drawOutline(snap);
    this.renderStatus(snap);
    this.renderTarget(snap, t);
    this.renderVideoCard(snap);
    this.renderHow(t);
    this.renderAlt(snap);
    this.renderTop();
    if (this.dev) this.renderDev(snap);
    if (this.flash && t > this.flash.until) { this.flashEl.classList.add("hidden"); this.flash = null; }
  }

  say(text, kind = "good", seconds = 1.2) {
    this.flash = { until: now() + seconds };
    this.flashEl.textContent = text;
    this.flashEl.style.color = `var(--${kind})`;
    this.flashEl.classList.remove("hidden");
  }

  // ---- drawing ---------------------------------------------------------------------------------
  drawOutline(snap) {
    const c = this.outline, [W, H] = snap.size;
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    const target = this.target;
    const sign = target && DATA.signs[target];
    const show = this.showOverlay && sign && !(snap.guide && snap.guide.stage === "move") && !this.picker;
    this.pill.classList.toggle("hidden", !show);
    if (!show) return;
    const hand = snap.hand;
    let goal, alpha;
    if (hand) {
      const p = hand.pixels;
      goal = [p[0][0], p[0][1], Math.max(30, Math.hypot(p[9][0] - p[0][0], p[9][1] - p[0][1]))];
      this.ovMirror = String(hand.handedness).toLowerCase().startsWith("l");
      alpha = 0.6;
    } else {
      goal = [W / 2, H - H * 0.2, H * 0.19];
      alpha = 0.35;
    }
    if (!this.ov || !!hand !== this.ovHand) this.ov = goal;
    else this.ov = this.ov.map((o, i) => o + (goal[i] - o) * 0.35);
    this.ovHand = !!hand;
    const th = currentTheme();
    drawHand(ctx, sign.ref, [this.ov[0], this.ov[1]], this.ov[2], { mirror: this.ovMirror, alpha, ink: th.ink, fill: "#FFFFFF",
      letter: target === "J" || target === "Z" ? target : "" });
    const txt = `fit your hand into the ${label(target)} outline  (O hides it)`;
    if (this.pill.textContent !== txt) this.pill.textContent = txt;
  }

  renderStatus(snap) {
    const pred = snap.pred;
    let sym, tileCls, head, sub, color;
    if (!pred) [sym, tileCls, head, sub, color] = ["-", "", "No hand in view", "show one hand to the camera", "var(--muted)"];
    else if (pred.label) [sym, tileCls, head, sub, color] = [pred.label, "good", `Looks like ${label(pred.label)}`, "hold it steady to fill the ring", "var(--good)"];
    else [sym, tileCls, head, sub, color] = ["?", "", "Not sure yet", pred.reason || "adjust your hand a little", "var(--text)"];
    setText(this.stTile, sym);
    this.stTile.className = `st-tile ${tileCls}`;
    setText(this.stHead, head); this.stHead.style.color = color;
    setText(this.stSub, sub);
    const conf = pred ? pred.confidence : 0;
    let need = cfg.CONFIDENCE_THRESHOLD;
    if (pred && DATA.signs[pred.top_label]) need = Math.max(need, DATA.signs[pred.top_label].min_conf);
    setText(this.stPct, `${Math.round(conf * 100)}%`);
    this.stPct.style.color = conf >= need ? "var(--good)" : "var(--text)";
    this.stBar.style.width = `${Math.min(100, conf * 100)}%`;
    this.stBar.style.background = conf >= need ? "var(--good)" : "var(--accent)";
    this.stNeed.style.left = `${need * 100}%`;
    this.stDbg.classList.toggle("hidden", !(this.dev && pred));
    if (this.dev && pred) {
      let dbg = pred.top3.map(([k, v]) => `${k}:${v.toFixed(2)}`).join("  ") + `   margin ${pred.margin.toFixed(2)}`;
      dbg += "   " + Object.entries(snap.dyn || {}).map(([k, v]) => `${k}~${v.toFixed(2)}`).join("  ");
      const all = snap.sign_all || {};
      const top = Object.keys(all).sort((a, b) => all[b] - all[a]).slice(0, 2);
      if (top.length) dbg += "   " + top.map((k) => `${k}:${all[k].toFixed(2)}`).join("  ");
      setText(this.stDbg, dbg);
    }
  }

  renderTop() {
    setText(this.scoreEl, this.dev ? "DEV MODE" : `Score ${this.score}`);
    setText(this.streakEl, this.dev ? "scores paused" : `Streak ${this.streak} · best ${this.best} · ${this.lettersDone} letters`);
  }

  renderPrompt() {
    const p = this.prompt;
    const seq = p.sequence.length ? p.sequence : [p.text];
    const hasSign = seq.some(isWordSign);
    let kind = p.type === "alphabet" ? "LETTER" : hasSign && seq.length === 1 ? "SIGN THIS WORD" : p.alt_sign ? "WORD" : "SPELL THIS WORD";
    if (LEVEL[p.difficulty]) kind += `  ·  ${LEVEL[p.difficulty]}`;
    if (this.dev) kind = hasSign ? "DEV TEST - sign it to check the match" : "DEV TEST - hold it to check the model";
    this.kindChip.textContent = kind;
    this.kindChip.className = this.dev ? "chip" : "chip soft";
    const alt = !this.dev && p.alt_sign;
    this.altPill.classList.toggle("hidden", !alt);
    if (alt) this.altPill.textContent = `or sign ${label(alt)}`;
    this.tiles.replaceChildren(...seq.map((c, i) => el("div", {
      class: `tile ${i < this.step ? "done" : i === this.step ? "now" : ""} ${isWordSign(c) ? "word" : ""}`,
    }, isWordSign(c) ? label(c) : c)));
  }

  renderAlt(snap) {
    const on = this.signingAlt(snap);
    this.altBar.classList.toggle("hidden", !on);
    if (on) this.altBar.firstChild.style.width = `${Math.min(100, (snap.sign_score || 0) * 100)}%`;
  }

  /** The target card: the progress ring + how the hand looks (or the Start ASL clip for a word sign). */
  renderTarget(snap, t) {
    let target = this.target;
    if (target && this.signingAlt(snap) && DATA.signs[this.prompt.alt_sign]) target = this.prompt.alt_sign;
    const sign = target && DATA.signs[target];
    const c = this.ring, ctx = c.getContext("2d");
    const th = currentTheme();
    const W = 360, Hh = 230;
    if (c.width !== W * 2) { c.width = W * 2; c.height = Hh * 2; c.style.width = `${W}px`; }
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, W, Hh);
    const col = 150, cx = col / 2, cy = Hh / 2 - 8, RR = 62;
    const txt = (s, x, y, font, color, align = "center") => {
      ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = "middle"; ctx.fillText(s, x, y);
    };
    if (!target) {
      if (this.dev && this.devItem === "NONE") {
        txt("NONE (invalid) class", W / 2, 60, "26px Boogaloo", th.warn);
        wrap(ctx, "Record half-open hands, wiggles and transitions between letters so they get rejected.", W - 40)
          .forEach((l, i) => txt(l, W / 2, 100 + i * 22, "15px system-ui", th.text));
      } else txt("OK!", W / 2, Hh / 2, "60px Boogaloo", th.good);
      return;
    }
    const msgLines = (msg, color, width) => wrap(ctx, msg, width, "14px system-ui").slice(0, 2).reverse()
      .forEach((l, i) => txt(l, cx, Hh - 14 - i * 18, "14px system-ui", color));
    if (sign.motion === "sign") {
      const score = snap.sign_score || 0, guide = snap.guide || {};
      const moving = guide.stage === "move";
      ring(ctx, cx, cy, RR, Math.min(score, 1), moving ? th.accent2 : score >= 0.3 ? th.good : th.accent, th.track);
      let msg = guide.hint || "make the starting hand shape";
      if (guide.needs_face && !guide.face && !moving) msg += " (face not found: place not checked)";
      msgLines(msg, moving ? th.accent2 : th.accent, col - 8);
      if (sign.two) txt("two hands", cx, 12, "14px system-ui", th.accent2);
      const lines = wrap(ctx, label(target), 2 * RR - 16, "28px Boogaloo");
      lines.slice(0, 2).forEach((l, i) => txt(l, cx, cy + 2 + (i - (Math.min(lines.length, 2) - 1) / 2) * 28, "28px Boogaloo", th.text));
    } else if (sign.motion === "dynamic") {
      const [state, arm] = (snap.dyn_state || {})[target] || ["idle", 0];
      const shape = target === "Z" ? "point your index finger" : "raise your pinky";
      let msg, color;
      if (state === "drawing") {
        ring(ctx, cx, cy, RR, Math.min((snap.dyn[target] || 0) / cfg.DYNAMIC_MATCH_THRESHOLD, 1), th.warn, th.track);
        [msg, color] = [`now draw the ${target}!`, th.warn];
      } else if (state === "arming") {
        ring(ctx, cx, cy, RR, arm, th.accent, th.track);
        [msg, color] = ["hold still...", th.accent];
      } else {
        ring(ctx, cx, cy, RR, 0, th.accent, th.track);
        [msg, color] = [`${shape} & hold still`, th.muted];
      }
      msgLines(msg, color, col - 4);
      txt(target, cx, cy + 4, "70px Boogaloo", th.text);
    } else {
      const frac = this.hold / cfg.HOLD_SECONDS;
      ring(ctx, cx, cy, RR, frac, frac > 0 ? th.good : th.accent, th.track);
      if (t < this.cooldownUntil) txt("get ready...", cx, Hh - 16, "14px system-ui", th.muted);
      txt(target, cx, cy + 4, "70px Boogaloo", th.text);
    }
    const ref = [col, 10, W - col - 8, Hh - 20];
    ctx.fillStyle = "#fff"; roundRect(ctx, ...ref, 12); ctx.fill();
    const box = [ref[0], ref[1] + 22, ref[2], ref[3] - 22];
    const fit = handFit(sign.ref, box);
    drawDiagram(ctx, box, sign.ref, fit, false, th.ink, th.panel_hi);
    if (snap.hand) drawDiagram(ctx, box, snap.hand.features, fit, true, th.ink);
    const cap = sign.motion === "sign" ? `${label(target)} starts like this` : `how ${target} looks`;
    txt(cap.toUpperCase(), ref[0] + 10, ref[1] + 12, "13px Boogaloo", th.muted, "left");
    if (snap.hand) txt("— YOU", ref[0] + ref[2] - 10, ref[1] + 12, "13px Boogaloo", th.ink, "right");
  }

  renderHow(t) {
    if (this.dev) { this.howCard.classList.add("hidden"); return; }
    this.howCard.classList.remove("hidden");
    const target = this.target;
    const sign = target && DATA.signs[target];
    const struggling = target && t - this.letterStarted > cfg.STRUGGLE_SECONDS;
    this.howCard.classList.toggle("stuck", !!struggling);
    const key = `${target}|${this.coachHint}`;
    if (key === this.howKey) return;
    this.howKey = key;
    this.howCard.classList.toggle("hidden", !sign);
    if (!sign) { this.howCard.replaceChildren(); return; }
    const word = sign.motion === "sign";
    const chips = word ? [PLACE_WORDS[sign.place] || "in front of you"].concat(sign.two ? ["both hands"] : [])
      : [sign.motion === "dynamic" ? "draw it in the air" : "hold it still"];
    const steps = tipSteps(sign.tip);
    this.howCard.replaceChildren(
      el("div", { class: "row between" }, el("div", {}, el("div", { class: "label" }, "How to sign"),
        el("div", { class: "how-name" }, label(target))),
      el("div", { class: "chips" }, ...chips.map((c) => el("span", { class: `chip ${c === "both hands" ? "warn" : "soft"}` }, c)))),
      this.coachHint ? el("div", { class: "coach" }, this.coachHint) : "",
      el("ol", { class: `steps ${this.coachHint ? "dim" : ""}` }, ...steps.map((s) => el("li", {}, s))),
    );
  }

  /** The video card follows the current step: the sign being made, its "or sign" shortcut, or the word's sign. */
  renderVideoCard(snap) {
    let target = this.target;
    if (target && this.prompt && this.prompt.alt_sign && this.signingAlt(snap)) target = this.prompt.alt_sign;
    const vs = this.prompt ? videoSign(isWordSign(target) ? target : null, this.prompt.alt_sign,
      this.prompt.type === "word" ? this.prompt.text : null) : null;
    if (vs === this.videoSign) return;
    this.videoSign = vs;
    this.videoFrame.replaceChildren(...(vs ? [embed(vs)] : []));
    this.videoCap.textContent = vs ? `Start ASL: ${label(vs)}` : "";
    this.videoCard.classList.toggle("hidden", !vs);
  }

  renderFooter() {
    const diff = { null: "any", 1: "easy", 2: "medium", 3: "hard" }[this.difficulty];
    const mode = { null: "mixed", alphabet: "letters", word: "words" }[this.mode];
    const n = pickedRows(this.picked, this.mode, this.style).length;
    const picked = n ? `${n} picked` : "all";
    const style = { spell: "spell", sign: "sign", both: "spell or sign" }[this.style];
    const item = (key, name, value, fn, hl = false) => el("button", { class: "fchip", onclick: fn, title: `or press ${key}` },
      el("kbd", {}, key), el("span", { class: "muted" }, name), el("b", { style: hl ? "color:var(--accent2)" : "" }, value));
    this.footer.replaceChildren(
      item("1-3", "Level", diff, () => this.setDifficulty(this.difficulty === 3 ? null : (this.difficulty || 0) + 1)),
      item("M", "Mode", mode, () => this.setMode({ null: "alphabet", alphabet: "word", word: null }[this.mode])),
      item("T", "Words", style, () => this.cycleStyle()),
      item("P", "Pick", picked, () => this.openPicker(), picked !== "all"),
      el("div", { class: "keys muted" }, el("kbd", {}, "Space"), " skip  ", el("kbd", {}, "O"), " outline  ",
        el("button", { class: "btn small", onclick: () => this.skip() }, "Skip")));
  }

  setDifficulty(d) { this.difficulty = d; this.nextPrompt(); this.renderFooter(); }
  setMode(m) { this.mode = m; this.nextPrompt(); this.renderFooter(); }
  cycleStyle() {
    this.style = WORD_STYLES[(WORD_STYLES.indexOf(this.style) + 1) % WORD_STYLES.length];
    prefs.word_style = this.style; savePrefs();
    this.say(STYLE_FLASH[this.style], "accent", 1.4);
    this.prompt = null; this.nextPrompt(); this.renderFooter();
  }

  renderVideo() { this.howKey = null; }

  // ---- word picker -------------------------------------------------------------------------------
  openPicker() {
    if (this.dev || this.picker) return;
    const words = allWords(), letters = allLetters().map((p) => p.text);
    const sel = new Set([...this.picked].filter((w) => letters.includes(w) || words.some((x) => x.text === w)));
    const letterRow = el("div", { class: "pick-grid letters" });
    const nLetters = () => letters.filter((c) => sel.has(c)).length;
    const toggleLetters = () => { const all = nLetters() === letters.length; letters.forEach((c) => (all ? sel.delete(c) : sel.add(c))); render(); };
    const usable = (w) => this.style === "spell" || !!w.sign;
    const grid = el("div", { class: "pick-grid" });
    const count = el("span", { class: "chip soft" });
    const render = () => {
      letterRow.replaceChildren(...letters.map((c) => el("button", { class: `pick letter ${sel.has(c) ? "on" : ""}`,
        title: `practise the letter ${c}`, onclick: () => { sel.has(c) ? sel.delete(c) : sel.add(c); render(); } }, c)));
      grid.replaceChildren(...words.map((w) => el("button", {
        class: `pick ${sel.has(w.text) ? "on" : ""} lv${w.difficulty}`, disabled: !usable(w),
        title: usable(w) ? `${LEVEL[w.difficulty]}${w.sign ? " · has an ASL sign" : ""}` : "no ASL sign - fingerspell only (press T)",
        onclick: () => { sel.has(w.text) ? sel.delete(w.text) : sel.add(w.text); render(); } }, w.text, w.sign ? el("small", {}, " ✋") : "")));
      const nl = nLetters(), nw = sel.size - nl;
      count.textContent = sel.size ? [nl && `${nl} letter${nl === 1 ? "" : "s"}`, nw && `${nw} word${nw === 1 ? "" : "s"}`].filter(Boolean).join(" + ") + " picked"
        : "nothing picked = everything";
    };
    const level = (d) => {
      const ws = words.filter((w) => w.difficulty === d && usable(w)).map((w) => w.text);
      const all = ws.every((w) => sel.has(w));
      ws.forEach((w) => (all ? sel.delete(w) : sel.add(w)));
      render();
    };
    const close = () => {
      this.picker.remove(); this.picker = null;
      removeEventListener("keydown", this.pickKey, true);
      const same = sel.size === this.picked.size && [...sel].every((w) => this.picked.has(w));
      if (same) return;
      this.picked = sel;
      prefs.learn_words = [...sel].sort(); savePrefs();
      const nl = nLetters(), nw = sel.size - nl;
      this.say(sel.size ? `Practising ${[nl && `${nl} letter${nl === 1 ? "" : "s"}`, nw && `${nw} word${nw === 1 ? "" : "s"}`].filter(Boolean).join(" + ")}`
        : "Practising everything", "accent", 1.4);
      if (nw && !nl && this.mode === "alphabet") this.mode = "word";       // picked only words: show words
      else if (nl && !nw && this.mode === "word") this.mode = "alphabet";  // picked only letters: show letters
      else if (nl && nw) this.mode = null;                                 // both: mix them
      this.prompt = null; this.nextPrompt(); this.renderFooter();
    };
    this.pickKey = (e) => {
      const k = e.key.toLowerCase();
      if (["p", "enter", "escape"].includes(k)) { e.preventDefault(); e.stopPropagation(); close(); }
      else if (k === "a") { letters.forEach((c) => sel.add(c)); words.filter(usable).forEach((w) => sel.add(w.text)); render(); e.stopPropagation(); }
      else if (k === "l") { toggleLetters(); e.stopPropagation(); }
      else if (k === "n") { sel.clear(); render(); e.stopPropagation(); }
      else if (["1", "2", "3"].includes(k)) { level(+k); e.stopPropagation(); }
    };
    addEventListener("keydown", this.pickKey, true);
    render();
    this.picker = el("div", { class: "modal-back", onclick: (e) => { if (e.target === this.picker) close(); } },
      el("div", { class: "card modal" },
        el("div", { class: "row between" }, el("h2", {}, "Pick letters and words to practise"), count),
        el("div", { class: "note" }, "Click letters and words to pick them. Nothing picked = everything."
          + (this.style === "spell" ? "" : " Words without an ASL sign are greyed out while words are signed (T switches).")),
        el("div", { class: "toggle-row", style: "justify-content:flex-start;margin:10px 0" },
          el("button", { class: "btn small", onclick: () => { letters.forEach((c) => sel.add(c)); words.filter(usable).forEach((w) => sel.add(w.text)); render(); } }, "All (A)"),
          el("button", { class: "btn small", onclick: toggleLetters }, "A-Z (L)"),
          el("button", { class: "btn small", onclick: () => { sel.clear(); render(); } }, "None (N)"),
          ...[1, 2, 3].map((d) => el("button", { class: `btn small lvb${d}`, onclick: () => level(d) }, `${LEVEL[d]} (${d})`)),
          el("div", { class: "spacer" }),
          el("button", { class: "btn small primary", onclick: close }, "Done (P)")),
        el("div", { class: "label" }, "Letters"), letterRow,
        el("div", { class: "label", style: "margin-top:10px" }, "Words"), grid));
    document.body.append(this.picker);
  }

  // ---- keys ----------------------------------------------------------------------------------
  key(e) {
    if (e.target instanceof HTMLInputElement || this.picker) return;
    const k = e.key;
    if (k === "F12" && cfg.DEV_TOOLS_AVAILABLE) { e.preventDefault(); this.toggleDev(); return; }
    if (this.dev && this.devKey(e)) { e.preventDefault(); return; }
    if (k === "Escape") { go("/"); return; }
    const low = k.toLowerCase();
    if (low === "p" && !this.dev) this.openPicker();
    else if (k === " ") { e.preventDefault(); this.skip(); }
    else if (["0", "1", "2", "3"].includes(k)) this.setDifficulty(k === "0" ? null : +k);
    else if (low === "m") this.setMode(null);
    else if (low === "l") this.setMode("alphabet");
    else if (low === "w") this.setMode("word");
    else if (low === "o") this.showOverlay = !this.showOverlay;
    else if (low === "t") this.cycleStyle();
  }

  // ---- developer mode ----------------------------------------------------------------------------
  get devItems() { return DEV_LETTERS.concat(WS.signs.map((s) => s.id)); }

  async toggleDev() {
    this.dev = !this.dev;
    if (this.dev) {
      this.devItem = this.target || this.devItem;
      if (!this.devItems.includes(this.devItem)) this.devItem = "A";
      this.devCounts = await store.counts();
      this.devStatus = ["Dev mode: record your own letters and word signs", "accent"];
      this.vision.sign_all = true;
    } else {
      this.vision.cancelRecording();
      this.vision.sign_all = false;
    }
    this.devStrip.classList.toggle("hidden", !this.dev);
    this.devPanel.classList.toggle("hidden", !this.dev);
    this.footer.classList.toggle("hidden", this.dev);
    this.prompt = null;
    this.nextPrompt();
    this.renderDevPanel();
  }

  devSelect(step) {
    const items = this.devItems;
    this.devItem = items[(items.indexOf(this.devItem) + step + items.length) % items.length];
    this.clearArmed = 0;
    this.nextPrompt(); this.renderDevPanel();
  }

  devJump() {
    this.devItem = isWordSign(this.devItem) ? DEV_LETTERS[0] : WS.signs[0].id;
    this.clearArmed = 0;
    this.nextPrompt(); this.renderDevPanel();
  }

  devStatusSet(msg, kind) { this.devStatus = [msg, kind]; this.renderDevPanel(); }

  devRecord() {
    const L = this.devItem;
    if (isWordSign(L)) {
      this.vision.startClip(L, CLIP_SECONDS, CLIP_LEAD);
      this.devStatusSet(`Get ready to sign ${label(L)}: recording starts after the countdown and lasts ${CLIP_SECONDS.toFixed(1)} s`, "bad");
      return;
    }
    if (L !== "NONE" && DATA.signs[L].motion === "dynamic") {
      this.devStatusSet(`${L} is a motion letter: it's matched by its path, not recorded`, "warn");
      return;
    }
    const n = L === "NONE" ? cfg.DEV_SAMPLES_NONE : cfg.DEV_SAMPLES_PER_LETTER;
    this.vision.startRecording(L, n);
    this.devStatusSet(`Recording ${L}: ${L === "NONE" ? "move through random NON-letter shapes" : "hold the sign; shift it slightly for variety"}`, "bad");
  }

  async devPollAsync(ev) {
    if (ev.kind === "clip") {
      const name = label(ev.label);
      const frames = ev.data.filter(Boolean);
      if (frames.length < 10) {
        this.devStatusSet(`Too little hand in view for ${name} (${frames.length} frames) - not saved. Press R to try again.`, "warn");
        return;
      }
      await store.addClip(ev.label, frames);
      this.vision.words.setClips(await store.loadClips());
      this.devCounts = await store.counts();
      this.devStatusSet(`Saved your ${name} (${this.devCounts[ev.label] || 0} recordings). It is matched against them from now on - try it!`, "good");
    } else {
      await store.addSamples(ev.label, ev.data);
      this.devCounts = await store.counts();
      this.devStatusSet(`Saved ${ev.data.length} samples for ${ev.label} (${this.devCounts[ev.label] || 0} total). ENTER to retrain.`, "good");
    }
  }

  devPoll() {
    while (this.vision.devEvents.length) this.devPollAsync(this.vision.devEvents.shift()).catch((e) => this.devStatusSet(`Could not save: ${e.message}`, "bad"));
  }

  async devClear() {
    const L = this.devItem, t = now();
    if (t > this.clearArmed) {
      this.clearArmed = t + 3;
      this.devStatusSet(`Press DEL again within 3 s to delete ALL your ${label(L)} ${isWordSign(L) ? "recordings" : "samples"}`, "warn");
      return;
    }
    this.clearArmed = 0;
    if (isWordSign(L)) {
      const n = await store.deleteClips(L);
      this.vision.words.setClips(await store.loadClips());
      this.devCounts = await store.counts();
      this.devStatusSet(`Deleted ${n} recordings of ${label(L)}; back to the built-in version`, "warn");
      return;
    }
    const n = await store.deleteSamples(L);
    this.devCounts = await store.counts();
    this.devStatusSet(`Deleted ${n} samples for ${L}. ENTER to retrain.`, "warn");
  }

  async devSetReference(restore) {
    const L = this.devItem;
    if (L === "NONE") { this.devStatusSet("NONE has no reference hand", "muted"); return; }
    let feats = null, msg;
    if (isWordSign(L)) {
      if (restore) msg = `${label(L)} reference restored to the built-in hand`;
      else {
        const clips = (await store.loadClips())[L] || [];
        const firsts = clips.flatMap((c) => c.slice(0, Math.max(1, Math.floor(c.length / 3)))).map((f) => f.f);
        if (!firsts.length) { this.devStatusSet(`Record ${label(L)} first (R)`, "warn"); return; }
        feats = meanRef(firsts);
        msg = `${label(L)} reference hand set from how your recordings start`;
      }
    } else if (restore) msg = `${L} reference restored to the built-in shape`;
    else {
      const samples = (await store.loadSamples())[L] || [];
      if (samples.length < MIN_SAMPLES_FOR_REFERENCE) { this.devStatusSet(`Record ${L} first (need ${MIN_SAMPLES_FOR_REFERENCE}+ samples)`, "warn"); return; }
      feats = meanRef(samples);
      msg = `${L} reference set to the average of your ${samples.length} samples`;
    }
    await store.setRef(L, feats);
    this.vision.sign_refs = await store.wordRefs();
    this.vision.guide = null;
    this.devStatusSet(msg, "good");
  }

  async devRetrain() {
    if (this.training) return;
    const samples = await store.loadSamples();
    if (!Object.keys(samples).length) { this.devStatusSet("Record some letters first (R)", "warn"); return; }
    this.training = true;
    this.devStatusSet("Retraining on the server (~20 s); keep playing...", "accent");
    try {
      const res = await trainOnServer(samples);
      saveOwnModel(res.model);
      this.vision.setModel(res.model);
      this.devStatusSet(`New model loaded. ${res.report}`, "good");
    } catch (e) {
      this.devStatusSet(`Training failed: ${e.message || e}`, "bad");
    }
    this.training = false;
    this.renderDevPanel();
  }

  async devPublish() {
    if (this.publishing || this.training) return;
    const samples = await store.loadSamples();
    const n = Object.values(samples).reduce((a, r) => a + r.length, 0);
    if (!n) { this.devStatusSet("Record some letters first (R)", "warn"); return; }
    const letters = Object.keys(samples).filter((k) => samples[k].length).sort().join(" ");
    if (!confirm(`Train the built-in letter model on your ${n} recordings (${letters})?

They replace the shared recordings of those letters `
      + "in data/asl_game.db, and every player gets the new model once it is committed and deployed.")) return;
    this.publishing = true;
    this.devStatusSet("Training the built-in model on the server (~30 s)...", "accent");
    try {
      const res = await serverJob({ type: "publish", samples }, "published");
      this.vision.setModel(await reloadBaseModel());
      this.devStatusSet(`Built-in model updated for everyone. ${res.report}`, "good");
    } catch (e) {
      this.devStatusSet(`Publishing failed: ${e.message || e}`, "bad");
    }
    this.publishing = false;
    this.renderDevPanel();
  }

  devKey(e) {
    const k = e.key;
    if (k === "Escape" && this.vision.recording) {
      this.vision.cancelRecording();
      this.devStatusSet("Recording cancelled (nothing saved)", "warn");
      return true;
    }
    if (this.vision.recording) return true;
    if (k === "ArrowLeft" || k === "ArrowRight") this.devSelect(k === "ArrowLeft" ? -1 : 1);
    else if (k === "ArrowUp" || k === "ArrowDown") this.devJump();
    else if (k.toLowerCase() === "r") this.devRecord();
    else if (k === "Delete" || k === "Backspace") this.devClear();
    else if (k.toLowerCase() === "f") this.devSetReference(e.shiftKey);
    else if (k === "Enter") this.devRetrain();
    else if (k === " ") { /* no skipping in dev mode */ }
    else return false;
    return true;
  }

  renderDevPanel() {
    if (!this.dev) return;
    const L = this.devItem, words = isWordSign(L);
    const b = (text, fn, cls = "") => el("button", { class: `btn small square ${cls}`, onclick: fn }, text);
    const [msg, kind] = this.devStatus;
    const own = ownModel();
    this.devPanel.replaceChildren(
      el("div", { class: "row between" },
        el("div", { class: "how-name", style: "color:var(--accent)" }, "‹ ", label(L), " ›"),
        el("span", { class: "chip soft" }, `your ${words ? "recordings" : "samples"}: ${this.devCounts[L] || 0}`)),
      el("div", { class: "toggle-row", style: "justify-content:flex-start;gap:8px;margin:8px 0" },
        b("◀", () => this.devSelect(-1)), b("▶", () => this.devSelect(1)), b(words ? "Letters ▲▼" : "Word signs ▲▼", () => this.devJump()),
        b("Record (R)", () => this.devRecord(), "red"), b("Clear (Del ×2)", () => this.devClear()),
        b("Set reference (F)", () => this.devSetReference(false)), b("Default ref (Shift+F)", () => this.devSetReference(true)),
        b(this.training ? "Training..." : "Retrain (Enter)", () => this.devRetrain(), "primary"),
        b(this.publishing ? "Publishing..." : "Make default for everyone", () => this.devPublish(), "green"),
        own ? b("Use the built-in model", () => { forgetOwnModel(); this.vision.setModel(DATA.classifier); this.devStatusSet("Back to the built-in letter model", "accent"); }) : ""),
      el("div", { style: `color:var(--${kind});min-height:40px` }, msg),
      el("div", { class: "note" }, "Retrain tries your recordings in this browser only. Make default for everyone trains the built-in "
        + "letter model on them (saved in data/asl_game.db and web/data/classifier.json - commit and deploy to ship it). F12 leaves developer mode · Esc back"));
  }

  renderDev(snap) {
    // sample coverage strip across the top of the camera
    const words = isWordSign(this.devItem);
    let items = words ? WS.signs.map((s) => s.id) : DEV_LETTERS;
    if (words) { const i0 = Math.max(0, Math.min(items.indexOf(this.devItem) - 4, items.length - 9)); items = items.slice(i0, i0 + 9); }
    const key = items.join(",") + this.devItem + JSON.stringify(this.devCounts);
    if (key !== this.stripKey) {
      this.stripKey = key;
      const need = cfg.DEV_SAMPLES_PER_LETTER;
      this.devStrip.replaceChildren(...items.map((L) => {
        const c = this.devCounts[L] || 0;
        let color;
        if (words) color = c >= 2 ? "var(--good)" : c ? "var(--warn)" : "var(--panel-hi)";
        else color = L !== "NONE" && DATA.signs[L].motion === "dynamic" ? "var(--track)" : c === 0 ? "var(--bad)" : c < need ? "var(--warn)" : "var(--good)";
        return el("button", { class: `strip ${L === this.devItem ? "cur" : ""}`, style: `background:${color}`,
          onclick: () => { this.devItem = L; this.nextPrompt(); this.renderDevPanel(); } }, L === "NONE" ? "--" : label(L));
      }));
    }
    const rec = snap.rec;
    this.recBar.classList.toggle("hidden", !rec);
    this.countdown.classList.toggle("hidden", !(rec && rec.lead > 0));
    if (!rec) return;
    const name = label(rec.label);
    let msg;
    if (rec.lead > 0) {
      msg = `Get ready to sign ${name} ...  ${Math.ceil(rec.lead)}`;
      setText(this.countdown, String(Math.ceil(rec.lead)));
      this.recBar.style.setProperty("--p", "0%");
    } else {
      this.recBar.style.setProperty("--p", `${(100 * rec.done) / Math.max(rec.total, 1e-6)}%`);
      msg = rec.clip ? `REC ${name} - sign it now!  ${(rec.total - rec.done).toFixed(1)}s` : `REC ${rec.label}  ${rec.done}/${rec.total}`;
      if (!snap.hand) msg += "  (no hand)";
    }
    setText(this.recBar, msg);
  }
}

// ---- helpers ------------------------------------------------------------------------------------
function setText(n, s) { if (n.textContent !== s) n.textContent = s; }

function ring(ctx, cx, cy, r, frac, color, track) {
  ctx.lineCap = "round";
  ctx.lineWidth = 12; ctx.strokeStyle = track;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, 6.29); ctx.stroke();
  if (frac > 0.005) {
    ctx.strokeStyle = color;
    ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, frac)); ctx.stroke();
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function wrap(ctx, s, width, font = null) {
  if (font) ctx.font = font;
  const words = String(s).split(/\s+/), lines = [];
  let cur = "";
  for (const w of words) {
    const trial = `${cur} ${w}`.trim();
    if (ctx.measureText(trial).width <= width || !cur) cur = trial; else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  return lines;
}

function meanRef(rows) {
  const m = new Array(63).fill(0);
  for (const r of rows) for (let i = 0; i < 63; i++) m[i] += r[i] / rows.length;
  const pts = [];
  for (let i = 0; i < 21; i++) pts.push([m[3 * i], m[3 * i + 1], m[3 * i + 2]]);
  return Array.from(normalizeLandmarks(pts, "Right"));
}

let refsApplied = false;
async function applyStoredRefs() {
  if (refsApplied) return;
  refsApplied = true;
  store.applyRefs(await store.loadRefs());
}

/** Send your samples to the server, get the retrained letter model back. */
export const trainOnServer = (samples) => serverJob({ type: "train", samples }, "trained");

/** One request over the server's WebSocket, resolved by the reply of type `done`. */
function serverJob(request, done) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.onopen = () => ws.send(JSON.stringify(request));
    ws.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.type === done) { resolve(msg); ws.close(); }
      else if (msg.type === "error") { reject(new Error(msg.message)); ws.close(); }
      else if (msg.type === "training") toast(msg.message, 3);
    };
    ws.onerror = () => reject(new Error("could not reach the server"));
  });
}
