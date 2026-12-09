// Chat with your Digital Friend (friend/chat.py FriendScreen): it signs a question, you sign an answer
// back on the webcam; scripted chat or Gemini (your own key, kept in this browser); voice; free signing;
// a dictionary of every word sign; replay, skip and hints.
import { prefs, savePrefs } from "../core/settings.js";
import { Vision } from "../core/vision.js";
import * as store from "../core/store.js";
import { display as signDisplay } from "../core/wordsigns.js";
import { embed, VIDEOS } from "../core/startasl.js";
import { drawHand } from "../ui/handart.js";
import { currentTheme } from "../ui/themes.js";
import { el, toast } from "../ui/dom.js";
import { go } from "../app.js";
import { FR, setFriendData, animate, animationLength, restFrame, armPose, handDirection, palmLength, spelling } from "../friend/signing.js";
import { moodLook, drawAvatar } from "../friend/avatar.js";
import { makeBrain, GeminiBrain, OfflineBrain, usableSignWords, turnShown, turnWords, FRIEND_NAME } from "../friend/brain.js";
import { FriendSession, howFor } from "../friend/session.js";
import { Voice } from "../friend/voice.js";
import * as gemini from "../friend/gemini.js";

const now = () => performance.now() / 1000;
const PINK = "#E8688A";
let friendData = null;

export async function open(root) {
  if (!friendData) {
    const r = await fetch("/data/friend.json");
    if (!r.ok) throw new Error(`friend.json: ${r.status}`);
    friendData = await r.json();
    setFriendData(friendData);
  }
  const F = new FriendScreen(root);
  await F.start();
  return F;
}

const hex = (c) => { const h = c.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const mix = (a, b, k) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(",")})`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

class FriendScreen {
  constructor(root) {
    this.root = root; this.alive = true;
    this.session = new FriendSession(makeBrain(), (prefs.player_name || "Player").slice(0, 16));
    this.session.free = !!prefs.friend_free;
    this.voice = new Voice();
    this.voice.enabled = !!prefs.friend_voice;
    this.voice.useCloud(prefs.gemini_key || null);
    this.session.voice = this.voice;
    this.session.onChange = () => { this.chatDirty = true; };
    this.dictOpen = false; this.dictWord = null; this.demo = null; this.bob = 0;
    this.chatDirty = true; this.lastStatus = "";
    this.build();
  }

  // ---- page -----------------------------------------------------------------------------------
  build() {
    const C = FR.consts;
    this.canvas = el("canvas", { class: "friend-canvas" });
    this.banner = el("div", { class: "friend-banner hidden" });
    this.bannerRow = el("div", { class: "friend-banner-row" });
    this.banner.append(this.bannerRow);
    this.thinkEl = el("div", { class: "friend-think" });
    const friendCard = el("div", { class: "card friend-card", style: `aspect-ratio:${C.CARD_W}/${C.CARD_H}` }, this.canvas, this.banner, this.thinkEl);
    this.video = el("video", { playsinline: true, muted: true });
    this.overlay = el("canvas");
    this.camMsg = el("div", { class: "overlay-msg" }, "Starting camera + hand tracker...",
      el("div", { class: "note" }, "Allow camera access when your browser asks."));
    this.scorePill = el("div", { class: "friend-score" });
    this.dictPanel = el("div", { class: "card friend-dict hidden" });
    this.cam = el("div", { class: "learn-cam friend-cam", style: `aspect-ratio:${C.CARD_W}/${C.CARD_H}` }, this.video, this.overlay, this.scorePill, this.camMsg, this.dictPanel);
    this.howEl = el("div", { class: "friend-how" });
    this.statusEl = el("div", { class: "friend-status" });
    this.barFill = el("i");
    this.bar = el("div", { class: "bar" }, this.barFill);
    this.chatEl = el("div", { class: "card friend-chat" });
    this.input = el("input", { type: "text", maxlength: 140, placeholder: "Type to your friend... (Enter sends)",
      onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); this.send(); } else if (e.key === "Escape") this.input.blur(); e.stopPropagation(); } });
    this.dictBtn = el("button", { class: "btn small square", onclick: () => this.toggleDictionary() }, "Dictionary");
    this.brainBtn = el("button", { class: "btn small", title: "Who writes your friend's lines: the built-in script or Gemini (your own free key)", onclick: () => this.toggleBrain() });
    this.voiceBtn = el("button", { class: "btn small", onclick: () => this.toggleVoice() });
    this.freeBtn = el("button", { class: "btn small", title: "Free: sign anything and the AI guesses what you meant. Pick: answer with one of the words shown.", onclick: () => this.toggleFree() });
    this.subEl = el("div", { class: "friend-sub" });
    const top = el("div", { class: "topbar" },
      el("button", { class: "btn small", onclick: () => go("/") }, "‹ Menu"), this.freeBtn,
      el("div", { class: "spacer" }), el("div", { class: "friend-title" }, el("div", { class: "title" }, "Digital Friend"), this.subEl),
      el("div", { class: "spacer" }), this.brainBtn, this.voiceBtn);
    const bottom = el("div", { class: "friend-input" }, this.input, this.dictBtn,
      el("button", { class: "btn small primary", onclick: () => this.send() }, "Send"),
      el("button", { class: "btn small pink", onclick: () => this.session.replay(now()) }, "Replay"),
      el("button", { class: "btn small warn", onclick: () => this.session.skip(now()) }, "Skip"));
    this.page = el("div", { class: "friend-page" }, top,
      el("div", { class: "friend-grid" },
        friendCard, this.cam,
        this.howEl, el("div", { class: "friend-meter" }, this.statusEl, this.bar),
        this.chatEl, bottom));
    this.root.append(this.page);
    this.buildDictionary();
    this.onKey = (e) => this.key(e);
    addEventListener("keydown", this.onKey);
    this.onResize = () => this.sizeCanvas();
    addEventListener("resize", this.onResize);
    this.sizeCanvas();
    this.refreshButtons();
  }

  sizeCanvas() {
    const C = FR.consts, r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const k = Math.max(1, (r.width || C.CARD_W) * dpr / C.CARD_W);
    this.canvas.width = Math.round(C.CARD_W * k); this.canvas.height = Math.round(C.CARD_H * k);
    this.scale = k;
  }

  refreshButtons() {
    const s = this.session;
    this.brainBtn.textContent = s.brain instanceof GeminiBrain ? "Brain: Gemini" : "Brain: Scripted";
    this.voiceBtn.textContent = prefs.friend_voice ? "Voice: on" : "Voice: off";
    this.freeBtn.textContent = prefs.friend_free ? "Signing: Free" : "Signing: Pick";
    this.dictBtn.textContent = this.dictOpen ? "Back to chat" : "Dictionary";
  }

  async start() {
    store.applyRefs(await store.loadRefs());
    const [clips, refs] = await Promise.all([store.loadClips(), store.wordRefs()]);
    this.vision = new Vision({ clips });
    this.vision.sign_refs = refs;
    this.vision.free_signs = usableSignWords().map((w) => FR.layouts[w].id);
    this.session.start(now());
    const loop = () => {
      if (!this.alive) return;
      try { this.frame(now()); } catch (e) { console.error(e); }
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
    try {
      await this.vision.start(this.video);
      this.camMsg.classList.add("hidden");
    } catch (e) {
      this.camMsg.replaceChildren(el("div", { style: "color:var(--bad)" }, "Camera / tracker problem"),
        el("div", {}, String(e.message || e)),
        el("div", { class: "note" }, "You can still watch your friend and type to it. Check the camera permission, then reload."));
      this.vision = null;
    }
  }

  stop() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    removeEventListener("keydown", this.onKey);
    removeEventListener("resize", this.onResize);
    this.voice.stop();
    this.vision?.stop();
  }

  // ---- actions --------------------------------------------------------------------------------
  send() {
    const s = this.session, text = this.input.value;
    this.input.value = "";
    if (!text.trim() && s.transcript.length) s.sendFree(now());
    else s.submitText(text, now());
  }

  key(e) {
    if (this.keyPanel) { if (e.key === "Escape") this.closeKeyPanel(); return; }
    if (e.target === this.input) return;
    if (e.key === "Escape") { if (this.dictOpen) this.toggleDictionary(); else go("/"); }
    else if (e.key === "Backspace" && this.session.listeningFree()) { e.preventDefault(); this.session.undo(); }
    else if (e.key === "Enter") this.send();
  }

  toggleVoice() {
    prefs.friend_voice = !prefs.friend_voice; savePrefs();
    this.voice.enabled = prefs.friend_voice;
    if (!prefs.friend_voice) this.voice.stop();
    this.refreshButtons();
  }

  toggleFree() {
    const s = this.session;
    prefs.friend_free = s.free = !prefs.friend_free; savePrefs();
    s.transcript = [];
    if (!s.free) s.say("note", "Pick mode: answer with one of the words shown.");
    else if (s.brain.isLLM) s.say("note", "Free signing: sign anything, hands down to send, thumbs down erases.");
    else s.say("note", "Free signing needs the Gemini brain: click Brain to switch it on.");
    this.refreshButtons();
  }

  setBrain(kind) {
    const s = this.session;
    prefs.friend_brain = kind; savePrefs();
    s.brain = makeBrain(kind);
    if (kind === "gemini") this.voice.useCloud(prefs.gemini_key);
    s.say("note", kind === "gemini" ? "Gemini is chatting now: ask it anything!" : "Back to the scripted chat.");
    this.refreshButtons();
  }

  toggleBrain() {
    if (this.session.brain instanceof GeminiBrain) this.setBrain("scripted");
    else if (prefs.gemini_key) this.setBrain("gemini");
    else this.openKeyPanel();
  }

  openKeyPanel() {
    const msg = el("div", { class: "note" }, "");
    const input = el("input", { type: "password", placeholder: "paste your Gemini API key here", autocomplete: "off", spellcheck: "false",
      onkeydown: (e) => { if (e.key === "Enter") check(); e.stopPropagation(); } });
    const checkBtn = el("button", { class: "btn small primary", onclick: () => check() }, "2. Check & use key");
    const check = async () => {
      const key = gemini.cleanKey(input.value);
      if (!gemini.looksLikeKey(key)) { msg.textContent = "That doesn't look like a Gemini key yet: copy it in AI Studio, then paste it here."; return; }
      checkBtn.disabled = true; msg.textContent = `Checking ${gemini.masked(key)} ...`;
      const [ok, text] = await gemini.checkKey(key);
      checkBtn.disabled = false;
      if (!ok) { msg.textContent = `That key didn't work (${text}). Copy it again and retry.`; return; }
      prefs.gemini_key = key; savePrefs();
      this.closeKeyPanel();
      this.setBrain("gemini");
      toast("Gemini connected");
    };
    this.keyPanel = el("div", { class: "modal-back", onclick: (e) => { if (e.target === this.keyPanel) this.closeKeyPanel(); } },
      el("div", { class: "card modal", style: "max-width:620px" },
        el("h2", {}, "Connect Gemini (free)"),
        el("p", {}, "Gemini lets your friend chat about anything, read your free signing and speak with a natural voice."),
        el("p", { class: "note" }, "The key is saved only in this browser and sent only to Google. Remove it any time in Settings."),
        el("div", { class: "row", style: "gap:10px;flex-wrap:wrap;margin:12px 0" },
          el("a", { class: "btn small pink", href: gemini.KEY_PAGE, target: "_blank", rel: "noopener" }, "1. Get a free key"),
          input, checkBtn, el("button", { class: "btn small", onclick: () => this.closeKeyPanel() }, "Cancel")),
        msg));
    document.body.append(this.keyPanel);
    input.focus();
  }

  closeKeyPanel() { this.keyPanel?.remove(); this.keyPanel = null; }

  // ---- dictionary ---------------------------------------------------------------------------
  buildDictionary() {
    const words = Object.keys(FR.layouts).sort();
    this.dictInfo = el("div", { class: "note" }, "Click a word: your friend signs it.");
    this.dictVideo = el("div", { class: "friend-dict-video hidden" });
    this.dictBtns = words.map((w) => el("button", { class: "btn small square", onclick: () => this.pickWord(w) }, w[0] + w.slice(1).toLowerCase()));
    this.dictPanel.append(el("div", { class: "row between" }, el("b", {}, `Dictionary - ${words.length} signs`),
      el("button", { class: "btn small", onclick: () => this.toggleDictionary() }, "Close")),
    this.dictInfo, el("div", { class: "friend-dict-grid" }, ...this.dictBtns), this.dictVideo);
  }

  toggleDictionary() {
    this.dictOpen = !this.dictOpen;
    this.dictPanel.classList.toggle("hidden", !this.dictOpen);
    if (!this.dictOpen) { this.dictVideo.replaceChildren(); this.dictVideo.classList.add("hidden"); }
    this.refreshButtons();
  }

  pickWord(word) {
    this.dictWord = word;
    this.demo = [[["sign", word]], now()];
    this.dictBtns.forEach((b) => b.classList.toggle("on", b.textContent.toUpperCase() === word));
    const id = FR.layouts[word].id;
    this.dictInfo.textContent = `${word}: ${howFor(word) || "watch your friend."}`;
    const f = VIDEOS[id] ? embed(id) : null;
    this.dictVideo.replaceChildren(...(f ? [el("div", { class: "label" }, "Start ASL video"), f] : []));
    this.dictVideo.classList.toggle("hidden", !f);
  }

  // ---- every frame --------------------------------------------------------------------------
  frame(t) {
    const s = this.session, v = this.vision;
    let snap = null, events = [];
    if (v) { snap = v.step(t, this.overlay.getContext("2d")); events = v.popEvents(); }
    s.update(snap, events, t);
    if (v) {
      const [primary, extra] = s.visionTargets();
      v.sign_free = s.listeningFree(); v.free_spelling = s.spelling(t);
      v.trail_letter = null; v.sign_target = primary; v.sign_extra = extra; v.sign_quiet = false;
    }
    this.drawFriend(t);
    this.drawStatus(snap, t);
    const dots = s.thinking ? Math.floor(t * 3) % 3 : -1;
    if (this.chatDirty || dots !== this.lastDots) { this.lastDots = dots; this.drawChat(t); }
    const sub = `Chatting with: ${s.brainLabel}${prefs.friend_voice ? `   |   Voice: ${this.voice.engine}` : ""}`;
    if (sub !== this.subEl.textContent) this.subEl.textContent = sub;
    const score = `signed ${s.signed}    streak ${s.streak}`;
    if (score !== this.scorePill.textContent) this.scorePill.textContent = score;
  }

  drawFriend(t) {
    const s = this.session, C = FR.consts, th = currentTheme(), ctx = this.canvas.getContext("2d");
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    ctx.fillStyle = th.panel; ctx.fillRect(0, 0, C.CARD_W, C.CARD_H);
    let frame = s.phase === "watch" || s.phase === "turn" ? s.handFrame(t) : null;
    if (this.demo) {
      const [items, t0] = this.demo;
      if (t - t0 < animationLength(items) + 0.6) frame = animate(items, t - t0, false) || restFrame();
      else this.demo = null;
    }
    let gaze = null;
    if (frame && s.phase === "watch") gaze = [0.35 + 0.5 * clamp(frame.offset[0], -1, 1), 0.55];
    const look = moodLook(s.mood(t), t, gaze);
    if (frame && frame.place !== "rest") { look.tilt *= 0.15; look.lean *= 0.15; }
    const ink = th.ink;
    drawAvatar(ctx, C.CARD_W, look, { ink, fill: th.panel, accent: PINK, scale: C.FIGURE.scale, top: C.FIGURE.top });
    const bob = look.bob * C.FIGURE.scale;
    this.bob = bob;
    frame = frame || restFrame();
    const cx = C.CARD_W / 2;
    const [of, oo, oa] = frame.other;
    this.drawHandArm(ctx, of, [cx + oa[0], oa[1] + bob], oo, { mirror: true });
    this.drawHandArm(ctx, frame.features, [cx + frame.anchor[0], frame.anchor[1] + bob], frame.offset, { letter: frame.letter, near: frame.near });
    if (frame.trail.length) this.drawTrail(ctx, frame, bob, th);
    this.drawBanner(frame, t);
  }

  drawHandArm(ctx, f, anchor, offset, { mirror = false, letter = "", near = 1 } = {}) {
    const C = FR.consts, th = currentTheme(), palm = C.PALM;
    const bx = anchor[0] + offset[0] * palm * C.MOTION, by = anchor[1] + offset[1] * palm * C.MOTION;
    this.drawArm(ctx, f, [bx, by], palm, mirror, th);
    drawHand(ctx, f, [bx, by], palm * near, { mirror, fill: th.panel, ink: th.ink, shade: th.panel_hi, letter });
  }

  drawArm(ctx, f, wrist, palm, mirror, th) {
    const C = FR.consts, side = mirror ? -1 : 1;
    let stub = [f[0] - f[27], f[1] - f[28]];
    if (mirror) stub[0] = -stub[0];
    const sn = Math.max(Math.hypot(...stub), 1e-6); stub = stub.map((v) => v / sn);
    let across = [-stub[1], stub[0]];
    const P = palm / Math.max(palmLength(f), 1e-6);
    const pinky = [(f[51] - f[15]) * P * (mirror ? -1 : 1), (f[52] - f[16]) * P];
    if (across[0] * pinky[0] + across[1] * pinky[1] < 0) across = across.map((v) => -v);
    const pw = Math.hypot(...pinky);
    const wristW = clamp(0.64 * pw + 0.06 * palm, C.WRIST_MIN * palm, C.WRIST_MAX * palm);
    const wr = [wrist[0] + stub[0] * 0.5 * palm + across[0] * 0.1 * pw, wrist[1] + stub[1] * 0.5 * palm + across[1] * 0.1 * pw];
    const [S, E, W3] = armPose(wr, side, handDirection(f, mirror), C.CARD_W, this.bob);
    const lw = 2.6, ink = th.ink, fill = th.panel;
    const near = (z) => 1 + 0.16 * clamp(z / C.FOREARM_LEN, -0.5, 1.2);
    const circle = (c, r, col) => { ctx.beginPath(); ctx.arc(c[0], c[1], Math.max(0.5, r), 0, 6.2832); ctx.fillStyle = col; ctx.fill(); };
    const quad = (pts, col) => { ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.closePath(); ctx.fillStyle = col; ctx.fill(); };
    const sleeve = (a, b, width) => {
      const d = [b[0] - a[0], b[1] - a[1]], n = Math.hypot(...d);
      if (n < 1e-3) return;
      const p = [-d[1] / n * width / 2, d[0] / n * width / 2];
      circle(b, width / 2 + lw, ink); circle(b, width / 2, fill);
      quad([[a[0] + p[0], a[1] + p[1]], [b[0] + p[0], b[1] + p[1]], [b[0] - p[0], b[1] - p[1]], [a[0] - p[0], a[1] - p[1]]], fill);
      ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.lineCap = "butt";
      for (const sg of [1, -1]) { ctx.beginPath(); ctx.moveTo(a[0] + sg * p[0], a[1] + sg * p[1]); ctx.lineTo(b[0] + sg * p[0], b[1] + sg * p[1]); ctx.stroke(); }
    };
    const limb = (a, b, wa, wb) => {
      const d = [b[0] - a[0], b[1] - a[1]], n = Math.hypot(...d);
      if (n < 1e-3) return;
      const u = [-d[1] / n, d[0] / n], ra = wa / 2, rb = wb / 2;
      const q = (r1, r2) => [[a[0] + u[0] * r1, a[1] + u[1] * r1], [b[0] + u[0] * r2, b[1] + u[1] * r2], [b[0] - u[0] * r2, b[1] - u[1] * r2], [a[0] - u[0] * r1, a[1] - u[1] * r1]];
      circle(a, ra + lw, ink); circle(b, rb + lw, ink); quad(q(ra + lw, rb + lw), ink);
      circle(a, ra, fill); circle(b, rb, fill); quad(q(ra, rb), fill);
    };
    const S2 = [S[0], S[1]], E2 = [E[0], E[1]];
    const upperW = C.UPPER_ARM_W * palm * near(E[2] / 2);
    const elbowW = Math.max(C.ARM_ELBOW_W * palm, wristW + 0.1 * palm) * near(E[2]);
    const behind = W3[2] < E[2] - 4;
    if (behind) limb(E2, wr, elbowW, wristW * near(W3[2]));
    sleeve(S2, E2, upperW);
    const hem = [S2[0] + (E2[0] - S2[0]) * 0.5, S2[1] + (E2[1] - S2[1]) * 0.5];
    const dn = Math.max(Math.hypot(E2[0] - S2[0], E2[1] - S2[1]), 1e-6);
    const pv = [-(E2[1] - S2[1]) / dn * upperW / 2, (E2[0] - S2[0]) / dn * upperW / 2];
    ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(hem[0] + pv[0], hem[1] + pv[1]); ctx.lineTo(hem[0] - pv[0], hem[1] - pv[1]); ctx.stroke();
    if (!behind) limb(E2, wr, elbowW, wristW * near(W3[2]));
  }

  drawTrail(ctx, frame, bob, th) {
    const C = FR.consts;
    const pts = frame.trail.map(([x, y]) => [C.CARD_W / 2 + x, y + bob]);
    if (pts.length < 3) return;
    let len = 0;
    for (let i = 0; i < pts.length - 1; i++) len += Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
    if (len < 14) return;
    const hot = hex(th.warn), base = hex(th.panel), n = pts.length - 1;
    ctx.lineCap = "round";
    for (let i = 0; i < n; i++) {
      const f = i / Math.max(1, n);
      ctx.strokeStyle = mix(hot, base, 0.15 + 0.8 * f); ctx.lineWidth = Math.max(2, 7 * (1 - 0.7 * f));
      ctx.beginPath(); ctx.moveTo(...pts[i]); ctx.lineTo(...pts[i + 1]); ctx.stroke();
    }
    const tip = pts[0], back = pts[Math.min(3, pts.length - 1)];
    let d = [tip[0] - back[0], tip[1] - back[1]];
    const nn = Math.hypot(...d);
    if (nn > 1e-3) {
      d = d.map((v) => v / nn);
      const p = [-d[1], d[0]], sz = 13;
      ctx.beginPath(); ctx.moveTo(tip[0] + d[0] * sz, tip[1] + d[1] * sz);
      ctx.lineTo(tip[0] - d[0] * sz * 0.2 + p[0] * sz * 0.8, tip[1] - d[1] * sz * 0.2 + p[1] * sz * 0.8);
      ctx.lineTo(tip[0] - d[0] * sz * 0.2 - p[0] * sz * 0.8, tip[1] - d[1] * sz * 0.2 - p[1] * sz * 0.8);
      ctx.closePath(); ctx.fillStyle = th.warn; ctx.fill();
    }
  }

  /** Above the friend's head: the sentence it signs (the word being signed lit up), or the answers. */
  drawBanner(frame, t) {
    const s = this.session, turn = s.turn;
    const think = s.phase === "idle" ? (s.thinking ? "Thinking..." : "...") : "";
    if (think !== this.thinkEl.textContent) this.thinkEl.textContent = think;
    if (!turn || s.phase === "idle") { this.banner.classList.add("hidden"); this.bannerKey = null; return; }
    this.banner.classList.remove("hidden");
    if (s.phase === "watch") {
      const tokens = turnShown(turn);
      const key = `w${s.turnNo}`;
      if (this.bannerKey !== key) {
        this.bannerKey = key;
        this.bannerWords = tokens.map(([text, g]) => el("span", { class: g ? "w" : "w small" }, text));
        this.bannerRow.replaceChildren(...this.bannerWords);
        this.bannerRow.style.transform = ""; this.bannerOff = 0;
      }
      let signed = -1;
      if (frame && frame.item >= 0) {
        let seen = -1;
        for (let i = 0; i < tokens.length; i++) { seen += tokens[i][1] ? 1 : 0; if (seen === frame.item) { signed = i; break; } }
      }
      this.bannerWords.forEach((w, i) => w.classList.toggle("on", i === signed));
      const avail = this.banner.clientWidth - 24, total = this.bannerRow.scrollWidth;
      if (total > avail && signed >= 0) {
        const w = this.bannerWords[signed];
        const want = clamp(w.offsetLeft + w.offsetWidth / 2 - avail / 2, 0, total - avail);
        this.bannerOff += (want - this.bannerOff) * 0.2;
        this.bannerRow.style.transform = `translateX(${-this.bannerOff}px)`;
      }
      return;
    }
    const words = turnWords(turn), sp = s.speller;
    const key = `t${s.turnNo}:${sp.step}`;
    if (this.bannerKey === key) return;
    this.bannerKey = key;
    this.bannerRow.style.transform = "";
    if (words.length === 1 && turn.options[0].mode === "spell") {
      const steps = spelling(words[0]), at = Math.min(sp.step, steps.length - 1);
      this.bannerRow.replaceChildren(el("span", { class: "w small" }, "Spell:"),
        ...steps.map((c, i) => el("span", { class: `letter ${i < at ? "done" : i === at ? "on" : ""}` }, c)));
    } else {
      this.bannerRow.replaceChildren(el("span", { class: "w small" }, words.length === 1 ? "Answer:" : "Pick:"),
        el("span", { class: "w" }, words.join("  /  ")));
    }
  }

  drawStatus(snap, t) {
    const s = this.session;
    let msg = "", p = 0, col = "var(--good)", how = [];
    if (s.listeningFree()) {
      const free = (snap && snap.free) || {};
      let live = "";
      if ((free.undo || 0) > 0) live = "erasing...";
      else if (free.best && (free.progress || 0) > 0.3) live = `${signDisplay(free.best)}?`;
      msg = `You: ${s.freeText() || "(sign anything)"}${live ? `   ${live}` : ""}`;
      const [what, pp] = s.freeProgress(t);
      p = pp;
      if ((free.undo || 0) > 0) { p = free.undo; col = "var(--warn)"; }
      else if (what === "sending") col = "var(--accent2)";
      else if (!what) p = free.best ? free.progress || 0 : 0;
      how = ["Sign freely: word signs, or spell letter by letter (pause 3 s between words).",
        "Hands down 2 s (or Send) sends.  Thumbs down (or Backspace) erases."];
      if (s.turn) how.push(`Ideas: ${turnWords(s.turn).join(" / ")}`);
    } else {
      if (s.phase === "watch") msg = "Watch your friend sign - then answer.";
      if (s.phase === "turn" && s.turn) {
        const words = turnWords(s.turn);
        msg = (words.length === 1 ? "Answer with:  " : "Answer with any one:  ") + words.join("  /  ");
        const lead = s.lead();
        if (lead && lead[0].mode === "spell" && lead[1].step > 0) msg += `   (letter ${lead[1].step + 1} of ${lead[1].seq.length})`;
        how = s.turn.options.filter((o) => o.mode === "sign").slice(0, 2).map((o) => `${o.word}: ${howFor(o.word)}`);
      }
      p = s.progress(snap);
      if (!this.vision && s.phase === "turn") how = ["No camera: type to your friend, or press Skip."].concat(how);
    }
    if (msg !== this.statusEl.textContent) this.statusEl.textContent = msg;
    this.barFill.style.width = `${Math.round(clamp(p, 0, 1) * 100)}%`;
    this.barFill.style.background = col;
    const hk = how.join("\n");
    if (hk !== this.lastHow) { this.lastHow = hk; this.howEl.replaceChildren(...how.map((h) => el("div", {}, h))); }
  }

  drawChat(t) {
    const s = this.session;
    this.chatDirty = false;
    const rows = s.log.slice(-40).map((m) => el("div", { class: `msg ${m.who}${m.sign ? " sign" : ""}` },
      el("b", {}, `${{ friend: FRIEND_NAME, you: "You", note: "Tip" }[m.who]}:`), " ", m.text));
    if (s.thinking) rows.push(el("div", { class: "msg friend" }, el("b", {}, `${FRIEND_NAME}:`), " ", ".".repeat(1 + (Math.floor(t * 3) % 3))));
    if (s.error && s.brain.isLLM) rows.push(el("div", { class: "msg note" }, `(${s.brain.label} unavailable: ${s.error} - using offline replies)`));
    this.chatEl.replaceChildren(...rows);
    this.chatEl.scrollTop = this.chatEl.scrollHeight;
  }
}

export { OfflineBrain };
