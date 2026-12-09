// Multiplayer (game/multiplayer.py BattleHUD): spell or sign the words on your camera; survival (last one
// standing, attack your target) or sprint (most words). Rooms, bots and rules run on the server (app.py);
// your camera, the recognition and this HUD run here.
import { cfg, prefs } from "../core/settings.js";
import { DATA } from "../core/data.js";
import { Vision } from "../core/vision.js";
import { Speller } from "../core/speller.js";
import { Coach } from "../core/coach.js";
import { HAND_CONNECTIONS } from "../core/features.js";
import { display as signDisplay } from "../core/wordsigns.js";
import { isWordSign, label as signLabel } from "../core/prompts.js";
import { videoSign, embed } from "../core/startasl.js";
import { NetClient } from "../core/net.js";
import { STAGE, loadLayout, rectOf, opponentTileRects } from "../core/layout.js";
import * as store from "../core/store.js";
import { currentTheme } from "../ui/themes.js";
import { el } from "../ui/dom.js";
import { go } from "../app.js";
import { sticker, text, measure, chip, bar, ring, polygon, coverImage, flashRect, Flash, fmtClock, mix, rr } from "../ui/draw.js";

const now = () => performance.now() / 1000;
const MODE_LABELS = { random: "Random", lowest: "Lowest HP", attackers: "Attackers", player: "Manual" };
const RULES_TEXT = {
  survival: ["Last one standing.", "Each letter adds 1.5 s to your word timer - finishing a word refills it.",
    "The refill shrinks: 10 s, then 7 s at 2:00, 5 s at 4:00.", "Empty timer = you bleed health until your next letter.",
    "Every 20 s the player in last place takes 15 damage.", "Each word you finish hits your target for 8."],
  sprint: ["Most words before the buzzer wins.", "Nobody gets knocked out - just keep signing.",
    "Ties go to more letters, then whoever got there first."],
};
const TELEMETRY_HZ = 12, THUMB_EVERY = 3;
const SZ = (scale) => scale * 34;           // OpenCV font scale -> px (Boogaloo)

export async function open(root, params) {
  const P = new Play(root, params);
  await P.start();
  return P;
}

/** Opponents in join order, at most 9. */
export function tileOrder(players, meId) {
  return players.filter((p) => p.player_id !== meId)
    .sort((a, b) => (parseInt(a.player_id.slice(1), 10) || 0) - (parseInt(b.player_id.slice(1), 10) || 0)).slice(0, 9);
}

export function finalRanking(r) {
  return [...r.players].sort((a, b) => (a.ko_rank || a.place || 99) - (b.ko_rank || b.place || 99) || (b.words_done || 0) - (a.words_done || 0));
}

/** The letters of a word: done ones green, the current one in an accent pill. */
export function drawWord(ctx, seq, step, cx, cy, size, maxW = 0) {
  if (!seq || !seq.length) return;
  const th = currentTheme();
  const items = seq.map((c) => (isWordSign(c) ? signDisplay(c) : c));
  let gap = size * 0.3 + 4;
  let widths = items.map((c) => measure(ctx, c, size));
  let total = widths.reduce((a, b) => a + b, 0) + gap * (items.length - 1);
  if (maxW && total > maxW) { const k = maxW / total; size *= k; gap *= k; widths = widths.map((w) => w * k); total = maxW; }
  let x = cx - total / 2;
  items.forEach((c, i) => {
    const w = widths[i];
    let col = th.muted;
    if (i === step) {
      const pad = size * 0.22 + 3;
      sticker(ctx, [x - pad, cy - size / 2 - pad * 0.6, w + 2 * pad, size + pad * 1.2], th.accent, { r: 6 + size * 0.12, depth: Math.max(2, size * 0.08), outline: Math.max(1.5, size * 0.045) });
      col = "#FFFFFF";
    } else if (i < step) col = th.good;
    text(ctx, c, x + w / 2, cy + size * 0.04, { size, color: col, align: "center" });
    x += w + gap;
  });
}

function drawSkeleton(ctx, pts, [x, y, w, h], color, joint = "#FFFFFF", jointOutline = null) {
  if (!pts || pts.length !== 21) return;
  let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
  for (const p of pts) { lo = [Math.min(lo[0], p[0]), Math.min(lo[1], p[1])]; hi = [Math.max(hi[0], p[0]), Math.max(hi[1], p[1])]; }
  const s = 0.8 * Math.min(w / Math.max(hi[0] - lo[0], 1e-3), h / Math.max(hi[1] - lo[1], 1e-3));
  const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
  const P = pts.map((p) => [(p[0] - c[0]) * s + x + w / 2, (p[1] - c[1]) * s + y + h / 2]);
  const lw = Math.max(2, Math.min(w, h) / 45);
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = "round";
  for (const [i, j] of HAND_CONNECTIONS) { ctx.beginPath(); ctx.moveTo(...P[i]); ctx.lineTo(...P[j]); ctx.stroke(); }
  for (const p of P) {
    if (jointOutline) { ctx.beginPath(); ctx.arc(p[0], p[1], lw + 1 + Math.max(1, lw / 2), 0, 6.283); ctx.fillStyle = jointOutline; ctx.fill(); }
    ctx.beginPath(); ctx.arc(p[0], p[1], lw + 1, 0, 6.283); ctx.fillStyle = joint; ctx.fill();
  }
}

class Play {
  constructor(root, params) {
    this.root = root; this.params = params; this.alive = true;
    this.solo = params.get("solo") === "1";
    this.areas = loadLayout();
    this.client = new NetClient();
    this.speller = new Speller(); this.coach = new Coach();
    this.pending = null; this.room = null; this.tiles = [];
    this.hitFlash = new Flash(0.45, "#E2453B", 0.55); this.phaseFlash = new Flash(0.8, "#EE8320", 0.45);
    this.tileFlash = {}; this.banner = ["", "", 0];
    this.sent = 0; this.lastTelemetry = 0; this.camError = null; this.netError = null;
    this.build();
  }

  // ---- page --------------------------------------------------------------------------------
  build() {
    const [W, H] = STAGE;
    const L = this.areas.local_player_area;
    this.video = el("video", { playsinline: true, muted: true });
    this.overlay = el("canvas");
    this.cam = el("div", { class: "play-cam", style: `left:${L.x}px;top:${L.y}px;width:${L.w}px;height:${L.h}px` }, this.video, this.overlay);
    this.hud = el("canvas", { class: "play-hud" });
    const T = this.areas.toolbar_area, C = this.areas.target_controls_area;
    this.startBtn = el("button", { class: "btn green", title: "S - start (or restart) the match for everyone", onclick: () => this.client.requestStart() }, "▶ Start Match");
    this.modeBtn = el("button", { class: "btn", title: "cycle Random / Lowest HP / Attackers (M)", onclick: () => this.cycleMode() }, "Target: Random");
    this.leaveBtn = el("button", { class: "btn small", title: "Leave the match (Esc)", onclick: () => go("/multi") }, "Leave");
    this.toolbar = el("div", { class: "play-bar", style: `left:${T.x}px;top:${T.y}px;width:${T.w}px;height:${T.h}px;${T.enabled ? "" : "display:none"}` },
      this.startBtn, this.modeBtn, el("div", { class: "spacer" }), this.leaveBtn);
    this.tmBtns = Object.fromEntries(["random", "lowest", "attackers"].map((m) => [m,
      el("button", { class: "btn small square", onclick: () => this.client.setTarget(m) }, MODE_LABELS[m])]));
    this.targetBar = el("div", { class: "play-bar", style: `left:${C.x}px;top:${C.y}px;width:${C.w}px;height:${C.h}px;${C.enabled ? "" : "display:none"}` },
      ...Object.values(this.tmBtns));
    this.videoTile = el("button", { class: "play-video-tile hidden" });
    this.videoPop = el("div", { class: "card play-video-pop hidden" });
    this.videoTile.addEventListener("mouseenter", () => this.showVideo(true));
    this.videoTile.addEventListener("mouseleave", () => this.showVideo(false));
    this.stage = el("div", { class: "play-stage", style: `width:${W}px;height:${H}px` },
      this.cam, this.hud, this.toolbar, this.targetBar, this.videoTile, this.videoPop);
    this.stage.addEventListener("click", (e) => this.click(e));
    this.page = el("div", { class: "play-page" }, this.stage);
    this.root.append(this.page);
    this.onKey = (e) => this.key(e);
    addEventListener("keydown", this.onKey);
    this.onResize = () => this.fit();
    addEventListener("resize", this.onResize);
    this.fit();
  }

  fit() {
    const [W, H] = STAGE;
    const s = Math.min(innerWidth / W, innerHeight / H);
    this.scale = s;
    this.stage.style.transform = `translate(${(innerWidth - W * s) / 2}px, ${(innerHeight - H * s) / 2}px) scale(${s})`;
    const dpr = window.devicePixelRatio || 1;
    this.k = Math.max(1, s * dpr);
    this.hud.width = Math.round(W * this.k); this.hud.height = Math.round(H * this.k);
  }

  async start() {
    const c = this.client, p = this.params;
    c.onMessage = (m) => { if (m.type === "error") this.netError = m.message; };
    try {
      await c.connect();
    } catch (e) {
      this.netError = `${e.message}. Is the server running?`;
    }
    const name = (prefs.player_name || "Player").slice(0, 16);
    if (c.connected) {
      if (p.get("code")) c.join(p.get("code").toUpperCase(), name);
      else c.create({ name, room: p.get("room") || `${name}'s room`, bots: +(p.get("bots") || 0), difficulty: p.get("difficulty") || "medium",
        mode: p.get("mode") || "survival", minutes: +(p.get("minutes") || 2), words: p.get("words") || prefs.word_style });
    }
    const loop = () => {
      if (!this.alive) return;
      try { this.frame(now()); } catch (e) { console.error(e); }
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
    store.applyRefs(await store.loadRefs());
    const [clips, refs] = await Promise.all([store.loadClips(), store.wordRefs()]);
    this.vision = new Vision({ clips });
    this.vision.sign_refs = refs;
    try { await this.vision.start(this.video); } catch (e) { this.camError = String(e.message || e); this.vision = null; }
  }

  stop() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    removeEventListener("keydown", this.onKey);
    removeEventListener("resize", this.onResize);
    this.client.close();
    this.vision?.stop();
  }

  // ---- room helpers ------------------------------------------------------------------------
  me() { return this.room && this.client.playerId ? this.room.players.find((p) => p.player_id === this.client.playerId) || null : null; }

  cycleMode() {
    const order = ["random", "lowest", "attackers"], me = this.me();
    const cur = me ? me.target_mode : "random";
    this.client.setTarget(order.includes(cur) ? order[(order.indexOf(cur) + 1) % 3] : "random");
  }

  targetIndex(n) {
    const opp = this.room ? tileOrder(this.room.players, this.client.playerId) : [];
    if (n >= 1 && n <= opp.length && opp[n - 1].alive) this.client.setTarget(null, opp[n - 1].player_id);
  }

  cycleTarget() {
    const opp = this.room ? tileOrder(this.room.players, this.client.playerId).filter((p) => p.alive) : [];
    const me = this.me();
    if (!opp.length || !me) return;
    const ids = opp.map((p) => p.player_id);
    const i = ids.includes(me.target_id) ? ids.indexOf(me.target_id) + 1 : 0;
    this.client.setTarget(null, ids[i % ids.length]);
  }

  click(e) {
    if (e.target.closest("button")) return;
    const r = this.stage.getBoundingClientRect();
    const x = (e.clientX - r.left) / this.scale, y = (e.clientY - r.top) / this.scale;
    for (const [p, [rx, ry, rw, rh]] of this.tiles) {
      if (x >= rx && x < rx + rw && y >= ry && y < ry + rh && p.alive) { this.client.setTarget(null, p.player_id); return; }
    }
  }

  key(e) {
    if (e.target.tagName === "INPUT") return;
    const k = e.key;
    if (k === "Escape") go("/multi");
    else if (k === "Tab") { e.preventDefault(); this.cycleTarget(); }
    else if (k >= "1" && k <= "9") this.targetIndex(+k);
    else if (k === "s" || k === "S") this.client.requestStart();
    else if (k === "r" || k === "R") this.client.setTarget("random");
    else if (k === "l" || k === "L") this.client.setTarget("lowest");
    else if (k === "a" || k === "A") this.client.setTarget("attackers");
    else if (k === "m" || k === "M") this.cycleMode();
  }

  // ---- per frame logic ---------------------------------------------------------------------
  frame(t) {
    const v = this.vision;
    let snap = null, events = [];
    if (v) { snap = v.step(t, this.overlay.getContext("2d")); events = v.popEvents(); }
    this.update(snap, events, t);
    this.draw(snap, t);
  }

  update(snap, events, t) {
    this.room = this.client.room();
    for (const ev of this.client.popEvents()) this.onEvent(ev, t);
    const me = this.me(), r = this.room;
    const playing = !!me && me.alive && r.state === "ACTIVE" && r.countdown <= 0;
    const sp = this.speller;
    if (me) {
      const w = me.word_index, s = me.step_index, seq = me.sequence || [];
      const pend = this.pending;
      const same = seq.length === sp.seq.length && seq.every((c, i) => c === sp.seq[i]);
      if (pend && pend[0][0] === w && pend[0][1] <= s && s < pend[0][2] && t - pend[1] < 1.5) { /* server catching up */ }
      else if (w !== sp.wordIndex || s !== sp.step || !same) { sp.setWord(w, seq, s, t, me.sign || null); this.pending = null; }
    }
    if (playing && sp.update(snap, events, t)) {
      const w = sp.wordIndex, s = sp.step;
      const last = sp.signed ? sp.seq.length : s + 1;
      const cur = s < sp.seq.length ? sp.seq[s] : null;
      const signed = sp.signed ? sp.alt : isWordSign(cur) ? cur : null;
      for (let step = s; step < last; step++) this.client.sendLetter(w, step, signed);
      this.pending = [[w, s, last], t];
      if (sp.signed) { this.banner = [`Signed it: ${signLabel(sp.alt)}!`, currentTheme().good, t + 1.4]; sp.step = last - 1; }
      sp.advance(t);
    }
    const tgt = playing ? sp.target : null;
    if (this.vision) {
      const alt = tgt ? sp.alt : null;
      this.vision.trail_letter = tgt === "J" || tgt === "Z" ? tgt : null;
      this.vision.sign_target = isWordSign(tgt) ? tgt : alt;
      this.vision.sign_quiet = !!alt && !isWordSign(tgt);
    }
    if (this.client.connected && t - this.lastTelemetry >= 1 / TELEMETRY_HZ) {
      this.lastTelemetry = t;
      const pred = snap ? snap.pred : null;
      const msg = { detected_sign: pred && pred.label ? pred.label : null };
      if (this.vision && this.sent++ % THUMB_EVERY === 0) { const th = this.thumb(); if (th) msg.thumb = th; }
      this.client.telemetry(msg);
    }
  }

  thumb() {
    if (!this.video.videoWidth) return null;
    if (!this.thumbCanvas) this.thumbCanvas = Object.assign(document.createElement("canvas"), { width: 256, height: 192 });
    coverImage(this.thumbCanvas.getContext("2d"), this.video, [0, 0, 256, 192], 0);
    const url = this.thumbCanvas.toDataURL("image/jpeg", 0.65);
    return url.slice(url.indexOf(",") + 1);
  }

  onEvent(ev, t) {
    const me = this.client.playerId, th = currentTheme();
    const names = Object.fromEntries(((this.room || {}).players || []).map((p) => [p.player_id, p.name]));
    const n = (id) => names[id] || "?";
    const flash = (id, col, dur, peak) => { (this.tileFlash[id] ||= new Flash(dur, col, peak)).trigger(col, t); };
    if (ev.type === "attack") {
      if (ev.to === me) { this.hitFlash.trigger(th.bad, t); this.banner = [`HIT by ${n(ev.from)}  -${ev.damage}s`, th.bad, t + 1.4]; }
      else if (ev.from === me) { flash(ev.to, th.bad, 0.6, 0.7); this.banner = [`ATTACK -> ${n(ev.to)}`, th.good, t + 1.2]; }
      else flash(ev.to, th.warn, 0.5, 0.5);
    } else if (ev.type === "ko") {
      if (ev.player === me) this.banner = [`K.O.  -  you placed #${ev.rank}`, th.bad, t + 3];
      else if (ev.by === me) this.banner = [`You KO'd ${n(ev.player)}!`, th.warn, t + 1.8];
    } else if (ev.type === "start") { this.banner = ["GET READY", th.accent, t + 1]; this.pending = null; }
    else if (ev.type === "phase_soon") this.banner = [`Speed up! Word timer drops to ${ev.word_time}s in ${ev.seconds}s`, th.warn, t + 3];
    else if (ev.type === "phase") { this.banner = [`WORD TIMER NOW ${ev.word_time}s`, th.warn, t + 2.5]; this.phaseFlash.trigger(th.warn, t); }
    else if (ev.type === "pressure") {
      const hit = ev.players || [];
      if (hit.includes(me)) { this.hitFlash.trigger(th.bad, t); this.banner = [`LAST PLACE  -${ev.damage}`, th.bad, t + 1.8]; }
      else { for (const id of hit) flash(id, th.warn, 0.6, 0.6); this.banner = [`${hit.slice(0, 2).map(n).join(", ")} took ${ev.damage} for last place`, th.muted, t + 1.6]; }
    } else if (ev.type === "overtake") {
      if (ev.player === me) this.banner = [`UP TO #${ev.place}!`, th.good, t + 1.4];
      else if ((ev.passed || []).includes(me)) this.banner = [`${n(ev.player)} passed you`, th.warn, t + 1.4];
    }
  }

  // ---- drawing -----------------------------------------------------------------------------
  draw(snap, t) {
    const ctx = this.hud.getContext("2d"), th = currentTheme(), [W, H] = STAGE;
    ctx.setTransform(this.k, 0, 0, this.k, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const r = this.room, me = this.me();
    const M = this.areas.opponent_matrix_area;
    if (M.enabled) {
      sticker(ctx, rectOf(M), mix(th.bg, "#FFFFFF", 0.5), { r: 18, depth: 6, outline: 2.5 });
      text(ctx, "OPPONENTS", M.x + 16, M.y + 16, { size: 16, color: th.text });
    }
    this.drawOpponents(ctx, t);
    this.drawHeader(ctx);
    this.drawLocal(ctx, snap, t);
    // buttons
    const mode = me ? me.target_mode : "random";
    const attacks = !r || (r.mode || "survival") === "survival";
    this.modeBtn.textContent = `Target: ${MODE_LABELS[mode] || mode}`;
    this.modeBtn.style.display = attacks ? "" : "none";
    this.targetBar.style.visibility = attacks ? "" : "hidden";
    for (const [m, b] of Object.entries(this.tmBtns)) b.classList.toggle("on", mode === m);
    const state = r ? r.state : "WAITING";
    this.startBtn.textContent = state === "FINISHED" ? "▶ Restart" : "▶ Start Match";
    this.startBtn.disabled = state === "ACTIVE" || !this.client.connected;
    const L = rectOf(this.areas.local_player_area);
    flashRect(ctx, L, this.hitFlash.color, this.hitFlash.alpha(t), 36);
    flashRect(ctx, L, this.phaseFlash.color, this.phaseFlash.alpha(t), 28);
    if (me && this.overtime(me)) flashRect(ctx, L, th.bad, 0.18 + 0.14 * Math.sin(t * 6), 30);
  }

  drawHeader(ctx) {
    const th = currentTheme(), r = this.room;
    const lbl = r ? r.label || "Battle Royale" : "Battle Royale";
    const title = `Sign Off   ${lbl.replace(/\b\w/g, (c) => c.toUpperCase())}`;
    text(ctx, title, 22, 34, { size: 32, color: th.accent2 });
    text(ctx, title, 20, 32, { size: 32, color: th.accent });
    let info = r ? (r.mode === "sprint" ? `match ${r.match}  |  ${r.state}  |  ${r.total} players`
      : `match ${r.match}  |  ${r.state}  |  ${r.alive_count}/${r.total} alive`) : `server: ${this.client.status}`;
    if (this.solo) info += "  |  just you + bots";
    else if (this.client.code) info = `Room ${this.client.code}   |   ${info}`;
    text(ctx, info, 1260, 34, { size: 17, color: th.text, align: "right" });
  }

  overtime(me) { return !!me.alive && (me.fuse ?? 1) <= 0 && "fuse_max" in me; }

  fuseLook(me, r) {
    const th = currentTheme();
    const full = Math.max(me.fuse_max || 0, r.word_time || 10, 0.1), fuse = me.fuse || 0;
    const frac = Math.min(1, fuse / full);
    if (fuse <= 3) return [frac, th.bad, true];
    return [frac, frac < 0.5 ? th.warn : th.good, false];
  }

  card(ctx, rect, r = 12, depth = 3) { sticker(ctx, rect, currentTheme().panel, { r, depth, outline: 2, alpha: 0.96 }); }

  note(ctx, str, cx, cy, color, scale, t, maxW = 0) { chip(ctx, str, cx, cy, color, { size: SZ(scale), now: t, maxW }); }

  drawLocal(ctx, snap, t) {
    const th = currentTheme(), A = this.areas.local_player_area, [x, y, w, h] = rectOf(A);
    // the camera itself is the <video> under this canvas: an outline, and messages while it isn't running
    if (!snap) {
      const g = ctx.createLinearGradient(x, y, x + w, y + h);
      g.addColorStop(0, "#9CBDF3"); g.addColorStop(1, th.accent);
      rr(ctx, x, y, w, h, 18); ctx.fillStyle = g; ctx.fill();
    }
    rr(ctx, x, y, w, h, 18); ctx.lineWidth = 3; ctx.strokeStyle = th.ink; ctx.stroke();
    if (this.netError || this.camError) {
      const head = this.netError ? "Game server problem" : "Camera / tracker problem";
      this.card(ctx, [x + w / 2 - 300, y + h / 2 - 60, 600, 120], 20, 6);
      text(ctx, head, x + w / 2, y + h / 2 - 22, { size: 28, color: th.bad, align: "center" });
      text(ctx, this.netError || this.camError, x + w / 2, y + h / 2 + 16, { size: 16, align: "center", maxW: 560, head: false });
      if (this.netError) return;
    } else if (!snap) text(ctx, "Starting camera + hand tracker...", x + w / 2, y + h / 2, { size: 24, color: th.ink, align: "center" });
    const me = this.me(), r = this.room;
    if (me && r) { if (r.mode === "sprint") this.drawSprint(ctx, me, r, t); else this.drawSurvival(ctx, me, r, t); }
    const sp = this.speller;
    let tileShown = false;
    if (me && sp.seq.length) {
      this.card(ctx, [x + 12, y + h - 96, w - 24, 84], 16);
      drawWord(ctx, sp.seq, sp.step, x + (w - 120) / 2, y + h - 54, SZ(1.3), w - 190);
      let right = x + w - 26;
      const vs = videoSign(sp.target, sp.alt, me.current_word);
      if (vs) {
        const lab = `Start ASL video: ${signLabel(vs)}`;
        const tw = measure(ctx, lab, 14) + 46;
        Object.assign(this.videoTile.style, { left: `${right - tw}px`, top: `${y + h - 134}px`, width: `${tw}px` });
        if (this.videoTile.dataset.sign !== vs) { this.videoTile.dataset.sign = vs; this.videoTile.textContent = `▶ ${lab}`; this.showVideo(false); }
        tileShown = true;
        right -= tw + 10;
      }
      if (sp.alt && sp.target && !isWordSign(sp.target)) {
        const lab = `or sign ${signLabel(sp.alt)}`;
        const tw = measure(ctx, lab, SZ(0.45)) + 28;
        chip(ctx, lab, right - tw / 2, y + h - 120, th.accent2, { size: SZ(0.45) });
      }
      if (r && (r.mode || "survival") === "survival" && me.alive && r.state === "ACTIVE") {
        const [frac, col] = this.fuseLook(me, r);
        bar(ctx, [x + 30, y + h - 90, w - 160, 6], frac, col, { outline: false });
      }
      const tgt = sp.target;
      if (tgt) this.drawTarget(ctx, snap, tgt, x, y, w, h, t);
    }
    this.videoTile.classList.toggle("hidden", !tileShown);
    if (!tileShown) this.showVideo(false);
    if (snap) {
      const lab = snap.pred && snap.pred.label ? snap.pred.label : "-";
      const tw = measure(ctx, `seeing: ${lab}`, SZ(0.42));
      chip(ctx, `seeing: ${lab}`, x + 26 + tw / 2 + 14, y + h - 120, th.muted, { size: SZ(0.42) });
    }
    if (r) {
      let msg = null, col = th.text, sc = 1.2;
      if (r.state === "WAITING") this.drawRules(ctx, r);
      else if (r.state === "ACTIVE" && r.countdown > 0) [msg, col, sc] = [String(Math.ceil(r.countdown)), th.accent, 3.5];
      else if (r.state === "FINISHED") this.drawPodium(ctx, r, t);
      else if (me && !me.alive) [msg, col] = [`K.O.  #${me.ko_rank}  - spectating`, th.bad];
      if (msg) {
        const size = SZ(sc), tw = measure(ctx, msg, size);
        this.card(ctx, [x + w / 2 - tw / 2 - 28, y + h / 2 - size / 2 - 20, tw + 56, size + 40], 20, 6);
        text(ctx, msg, x + w / 2, y + h / 2 + size * 0.05, { size, color: col === th.warn ? th.accent2 : col, align: "center" });
      }
    }
    const [bt, bc, until] = this.banner;
    if (t < until && !(r && r.state === "FINISHED")) {
      const size = SZ(0.9), tw = measure(ctx, bt, size);
      this.card(ctx, [x + w / 2 - tw / 2 - 22, y + 185 - size / 2 - 12, tw + 44, size + 24], 16, 4);
      text(ctx, bt, x + w / 2, y + 186, { size, color: bc, align: "center" });
    }
  }

  drawTarget(ctx, snap, tgt, x, y, w, h, t) {
    const th = currentTheme(), sp = this.speller, sign = DATA.signs[tgt];
    const cx = x + w - 62, cy = y + h - 54;
    const dyn = sign && sign.motion === "dynamic", wsign = sign && sign.motion === "sign";
    let val = sp.progress;
    if (wsign) val = Math.min(1, (snap && snap.sign_score) || 0);
    if (dyn && snap) { const [st, p] = (snap.dyn_state || {})[tgt] || ["idle", 0]; val = st === "arming" ? p : st === "drawing" ? 1 : 0; }
    ctx.save(); if (val > 0.5) { ctx.shadowColor = th.good; ctx.shadowBlur = 8; }
    ring(ctx, cx, cy, 34, 8, val, val >= 1 ? th.good : th.accent, th.panel_hi); ctx.restore();
    text(ctx, wsign ? "SIGN" : tgt, cx, cy + 1, { size: wsign ? SZ(0.55) : SZ(1.1), align: "center" });
    if (wsign) {
      const guide = (snap && snap.guide) || {};
      const words = `${signLabel(tgt)}: ${sign.tip || ""}`.split(" ");
      const lines = [];
      let cur = "";
      for (const wd of words) { if ((cur + " " + wd).length > 58 && cur) { lines.push(cur); cur = wd; } else cur = `${cur} ${wd}`.trim(); }
      if (cur) lines.push(cur);
      const show = lines.slice(0, 2);
      if (guide.hint) show.push(guide.hint[0].toUpperCase() + guide.hint.slice(1));
      show.reverse().forEach((line, i) => this.note(ctx, line, x + w / 2, y + h - 118 - i * 30, th.accent2, 0.45, t, w - 60));
    } else if (dyn && snap) {
      const st = ((snap.dyn_state || {})[tgt] || ["idle"])[0];
      this.note(ctx, { idle: "point & hold still", arming: "hold still...", drawing: `draw the ${tgt}!` }[st], x + w / 2, y + h - 118, th.warn, 0.5, t);
    } else {
      const hint = this.coachHint(snap, tgt, t);
      if (hint) this.note(ctx, hint, x + w / 2, y + h - 118, th.accent2, 0.5, t, w - 60);
      else if (t - sp.letterStarted > cfg.STRUGGLE_SECONDS && sign) this.note(ctx, `Tip: ${sign.tip}`, x + w / 2, y + h - 118, th.warn, 0.45, t, w - 60);
    }
  }

  coachHint(snap, tgt, t) {
    const sign = DATA.signs[tgt], hand = snap && snap.hand, pred = snap && snap.pred;
    if (!sign || !hand || t - this.speller.letterStarted < 1.5 || sign.motion === "sign" || (pred && pred.label === tgt)) { this.coach.reset(); return null; }
    return this.coach.update(hand.features, sign.ref, tgt, pred, t);
  }

  showVideo(on) {
    const sign = this.videoTile.dataset.sign;
    if (on && sign) {
      const f = embed(sign);
      if (!f) return;
      const tile = this.videoTile;
      Object.assign(this.videoPop.style, { left: `${Math.max(10, parseFloat(tile.style.left) + parseFloat(tile.style.width) - 360)}px`, top: `${parseFloat(tile.style.top) - 214}px` });
      this.videoPop.replaceChildren(f);
      this.videoPop.classList.remove("hidden");
    } else if (!this.videoPop.classList.contains("hidden")) {
      this.videoPop.replaceChildren(); this.videoPop.classList.add("hidden");
    }
  }

  drawSurvival(ctx, me, r, t) {
    const th = currentTheme(), [x, y, w] = rectOf(this.areas.local_player_area);
    const playing = r.state === "ACTIVE" && r.countdown <= 0 && me.alive;
    const names = Object.fromEntries(r.players.map((p) => [p.player_id, p.name]));
    const hunters = r.players.filter((p) => p.alive && p.target_id === me.player_id).map((p) => p.name);
    const over = this.overtime(me) && playing;
    const extra = (over ? 1 : 0) + (me.alive && me.target_id ? 1 : 0) + (hunters.length ? 1 : 0);
    this.card(ctx, [x + 12, y + 12, 340, 84 + (extra ? 22 * extra + 6 : 0)]);
    const hp = me.hp, hpMax = r.rules.hp_start, low = hp < 30 && me.alive;
    text(ctx, "HEALTH", x + 24, y + 26, { size: 14, color: th.muted });
    text(ctx, hp.toFixed(0), x + 340, y + 26, { size: 18, color: low ? th.bad : th.text, align: "right" });
    ctx.save(); if (low) { ctx.shadowColor = th.bad; ctx.shadowBlur = 6 + 6 * Math.sin(t * 5); }
    bar(ctx, [x + 24, y + 36, 316, 10], hp / hpMax, th.bad, { end: th.good }); ctx.restore();
    const [frac, col, short] = this.fuseLook(me, r);
    text(ctx, "WORD TIMER", x + 24, y + 62, { size: 14, color: th.muted });
    if (over) {
      const pulse = 0.5 + 0.5 * Math.sin(t * 8);
      text(ctx, `OVERTIME  -${r.rules.overtime}/s`, x + 340, y + 62, { size: 16, align: "right", color: mix(th.bad, th.ink, 0.4 * pulse) });
      bar(ctx, [x + 24, y + 72, 316, 12], 1, mix(th.bad, "#000000", 0.55 - 0.3 * pulse));
      text(ctx, "sign a letter to stop the bleeding!", x + 24, y + 106, { size: 16, color: th.bad });
    } else if (r.state !== "ACTIVE") {
      text(ctx, `${r.word_time ?? 10}s at the start`, x + 340, y + 62, { size: 15, align: "right", color: th.muted });
      bar(ctx, [x + 24, y + 72, 316, 12], 1, mix(th.panel, th.ink, 0.25));
    } else {
      text(ctx, `${(me.fuse || 0).toFixed(1)}s`, x + 340, y + 62, { size: 19, align: "right", color: col });
      ctx.save(); if (short && playing) { ctx.shadowColor = th.bad; ctx.shadowBlur = 6 + 6 * Math.sin(t * 6); }
      bar(ctx, [x + 24, y + 72, 316, 12], frac, col); ctx.restore();
    }
    let ty = over ? y + 128 : y + 106;
    if (me.alive && me.target_id) { text(ctx, `TARGET: ${names[me.target_id] || "?"}`, x + 24, ty, { size: 16, color: th.bad, maxW: 316 }); ty += 22; }
    if (hunters.length) text(ctx, `TARGETED BY ${hunters.length}: ${hunters.slice(0, 3).join(", ")}`, x + 24, ty, { size: 15, color: mix(th.warn, th.ink, 0.2), maxW: 316 });
    this.rankBadge(ctx, me.alive ? `#${me.place}` : `#${me.ko_rank}`, me.alive ? `${r.alive_count}/${r.total} LEFT` : "K.O.", me.alive ? th.accent2 : th.bad);
    if (r.state !== "ACTIVE" || r.countdown > 0) return;
    const cx = x + 360 + (w - 80 - 360) / 2;
    const nxt = r.next_phase;
    if (nxt) { const soon = nxt[0] <= 10; chip(ctx, `refill ${r.word_time}s  >  ${nxt[1]}s in ${fmtClock(nxt[0])}`, cx, y + 28, soon ? th.warn : th.muted, { size: 15, pulse: soon, now: t }); }
    else chip(ctx, `refill ${r.word_time}s  (final speed)`, cx, y + 28, th.bad, { size: 15 });
    const pin = r.pressure_in;
    if (pin !== null && pin !== undefined) {
      const last = r.last_place || [], dmg = r.rules.pressure;
      if (last.includes(me.player_id)) chip(ctx, `YOU'RE LAST  -${dmg} in ${pin.toFixed(0)}s`, cx, y + 62, th.bad, { size: 17, pulse: true, now: t });
      else if (last.length) chip(ctx, `last: ${last.slice(0, 2).map((id) => names[id] || "?").join(", ")}  -${dmg} in ${pin.toFixed(0)}s`, cx, y + 62, th.warn, { size: 15 });
      else chip(ctx, `everyone level - last place hit in ${pin.toFixed(0)}s`, cx, y + 62, th.muted, { size: 15 });
    }
  }

  drawSprint(ctx, me, r, t) {
    const th = currentTheme(), [x, y, w] = rectOf(this.areas.local_player_area);
    this.card(ctx, [x + 12, y + 12, 340, 88]);
    const left = r.time_left || 0;
    const hurry = r.state === "ACTIVE" && r.countdown <= 0 && left <= 10;
    const col = hurry ? mix(th.bad, th.ink, 0.35 * (0.5 + 0.5 * Math.sin(t * 8))) : th.text;
    text(ctx, "TIME LEFT", x + 24, y + 26, { size: 14, color: th.muted });
    text(ctx, fmtClock(left), x + 24, y + 62, { size: 44, color: col });
    text(ctx, "WORDS", x + 340, y + 26, { size: 14, color: th.muted, align: "right" });
    text(ctx, String(me.words_done), x + 340, y + 62, { size: 44, color: th.accent, align: "right" });
    bar(ctx, [x + 24, y + 86, 316, 5], left / (r.duration || 1), hurry ? th.bad : th.accent, { outline: false });
    this.rankBadge(ctx, `#${me.place}`, `of ${r.total}`, th.accent2);
    if (r.state !== "ACTIVE" || r.countdown > 0) return;
    const ranked = [...r.players].sort((a, b) => a.place - b.place);
    const cx = x + 360 + (w - 80 - 360) / 2;
    if (ranked.length) {
      const lead = ranked[0];
      if (lead.player_id === me.player_id) {
        const ahead = lead.words_done - (ranked.length > 1 ? ranked[1].words_done : 0);
        chip(ctx, ahead ? `YOU LEAD  (+${ahead})` : "YOU LEAD  (tied)", cx, y + 28, th.good, { size: 15 });
      } else {
        const gap = lead.words_done - me.words_done;
        const msg = gap ? `leader: ${lead.name}  ${lead.words_done} words  (you -${gap})`
          : me.place === 1 ? `tied for the lead at ${lead.words_done} words` : `leader: ${lead.name}  (same words, more letters)`;
        chip(ctx, msg, cx, y + 28, me.place === 1 ? th.good : th.warn, { size: 15 });
      }
    }
    if (hurry) chip(ctx, `FINAL ${left.toFixed(0)} SECONDS`, cx, y + 62, th.bad, { size: 17, pulse: true, now: t });
  }

  rankBadge(ctx, big, small, color) {
    const th = currentTheme(), [x, y, w] = rectOf(this.areas.local_player_area);
    const cx = x + w - 41, cy = y + 43;
    ctx.save(); polygon(ctx, cx, cy + 4, 33, 6); ctx.fillStyle = th.ink; ctx.fill();
    polygon(ctx, cx, cy, 33, 6); ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = th.ink; ctx.stroke(); ctx.restore();
    text(ctx, big, cx, cy + 1, { size: 24, color: "#FFFFFF", align: "center" });
    const tw = measure(ctx, small, 13);
    rr(ctx, cx - tw / 2 - 8, y + 80, tw + 16, 19, 9.5); ctx.fillStyle = th.ink; ctx.fill();
    text(ctx, small, cx, y + 90, { size: 13, color: th.panel, align: "center" });
  }

  drawRules(ctx, r) {
    const th = currentTheme(), [x, y, w, h] = rectOf(this.areas.local_player_area);
    const lines = RULES_TEXT[r.mode || "survival"] || [];
    const code = !this.solo && this.client.code;
    const ch = 110 + 30 * lines.length, cx = x + w / 2, cy = y + h / 2 - (code ? 32 : 20);
    sticker(ctx, [cx - 330, cy - ch / 2, 660, ch], th.panel, { r: 22, depth: 7, outline: 2, alpha: 0.95 });
    text(ctx, (r.label || "").replace(/\b\w/g, (c) => c.toUpperCase()), cx, cy - ch / 2 + 36, { size: 37, color: th.accent, align: "center" });
    lines.forEach((line, i) => text(ctx, line, cx, cy - ch / 2 + 80 + i * 30, { size: 17, align: "center", maxW: 620, color: th.text, head: i === 0 }));
    text(ctx, "press Start Match (S) when everyone is in",
      cx, cy + ch / 2 - 22, { size: 18, color: th.good, align: "center" });
    if (code) {
      sticker(ctx, [cx - 230, cy + ch / 2 + 16, 460, 64], "#FFFFFF", { r: 16, depth: 5, outline: 2.5 });
      text(ctx, "ROOM CODE", cx - 210, cy + ch / 2 + 48, { size: 16, color: th.text });
      text(ctx, code, cx + 210, cy + ch / 2 + 50, { size: 40, color: th.accent, align: "right" });
    }
  }

  drawPodium(ctx, r, t) {
    const th = currentTheme(), [x, y, w, h] = rectOf(this.areas.local_player_area);
    const sheet = [x + 12, y + 12, w - 24, h - 120];
    sticker(ctx, sheet, th.panel, { r: 22, depth: 7, outline: 2, alpha: 0.97 });
    const [sx, sy, sw, sh] = sheet;
    this.confetti(ctx, sheet, t);
    const ranked = finalRanking(r), meId = this.client.playerId;
    const won = r.winner_id === meId;
    const title = won ? "You win!" : !ranked.length ? "Nobody survived" : "Final standings";
    text(ctx, title, sx + sw / 2 + 3, sy + 43, { size: 44, color: won ? th.accent : th.accent2, align: "center" });
    text(ctx, title, sx + sw / 2, sy + 40, { size: 44, color: won ? th.accent2 : th.accent, align: "center" });
    const sprint = r.mode === "sprint";
    const blocks = [[1, 0, 124, "#F4B63A"], [0, 1, 88, "#C9D2E3"], [2, 2, 64, "#DE8C4E"]];
    const bw = Math.min(170, (sw - 80) / 3), gap = 14, baseY = sy + sh - 18, left = sx + sw / 2 - (3 * bw + 2 * gap) / 2;
    for (const [slot, idx, bh, col] of blocks) {
      if (idx >= ranked.length) continue;
      const p = ranked[idx], bx = left + slot * (bw + gap), top = baseY - bh;
      sticker(ctx, [bx, top, bw, bh + 10], col, { r: 12, depth: 5, outline: 2.5 });
      text(ctx, String(idx + 1), bx + bw / 2, top + Math.min(bh / 2, 52), { size: 54, color: "#FFFFFF", align: "center" });
      const rad = idx === 0 ? 34 : 28, acx = bx + bw / 2, acy = top - 64 - rad;
      const pal = th.confetti || [th.accent, th.accent2, th.good];
      const sum = [...p.name].reduce((s, c) => s + c.charCodeAt(0), 0);
      const avatar = pal[sum % Math.max(1, pal.length - 1)];
      const img = p.thumb_img || (p.player_id === meId && this.video.videoWidth ? this.video : null);
      ctx.beginPath(); ctx.arc(acx, acy + 3, rad, 0, 6.283); ctx.fillStyle = th.ink; ctx.fill();
      ctx.beginPath(); ctx.arc(acx, acy, rad, 0, 6.283); ctx.fillStyle = avatar.toUpperCase() === "#FFFFFF" ? th.accent2 : avatar; ctx.fill();
      const drawn = img ? coverImage(ctx, img, [acx - rad, acy - rad, 2 * rad, 2 * rad], 0, true) : false;
      ctx.beginPath(); ctx.arc(acx, acy, rad, 0, 6.283); ctx.lineWidth = 2.5; ctx.strokeStyle = th.ink; ctx.stroke();
      if (!drawn) text(ctx, p.name.slice(0, 1).toUpperCase(), acx, acy + 2, { size: rad * 1.3, color: "#FFFFFF", align: "center" });
      if (idx === 0) {
        const cw = rad * 1.3, c0 = acy - rad - 4;
        ctx.beginPath();
        [[acx - cw / 2, c0], [acx - cw / 2, c0 - 20], [acx - cw / 4, c0 - 9], [acx, c0 - 26], [acx + cw / 4, c0 - 9], [acx + cw / 2, c0 - 20], [acx + cw / 2, c0]]
          .forEach(([px, py], i) => (i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
        ctx.closePath(); ctx.fillStyle = "#F4B63A"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = th.ink; ctx.stroke();
      }
      const you = p.player_id === meId;
      text(ctx, p.name + (you ? "  (you)" : ""), bx + bw / 2, top - 44, { size: 18, color: you ? th.accent2 : th.text, align: "center", maxW: bw + 10 });
      const stat = sprint ? `${p.words_done || 0} words` : idx === 0 && p.alive ? "last one standing" : `${p.words_done || 0} words`;
      text(ctx, stat, bx + bw / 2, top - 20, { size: 15, color: th.muted, align: "center", maxW: bw + 10, head: false });
    }
    const mine = ranked.findIndex((p) => p.player_id === meId);
    if (mine >= 3) chip(ctx, `you placed #${mine + 1} of ${ranked.length}`, sx + sw / 2, sy + 80, th.accent, { size: 17 });
  }

  confetti(ctx, [x, y, w, h], t) {
    const th = currentTheme(), cols = th.confetti || [th.accent, th.accent2, th.good, th.warn];
    let seed = 3;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    ctx.save(); rr(ctx, x, y, w, h, 22); ctx.clip(); ctx.globalAlpha = 0.9;
    for (let i = 0; i < 26; i++) {
      const xs = rnd(), speed = 40 + 50 * rnd(), phase = rnd(), sway = 4 + 10 * rnd();
      const fy = (phase * h + t * speed) % h, fx = x + xs * w + Math.sin(t * 2 + i) * sway;
      let c = cols[i % cols.length];
      if (c.toUpperCase() === "#FFFFFF") c = th.accent2;
      ctx.fillStyle = c;
      if (i % 3) ctx.fillRect(fx, y + fy, 7, 10); else { ctx.beginPath(); ctx.arc(fx + 3.5, y + fy + 3.5, 3.5, 0, 6.283); ctx.fill(); }
    }
    ctx.restore();
  }

  drawOpponents(ctx, t) {
    const th = currentTheme();
    this.tiles = [];
    if (!this.room) return;
    const opp = tileOrder(this.room.players, this.client.playerId), me = this.me();
    const rects = opponentTileRects(this.areas, opp.length);
    const M = this.areas.opponent_matrix_area;
    if (!opp.length && M.enabled) text(ctx, "no opponents yet", M.x + M.w / 2, M.y + M.h / 2, { size: 19, color: th.muted, align: "center" });
    const attacks = (this.room.mode || "survival") === "survival";
    opp.forEach((p, i) => {
      const [idx, rect] = rects[i];
      this.tiles.push([p, rect]);
      const targeted = attacks && me && p.player_id === me.target_id;
      this.drawTile(ctx, p, idx, rect, targeted, attacks && me && p.target_id === me.player_id && p.alive, t);
      if (targeted) {
        ctx.save(); ctx.shadowColor = th.bad; ctx.shadowBlur = 10 + 6 * Math.sin(t * 4);
        rr(ctx, ...rect, 12); ctx.lineWidth = 3; ctx.strokeStyle = th.bad; ctx.stroke(); ctx.restore();
      }
    });
  }

  drawTile(ctx, p, idx, rect, targeted, targetsMe, t) {
    const th = currentTheme(), [x, y, w, h] = rect, r = this.room || {};
    if (w < 20 || h < 20) return;
    const g = ctx.createLinearGradient(0, y, 0, y + h); g.addColorStop(0, "#FFFFFF"); g.addColorStop(1, th.panel_hi);
    sticker(ctx, rect, g, { r: 12, depth: 4, outline: 2 });
    const img = p.thumb_img;
    if (img) coverImage(ctx, img, rect, 12);
    if (targeted || targetsMe) { rr(ctx, x, y, w, h, 12); ctx.lineWidth = 3; ctx.strokeStyle = targeted ? th.bad : th.warn; ctx.stroke(); }
    if (!img && p.skeleton) drawSkeleton(ctx, p.skeleton, [x + 6, y + 24, w - 12, h - 56], p.is_bot ? th.accent2 : th.accent, "#FFFFFF", th.ink);
    const small = h < 110;
    const name = `${idx}  ${p.name}${p.is_bot && !small ? " (bot)" : ""}`;
    const nw = Math.min(w - 40, measure(ctx, name, 14) + 20);
    ctx.save(); ctx.globalAlpha = 0.85; rr(ctx, x + 6, y + 6, nw, 20, 10); ctx.fillStyle = th.ink; ctx.fill(); ctx.restore();
    text(ctx, name, x + 14, y + 17, { size: 14, color: th.panel, maxW: nw - 14 });
    if (p.detected_sign) text(ctx, p.detected_sign, x + w - 10, y + 17, { size: 17, color: th.accent, align: "right" });
    if (r.mode === "sprint") {
      const stat = `#${p.place}   ${p.words_done} words`, sw = measure(ctx, stat, 14) + 18;
      rr(ctx, x + 6, y + 30, sw, 20, 10); ctx.fillStyle = th.accent; ctx.fill();
      text(ctx, stat, x + 15, y + 41, { size: 14, color: "#FFFFFF" });
    } else {
      const hp = p.hp / (r.rules ? r.rules.hp_start : 100);
      bar(ctx, [x + 8, y + h - 14, w - 16, 7], Math.min(1, hp), th.bad, { end: th.good, outline: false });
      const pill = (label, pw) => { rr(ctx, x + 6, y + 30, pw, 18, 9); ctx.fillStyle = th.bad; ctx.fill(); text(ctx, label, x + 6 + pw / 2, y + 40, { size: 12, color: "#FFFFFF", align: "center" }); };
      if (p.alive && (r.last_place || []).includes(p.player_id)) pill("LAST", 46);
      else if (p.alive && (p.fuse ?? 1) <= 0 && r.state === "ACTIVE") pill("OVERTIME", 74);
    }
    if (p.sequence && p.sequence.length && p.alive) drawWord(ctx, p.sequence, p.step_index, x + w / 2, y + h - 30, small ? SZ(0.4) : SZ(0.55), w - 16);
    if (targetsMe) { rr(ctx, x + w - 58, y + 32, 52, 18, 9); ctx.fillStyle = th.warn; ctx.fill(); text(ctx, "> YOU", x + w - 32, y + 42, { size: 12, color: "#FFFFFF", align: "center" }); }
    const f = this.tileFlash[p.player_id];
    if (f && f.alpha(t) > 0) flashRect(ctx, rect, f.color, f.alpha(t), Math.max(8, w / 8));
    if (!p.alive) {
      ctx.save(); ctx.globalAlpha = 0.7; rr(ctx, x, y, w, h, 12); ctx.fillStyle = th.ink; ctx.fill(); ctx.restore();
      text(ctx, "K.O.", x + w / 2, y + h / 2 - 8, { size: Math.min(48, w / 2.6), color: th.bad, align: "center" });
      if (p.ko_rank) text(ctx, `#${p.ko_rank}`, x + w / 2, y + h / 2 + 22, { size: 19, color: th.panel, align: "center" });
    }
  }
}
