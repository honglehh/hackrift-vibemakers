// Edit Layout (ui/layout.py LayoutEditor): drag the multiplayer screen's areas around, resize them from the
// corner, detach opponent tiles into their own slots; saved in this browser.
import { STAGE, loadLayout, saveLayout, defaultAreas, rectOf, opponentTileRects } from "../core/layout.js";
import { currentTheme } from "../ui/themes.js";
import { el, toast } from "../ui/dom.js";
import { go } from "../app.js";
import { sticker, text, rr } from "../ui/draw.js";

const GRID = 10, HANDLE = 16, PREVIEW_OPPONENTS = 4;
const NAMES = { local_player_area: "your camera", opponent_matrix_area: "opponents", toolbar_area: "toolbar", target_controls_area: "target buttons" };

export async function open(root) { return new LayoutScreen(root); }

class LayoutScreen {
  constructor(root) {
    this.areas = loadLayout(); this.snap = true; this.drag = null; this.hover = null; this.dirty = false;
    this.canvas = el("canvas", { class: "play-hud", style: "pointer-events:auto;cursor:default" });
    this.status = el("div", { class: "layout-status" });
    this.snapBtn = el("button", { class: "btn small on", onclick: () => this.toggleSnap() }, "Snap: on (G)");
    this.slots = el("div", { class: "layout-slots" });
    const bar = el("div", { class: "layout-bar" },
      el("button", { class: "btn small green", onclick: () => this.save() }, "Save Layout"),
      el("button", { class: "btn small warn", onclick: () => this.reset() }, "Reset Default"),
      this.snapBtn, el("button", { class: "btn small", onclick: () => this.leave() }, "Back"));
    this.stage = el("div", { class: "play-stage", style: `width:${STAGE[0]}px;height:${STAGE[1]}px` }, this.canvas, bar, this.status, this.slots);
    this.page = el("div", { class: "play-page" }, this.stage);
    root.append(this.page);
    this.canvas.addEventListener("pointerdown", (e) => this.down(e));
    this.canvas.addEventListener("pointermove", (e) => this.move(e));
    addEventListener("pointerup", this.onUp = () => { if (this.drag) { this.drag = null; this.dirty = true; this.say(); } });
    this.canvas.addEventListener("contextmenu", (e) => { e.preventDefault(); this.detachAt(this.pos(e)); });
    addEventListener("keydown", this.onKey = (e) => { if (e.key === "g" || e.key === "G") this.toggleSnap(); else if (e.key === "Escape") this.leave(); });
    addEventListener("resize", this.onResize = () => this.fit());
    this.fit(); this.renderSlots(); this.say();
    this.raf = requestAnimationFrame(this.loop = () => { this.draw(); this.raf = requestAnimationFrame(this.loop); });
  }

  stop() {
    cancelAnimationFrame(this.raf);
    removeEventListener("pointerup", this.onUp); removeEventListener("keydown", this.onKey); removeEventListener("resize", this.onResize);
  }

  leave() { if (this.dirty && !confirm("Leave without saving the layout?")) return; go("/settings"); }

  fit() {
    const [W, H] = STAGE, s = Math.min(innerWidth / W, innerHeight / H);
    this.scale = s;
    this.stage.style.transform = `translate(${(innerWidth - W * s) / 2}px, ${(innerHeight - H * s) / 2}px) scale(${s})`;
    this.k = Math.max(1, s * (window.devicePixelRatio || 1));
    this.canvas.width = Math.round(W * this.k); this.canvas.height = Math.round(H * this.k);
  }

  pos(e) { const r = this.stage.getBoundingClientRect(); return [(e.clientX - r.left) / this.scale, (e.clientY - r.top) / this.scale]; }
  say(msg = "") {
    this.status.textContent = msg || "Drag an area to move it, its corner to resize it.  G: snap to grid.  Right-click an opponent tile: give it its own slot.";
  }
  toggleSnap() { this.snap = !this.snap; this.snapBtn.textContent = `Snap: ${this.snap ? "on" : "off"} (G)`; this.snapBtn.classList.toggle("on", this.snap); }
  snapV(v) { return this.snap ? Math.round(v / GRID) * GRID : Math.round(v); }
  editable() { return Object.entries(this.areas).filter(([, a]) => a.enabled); }

  areaAt([x, y]) {
    const list = this.editable();
    for (let i = list.length - 1; i >= 0; i--) {
      const [n, a] = list[i];
      if (x >= a.x + a.w - HANDLE && x < a.x + a.w && y >= a.y + a.h - HANDLE && y < a.y + a.h) return [n, "resize"];
    }
    for (let i = list.length - 1; i >= 0; i--) {
      const [n, a] = list[i];
      if (x >= a.x && x < a.x + a.w && y >= a.y && y < a.y + a.h) return [n, "move"];
    }
    return [null, null];
  }

  down(e) {
    if (e.button !== 0) return;
    const p = this.pos(e), [n, mode] = this.areaAt(p);
    if (n) { const a = this.areas[n]; this.drag = { n, mode, from: p, rect: [a.x, a.y, a.w, a.h] }; this.canvas.setPointerCapture(e.pointerId); }
  }

  move(e) {
    const p = this.pos(e);
    if (!this.drag) { const [n, mode] = this.areaAt(p); this.hover = n; this.canvas.style.cursor = mode === "resize" ? "nwse-resize" : n ? "move" : "default"; return; }
    const { n, mode, from, rect: [rx, ry, rw, rh] } = this.drag, a = this.areas[n], [W, H] = STAGE;
    const dx = p[0] - from[0], dy = p[1] - from[1];
    if (mode === "move") { a.x = Math.min(Math.max(this.snapV(rx + dx), 0), W - rw); a.y = Math.min(Math.max(this.snapV(ry + dy), 0), H - rh); }
    else { a.w = Math.max(60, Math.min(this.snapV(rw + dx), W - rx)); a.h = Math.max(a.minH || 40, Math.min(this.snapV(rh + dy), H - ry)); }
    this.say(`${NAMES[n] || n.replaceAll("_", " ")}: (${a.x}, ${a.y}, ${a.w}, ${a.h})`);
  }

  detachAt([x, y]) {
    for (const [idx, r] of opponentTileRects(this.areas, PREVIEW_OPPONENTS)) {
      if (x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]) { this.toggleSlot(idx, r); return; }
    }
  }

  toggleSlot(i, rect = null) {
    const s = this.areas[`opponent_slot_${i}`];
    s.enabled = !s.enabled;
    if (s.enabled && rect) [s.x, s.y, s.w, s.h] = rect.map(Math.round);
    this.dirty = true; this.renderSlots();
    this.say(`opponent ${i} ${s.enabled ? "detached: drag it anywhere" : "back in the opponents grid"}`);
  }

  renderSlots() {
    this.slots.replaceChildren(el("span", { class: "label" }, "Own slot for opponent:"),
      ...Array.from({ length: 9 }, (_, k) => el("button", { class: `btn small square${this.areas[`opponent_slot_${k + 1}`].enabled ? " on" : ""}`,
        title: "Give this opponent its own tile you can place anywhere", onclick: () => this.toggleSlot(k + 1) }, String(k + 1))));
  }

  save() { saveLayout(this.areas); this.dirty = false; toast("Layout saved"); this.say("Saved: the multiplayer screen uses it from the next match."); }
  reset() { this.areas = defaultAreas(); this.dirty = true; this.renderSlots(); this.say("Default layout restored (not saved yet)"); }

  draw() {
    const ctx = this.canvas.getContext("2d"), th = currentTheme(), [W, H] = STAGE;
    ctx.setTransform(this.k, 0, 0, this.k, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (this.snap) {
      ctx.strokeStyle = "rgba(30,42,90,0.12)"; ctx.lineWidth = 1;
      for (let x = 0; x < W; x += GRID * 4) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      for (let y = 0; y < H; y += GRID * 4) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
    }
    const A = this.areas;
    if (A.local_player_area.enabled) { const g = ctx.createLinearGradient(A.local_player_area.x, A.local_player_area.y, A.local_player_area.x + A.local_player_area.w, A.local_player_area.y + A.local_player_area.h); g.addColorStop(0, "#9CBDF3"); g.addColorStop(1, th.accent); sticker(ctx, rectOf(A.local_player_area), g, { r: 18, depth: 6, outline: 3 }); }
    if (A.opponent_matrix_area.enabled) sticker(ctx, rectOf(A.opponent_matrix_area), th.panel_hi, { r: 18, depth: 6, outline: 2.5 });
    for (const [idx, r] of opponentTileRects(A, PREVIEW_OPPONENTS)) {
      sticker(ctx, r, "#FFFFFF", { r: 12, depth: 4, outline: 2 });
      text(ctx, `opponent ${idx}`, r[0] + r[2] / 2, r[1] + r[3] / 2, { size: 18, color: th.muted, align: "center" });
    }
    for (const [n, a] of this.editable()) {
      const hot = n === (this.drag ? this.drag.n : this.hover);
      const col = hot ? th.accent2 : th.warn;
      ctx.save(); ctx.setLineDash([8, 6]); ctx.lineWidth = hot ? 3 : 2; ctx.strokeStyle = col;
      rr(ctx, a.x, a.y, a.w, a.h, 6); ctx.stroke(); ctx.restore();
      ctx.fillStyle = col; ctx.fillRect(a.x + a.w - HANDLE, a.y + a.h - HANDLE, HANDLE, HANDLE);
      ctx.strokeStyle = th.ink; ctx.lineWidth = 1.5; ctx.strokeRect(a.x + a.w - HANDLE, a.y + a.h - HANDLE, HANDLE, HANDLE);
      const label = NAMES[n] || n.replace("opponent_slot_", "opponent ");
      text(ctx, label, a.x + 8, a.y + 14, { size: 17, color: th.ink });
    }
  }
}
