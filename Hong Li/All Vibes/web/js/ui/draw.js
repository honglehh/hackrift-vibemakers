// Small canvas drawing kit for the HUD screens (ui/toolkit.py stickers, chips, bars, rings), in logical px.
import { currentTheme } from "./themes.js";

export const HEAD = '"Boogaloo", "Trebuchet MS", system-ui, sans-serif';
export const BODY = 'system-ui, "Segoe UI", Roboto, sans-serif';

export function hexRgb(c) { const h = c.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
export function mix(a, b, k) {
  const A = hexRgb(a), B = hexRgb(b);
  return `#${A.map((v, i) => Math.round(v + (B[i] - v) * k).toString(16).padStart(2, "0")).join("")}`;
}

export function rr(ctx, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath(); ctx.roundRect(x, y, w, h, r);
}

/** A cartoon sticker: ink drop shadow, filled body, ink outline. */
export function sticker(ctx, [x, y, w, h], fill, { r = 12, depth = 4, outline = 2, alpha = 1, ink = null } = {}) {
  const th = currentTheme();
  ink = ink || th.ink;
  ctx.save(); ctx.globalAlpha = alpha;
  if (depth) { rr(ctx, x, y + depth, w, h, r); ctx.fillStyle = ink; ctx.fill(); }
  rr(ctx, x, y, w, h, r);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (outline) { ctx.lineWidth = outline; ctx.strokeStyle = ink; ctx.stroke(); }
  ctx.restore();
}

export function font(size, head = true) { return `${Math.round(size)}px ${head ? HEAD : BODY}`; }

/** Text; returns its width. align: left|center|right, base: middle|top|bottom|alphabetic. */
export function text(ctx, str, x, y, { size = 16, color = null, align = "left", base = "middle", head = true, maxW = 0 } = {}) {
  str = String(str);
  ctx.font = font(size, head);
  let w = ctx.measureText(str).width;
  if (maxW && w > maxW) { size *= maxW / w; ctx.font = font(size, head); w = maxW; }
  ctx.fillStyle = color || currentTheme().text;
  ctx.textAlign = align; ctx.textBaseline = base;
  ctx.fillText(str, x, y);
  return w;
}

export function measure(ctx, str, size, head = true) { ctx.font = font(size, head); return ctx.measureText(String(str)).width; }

/** A pill label centred at (cx, cy): filled in strong colours, cream with coloured text otherwise. */
export function chip(ctx, str, cx, cy, color, { size = 15, pulse = false, now = 0, maxW = 0 } = {}) {
  const th = currentTheme();
  let w = measure(ctx, str, size) + 28;
  if (maxW && w > maxW) { size *= maxW / w; w = maxW; }
  const h = size + 12;
  const lit = [th.bad, th.good, th.accent, th.accent2].includes(color);
  if (pulse) {
    ctx.save(); ctx.shadowColor = color; ctx.shadowBlur = 8 + 8 * (0.5 + 0.5 * Math.sin(now * 5));
    rr(ctx, cx - w / 2, cy - h / 2, w, h, h / 2); ctx.fillStyle = color; ctx.fill(); ctx.restore();
  }
  sticker(ctx, [cx - w / 2, cy - h / 2, w, h], lit ? color : th.panel, { r: h / 2, depth: 3, outline: 2 });
  text(ctx, str, cx, cy + 1, { size, color: lit ? "#FFFFFF" : color === th.muted ? th.text : mix(color, th.ink, 0.25), align: "center" });
  return w;
}

export function bar(ctx, [x, y, w, h], frac, color, { end = null, track = null, outline = true } = {}) {
  const th = currentTheme();
  frac = Math.min(1, Math.max(0, frac));
  rr(ctx, x, y, w, h, h / 2); ctx.fillStyle = track || th.track; ctx.fill();
  if (frac > 0.005) {
    let fill = color;
    if (end) { const g = ctx.createLinearGradient(x, 0, x + w, 0); g.addColorStop(0, color); g.addColorStop(1, end); fill = g; }
    ctx.save(); rr(ctx, x, y, w, h, h / 2); ctx.clip();
    ctx.fillStyle = fill; ctx.fillRect(x, y, w * frac, h); ctx.restore();
  }
  if (outline) { rr(ctx, x, y, w, h, h / 2); ctx.lineWidth = 1.5; ctx.strokeStyle = th.ink; ctx.stroke(); }
}

export function ring(ctx, cx, cy, r, width, val, color, track) {
  ctx.lineCap = "round"; ctx.lineWidth = width;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.strokeStyle = track; ctx.stroke();
  if (val > 0.005) { ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, val)); ctx.strokeStyle = color; ctx.stroke(); }
}

export function polygon(ctx, cx, cy, r, sides = 6, rot = -Math.PI / 2) {
  ctx.beginPath();
  for (let i = 0; i < sides; i++) { const a = rot + (i * 2 * Math.PI) / sides; const px = cx + r * Math.cos(a), py = cy + r * Math.sin(a); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); }
  ctx.closePath();
}

/** Draw an image covering rect (cropped), clipped to a rounded rect / circle. */
export function coverImage(ctx, img, [x, y, w, h], r = 12, circle = false) {
  const iw = img.videoWidth || img.naturalWidth || img.width, ih = img.videoHeight || img.naturalHeight || img.height;
  if (!iw || !ih) return false;
  const k = Math.max(w / iw, h / ih), sw = w / k, sh = h / k;
  ctx.save();
  if (circle) { ctx.beginPath(); ctx.arc(x + w / 2, y + h / 2, w / 2, 0, Math.PI * 2); } else rr(ctx, x, y, w, h, r);
  ctx.clip();
  ctx.drawImage(img, (iw - sw) / 2, (ih - sh) / 2, sw, sh, x, y, w, h);
  ctx.restore();
  return true;
}

/** A coloured frame fading in from the edges of rect (hit / phase flashes). */
export function flashRect(ctx, [x, y, w, h], color, alpha, border = 30) {
  if (alpha <= 0) return;
  ctx.save(); ctx.globalAlpha = Math.min(1, alpha);
  rr(ctx, x, y, w, h, 18); ctx.clip();
  const [r, g, b] = hexRgb(color);
  const edge = (x0, y0, x1, y1, rx, ry, rw, rh) => {
    const grd = ctx.createLinearGradient(x0, y0, x1, y1);
    grd.addColorStop(0, `rgba(${r},${g},${b},1)`); grd.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx.fillStyle = grd; ctx.fillRect(rx, ry, rw, rh);
  };
  edge(x, 0, x + border, 0, x, y, border, h); edge(x + w, 0, x + w - border, 0, x + w - border, y, border, h);
  edge(0, y, 0, y + border, x, y, w, border); edge(0, y + h, 0, y + h - border, x, y + h - border, w, border);
  ctx.restore();
}

export class Flash {
  constructor(seconds, color, peak = 0.5) { this.seconds = seconds; this.color = color; this.peak = peak; this.at = -1e9; }
  trigger(color = null, now = performance.now() / 1000) { if (color) this.color = color; this.at = now; }
  alpha(now) { const k = (now - this.at) / this.seconds; return k >= 0 && k < 1 ? this.peak * (1 - k) : 0; }
}

export const fmtClock = (s) => { s = Math.ceil(Math.max(0, s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
