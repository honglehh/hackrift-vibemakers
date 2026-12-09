// Animated page backgrounds per theme (ui/toolkit.py scenes): Festival bunting + confetti,
// Winter snow + fairy lights + hills, Autumn falling leaves. One fixed canvas behind everything.
import { THEMES } from "./themes.js";

let canvas, ctx, theme, bits = [], raf = 0, last = 0, decor = true;

/** Bunting / fairy lights along the top: off on the camera screens, where the top bar sits. */
export function setSceneDecor(on) { decor = on; }

export function startScene(el) {
  canvas = el;
  ctx = canvas.getContext("2d");
  addEventListener("resize", resize);
  resize();
  raf = requestAnimationFrame(frame);
}

export function setSceneTheme(name) {
  theme = THEMES[name] || THEMES.FESTIVAL;
  seed();
}

function resize() {
  const d = devicePixelRatio || 1;
  canvas.width = innerWidth * d; canvas.height = innerHeight * d;
  ctx.setTransform(d, 0, 0, d, 0, 0);
  seed();
}

const rnd = (a, b) => a + Math.random() * (b - a);

function seed() {
  if (!theme || !canvas) return;
  const n = Math.round((innerWidth * innerHeight) / (theme.scene === "winter" ? 9000 : 16000));
  bits = Array.from({ length: n }, () => newBit(true));
}

function newBit(anywhere) {
  const c = theme.confetti;
  return {
    x: rnd(0, innerWidth), y: anywhere ? rnd(0, innerHeight) : rnd(-60, -10),
    vy: theme.scene === "winter" ? rnd(12, 40) : rnd(18, 50), vx: rnd(-10, 10),
    r: theme.scene === "winter" ? rnd(1.5, 4.5) : rnd(4, 9), rot: rnd(0, 6.28), vr: rnd(-1.5, 1.5),
    sway: rnd(0, 6.28), color: c[Math.floor(Math.random() * c.length)], kind: Math.floor(rnd(0, 3)),
  };
}

function frame(t) {
  const dt = Math.min(0.05, (t - last) / 1000 || 0);
  last = t;
  if (theme && !document.hidden) draw(dt, t / 1000);
  raf = requestAnimationFrame(frame);
}

function draw(dt, t) {
  const w = innerWidth, h = innerHeight;
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, theme.bg); g.addColorStop(1, theme.bg2);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  if (theme.scene === "winter") hills(w, h);
  if (theme.scene === "autumn") sun(w, h);
  for (const b of bits) {
    b.y += b.vy * dt;
    b.x += (b.vx + Math.sin(t * 1.3 + b.sway) * 14) * dt;
    b.rot += b.vr * dt;
    if (b.y > h + 20) Object.assign(b, newBit(false));
    ctx.save();
    ctx.translate(b.x, b.y);
    ctx.rotate(b.rot);
    ctx.fillStyle = b.color;
    if (theme.scene === "winter") {
      ctx.globalAlpha = 0.85;
      ctx.beginPath(); ctx.arc(0, 0, b.r, 0, 6.29); ctx.fill();
    } else if (theme.scene === "autumn") leaf(b.r * 1.6, b.color);
    else if (b.kind === 0) ctx.fillRect(-b.r, -b.r / 2.5, b.r * 2, b.r / 1.25);
    else if (b.kind === 1) { ctx.beginPath(); ctx.arc(0, 0, b.r * 0.55, 0, 6.29); ctx.fill(); }
    else { ctx.beginPath(); ctx.moveTo(0, -b.r * 0.8); ctx.lineTo(b.r * 0.7, b.r * 0.5); ctx.lineTo(-b.r * 0.7, b.r * 0.5); ctx.fill(); }
    ctx.restore();
  }
  if (decor && theme.scene === "festival") bunting(w, t);
  if (decor && theme.scene === "winter") lights(w, t);
}

function leaf(s, color) {
  ctx.beginPath();
  ctx.moveTo(0, -s);
  ctx.quadraticCurveTo(s * 0.9, -s * 0.2, 0, s);
  ctx.quadraticCurveTo(-s * 0.9, -s * 0.2, 0, -s);
  ctx.fill();
  ctx.strokeStyle = "rgba(0,0,0,0.25)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, -s); ctx.lineTo(0, s * 1.2); ctx.stroke();
}

function bunting(w, t) {
  const cols = theme.confetti.slice(0, 5);
  for (let row = 0; row < 2; row++) {
    const y0 = 8 + row * 30, sag = 22, n = Math.ceil(w / 46) + 1;
    ctx.strokeStyle = theme.ink; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
      const x = (w * i) / 40, y = y0 + sag * Math.sin((Math.PI * i) / 40) * (row ? 0.7 : 1);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    for (let i = 0; i < n; i++) {
      const x = i * 46 + (row ? 23 : 0), u = x / w;
      const y = y0 + sag * Math.sin(Math.PI * Math.min(1, Math.max(0, u))) * (row ? 0.7 : 1);
      const sw = Math.sin(t * 2 + i) * 2;
      ctx.fillStyle = cols[(i + row * 2) % cols.length];
      ctx.beginPath(); ctx.moveTo(x - 13, y); ctx.lineTo(x + 13, y); ctx.lineTo(x + sw, y + 26); ctx.closePath();
      ctx.fill(); ctx.stroke();
    }
  }
}

function hills(w, h) {
  ctx.fillStyle = "#F4F9FF";
  ctx.beginPath(); ctx.moveTo(0, h);
  for (let i = 0; i <= 30; i++) ctx.lineTo((w * i) / 30, h * 0.82 - Math.sin(i * 0.45) * 30 - Math.sin(i * 0.17) * 25);
  ctx.lineTo(w, h); ctx.fill();
  ctx.fillStyle = "#E3EFFC";
  ctx.beginPath(); ctx.moveTo(0, h);
  for (let i = 0; i <= 30; i++) ctx.lineTo((w * i) / 30, h * 0.9 - Math.sin(i * 0.6 + 2) * 18);
  ctx.lineTo(w, h); ctx.fill();
}

function lights(w, t) {
  const cols = ["#FFD75E", "#FF7A8A", "#7FE0B0", "#8FB8FF"];
  ctx.strokeStyle = theme.ink; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i <= 40; i++) { const x = (w * i) / 40; const y = 14 + 18 * Math.sin((Math.PI * i) / 40 * 3) ** 2; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  ctx.stroke();
  for (let i = 0; i < Math.ceil(w / 40); i++) {
    const x = i * 40 + 20, y = 14 + 18 * Math.sin((Math.PI * x) / w * 3) ** 2 + 8;
    ctx.globalAlpha = 0.6 + 0.4 * Math.sin(t * 3 + i * 1.7);
    ctx.fillStyle = cols[i % cols.length];
    ctx.beginPath(); ctx.ellipse(x, y, 5, 7, 0, 0, 6.29); ctx.fill();
    ctx.globalAlpha = 1;
  }
}

function sun(w, h) {
  const g = ctx.createRadialGradient(w * 0.82, h * 0.2, 10, w * 0.82, h * 0.2, 160);
  g.addColorStop(0, "rgba(255,236,190,0.9)"); g.addColorStop(1, "rgba(255,236,190,0)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
}
