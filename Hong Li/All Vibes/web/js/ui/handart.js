// Cartoon hands drawn from 21 landmarks (asl/handart.py): a palm and five tapered finger tubes,
// farthest first, each with an ink outline and a light fill, plus J / Z motion arrows.

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const RADIUS = [[0.125, 0.1], [0.1, 0.08], [0.105, 0.085], [0.1, 0.08], [0.085, 0.068]];
const PALM = [0, 1, 5, 9, 13, 17];

/** 63 floats or 21 points -> 21 [x, y, z]. */
export function points(f) {
  if (Array.isArray(f[0])) return f.map((p) => [p[0], p[1], p[2] || 0]);
  const p = [];
  for (let i = 0; i < 21; i++) p.push([f[3 * i], f[3 * i + 1], f[3 * i + 2] || 0]);
  return p;
}

export const palmLength = (p) => Math.hypot(p[9][0] - p[0][0], p[9][1] - p[0][1]);

function tube(ctx, pts, r0, r1, grow) {
  // a chain of round-capped segments whose width tapers base -> tip
  const n = pts.length - 1;
  for (let i = 0; i < n; i++) {
    const r = r0 + ((r1 - r0) * (i + 0.5)) / n;
    ctx.lineWidth = 2 * (r + grow);
    ctx.beginPath();
    ctx.moveTo(pts[i][0], pts[i][1]);
    ctx.lineTo(pts[i + 1][0], pts[i + 1][1]);
    ctx.stroke();
  }
}

function palmPath(ctx, xy, L) {
  const heel = (a, k) => [xy[0][0] + (a[0] - xy[0][0]) * k, xy[0][1] + (a[1] - xy[0][1]) * k];
  const pts = [heel(xy[1], 0.35), xy[1], xy[5], xy[9], xy[13], xy[17], heel(xy[17], 0.25)];
  // a bit of wrist below the heel
  const down = [xy[0][0] - xy[9][0], xy[0][1] - xy[9][1]];
  const dl = Math.hypot(...down) || 1;
  const w = [down[0] / dl * 0.18 * L, down[1] / dl * 0.18 * L];
  ctx.beginPath();
  ctx.moveTo(pts[0][0] + w[0], pts[0][1] + w[1]);
  for (const p of pts) ctx.lineTo(p[0], p[1]);
  ctx.lineTo(pts[pts.length - 1][0] + w[0], pts[pts.length - 1][1] + w[1]);
  ctx.closePath();
}

/**
 * Draw a hand. f: features (63) or 21 points (any units); at: where the wrist goes (canvas px);
 * palmPx: wrist -> middle knuckle length in px. Options: mirror, fill, ink, alpha, letter ("J"/"Z").
 */
export function drawHand(ctx, f, at, palmPx, opts = {}) {
  const { mirror = false, fill = "#FFE3C8", ink = "#1E2A5A", alpha = 1, letter = "", stroke = null, shade = "#F4C9A4" } = opts;
  const p = points(f);
  const L0 = palmLength(p) || 1;
  const k = palmPx / L0;
  const xy = p.map((q) => [at[0] + (mirror ? -1 : 1) * (q[0] - p[0][0]) * k, at[1] + (q[1] - p[0][1]) * k, q[2] * k]);
  const L = palmPx;
  const sw = stroke ?? Math.max(1.5, L * 0.045);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // parts, farthest first (bigger z = farther from the camera)
  const parts = [{ z: PALM.reduce((s, i) => s + xy[i][2], 0) / PALM.length + 0.02 * L, draw: (grow) => {
    palmPath(ctx, xy, L);
    if (grow) { ctx.lineWidth = 2 * grow; ctx.stroke(); }
    ctx.fill();
  } }];
  FINGERS.forEach((ch, fi) => {
    const pts = (fi === 0 ? [xy[1], xy[2], xy[3], xy[4]] : ch.map((i) => xy[i])).map((q) => [q[0], q[1]]);
    const z = ch.reduce((s, i) => s + xy[i][2], 0) / ch.length;
    parts.push({ z, draw: (grow) => tube(ctx, pts, RADIUS[fi][0] * L, RADIUS[fi][1] * L, grow) });
  });
  parts.sort((a, b) => b.z - a.z);
  for (const part of parts) {
    ctx.strokeStyle = ink; ctx.fillStyle = ink;
    part.draw(sw);                       // outline
    ctx.strokeStyle = fill; ctx.fillStyle = fill;
    part.draw(0);                        // fill
  }
  // knuckle creases
  ctx.strokeStyle = shade; ctx.lineWidth = Math.max(1, sw * 0.6);
  for (const ch of FINGERS.slice(1)) {
    const a = xy[ch[1]];
    ctx.beginPath(); ctx.arc(a[0], a[1], RADIUS[1][1] * L * 0.45, 0, Math.PI * 2); ctx.stroke();
  }
  if (letter === "J" || letter === "Z") motionArrow(ctx, xy, L, letter, mirror, ink, sw);
  ctx.restore();
}

function motionArrow(ctx, xy, L, letter, mirror, ink, sw) {
  const sx = mirror ? -1 : 1;
  let path;
  if (letter === "Z") {
    const o = [xy[8][0] + 0.25 * L * sx, xy[8][1] - 0.15 * L];
    const w = 0.75 * L * sx, h = 0.6 * L;
    path = [o, [o[0] + w, o[1]], [o[0], o[1] + h], [o[0] + w, o[1] + h]];
  } else {
    const o = [xy[20][0] + 0.35 * L * sx, xy[20][1] + 0.05 * L];
    const r = 0.28 * L;
    path = [o, [o[0], o[1] + 0.75 * L]];
    const c = [o[0] - r * sx, o[1] + 0.75 * L];
    for (let i = 1; i < 14; i++) {
      const t = (Math.PI * i) / 13;
      path.push([c[0] + r * sx * Math.cos(t), c[1] + r * Math.sin(t)]);
    }
  }
  ctx.save();
  ctx.strokeStyle = ink; ctx.lineWidth = sw * 1.3;
  ctx.setLineDash([0.1 * L, 0.06 * L]);
  ctx.beginPath();
  path.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])));
  ctx.stroke();
  ctx.setLineDash([]);
  const a = path[path.length - 2], b = path[path.length - 1];
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), s = 0.14 * L;
  ctx.fillStyle = ink;
  ctx.beginPath();
  ctx.moveTo(b[0] + Math.cos(ang) * s * 0.4, b[1] + Math.sin(ang) * s * 0.4);
  ctx.lineTo(b[0] + Math.cos(ang + 2.5) * s, b[1] + Math.sin(ang + 2.5) * s);
  ctx.lineTo(b[0] + Math.cos(ang - 2.5) * s, b[1] + Math.sin(ang - 2.5) * s);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

// ---- the "how it looks" diagram (game/learn.py draw_hand_diagram) ---------------------------------
const FINGER_COLORS = ["#E64D8D", "#2D4EB5", "#2E9F5E", "#EE8320", "#7B52C1"];
const CONN = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

/** A placement (x, y) -> canvas px that fits a hand into rect [x, y, w, h] with a margin. */
export function handFit(f, rect, pad = 0.14) {
  const p = points(f);
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const w = rect[2] * (1 - 2 * pad), h = rect[3] * (1 - 2 * pad);
  const k = Math.min(w / Math.max(x1 - x0, 1e-6), h / Math.max(y1 - y0, 1e-6));
  const cx = rect[0] + rect[2] / 2, cy = rect[1] + rect[3] / 2;
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  return (q) => [cx + (q[0] - mx) * k, cy + (q[1] - my) * k];
}

export function drawDiagram(ctx, rect, f, fit = null, live = false, ink = "#1E2A5A", palm = "#FFEDB8") {
  if (!f) return;
  const p = points(f);
  fit = fit || handFit(f, rect);
  const xy = p.map((q) => fit(q));
  ctx.save();
  ctx.beginPath(); ctx.rect(rect[0] + 2, rect[1] + 2, rect[2] - 4, rect[3] - 4); ctx.clip();
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  const line = (a, b, c, w) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); };
  const dot = (a, r, c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(a[0], a[1], r, 0, 6.29); ctx.fill(); };
  if (live) {
    for (const [a, b] of CONN) line(xy[a], xy[b], ink, 3);
    xy.forEach((q, i) => { const tip = [4, 8, 12, 16, 20].includes(i); dot(q, tip ? 5 : 3.5, ink); dot(q, tip ? 3 : 2, "#fff"); });
    ctx.restore();
    return;
  }
  ctx.fillStyle = palm; ctx.strokeStyle = ink; ctx.lineWidth = 2;
  ctx.beginPath(); PALM.forEach((i, j) => (j ? ctx.lineTo(xy[i][0], xy[i][1]) : ctx.moveTo(xy[i][0], xy[i][1]))); ctx.closePath();
  ctx.fill(); ctx.stroke();
  const order = [0, 1, 2, 3, 4].sort((a, b) => FINGERS[b].reduce((s, i) => s + p[i][2], 0) - FINGERS[a].reduce((s, i) => s + p[i][2], 0));
  for (const k of order) {
    const ch = FINGERS[k], col = FINGER_COLORS[k];
    for (let i = 1; i < 4; i++) line(xy[ch[i - 1]], xy[ch[i]], ink, 11);
    for (const a of ch) dot(xy[a], 5.5, ink);
    for (let i = 1; i < 4; i++) line(xy[ch[i - 1]], xy[ch[i]], col, 7);
    for (const a of ch.slice(0, 3)) dot(xy[a], 3.5, col);
    dot(xy[ch[3]], 7, ink); dot(xy[ch[3]], 5, col);
  }
  ctx.restore();
}
