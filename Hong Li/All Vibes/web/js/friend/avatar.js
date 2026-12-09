// The Digital Friend's face and body (friend/avatar.py), drawn on a canvas in "logical px".
export const MOODS = ["idle", "talk", "think", "listen", "happy"];
const HAIR = "rgb(34,36,52)";

function blinkAt(now) {
  const phase = now % 3.9;
  return phase > 0.17 ? 0 : 1 - Math.abs(phase - 0.085) / 0.085;
}

/** The face for a mood at time now; gazeAt [-1..1, -1..1] is where the eyes look while talking. */
export function moodLook(mood, now, gazeAt = null) {
  const L = { bob: 2.2 * Math.sin(now * 1.7), tilt: 2.2 * Math.sin(now * 0.8) + Math.sin(now * 2.3), gaze: [0, 0],
    blink: blinkAt(now), mouth: 0, smile: 0.35, brow: 0, tongue: 0, lean: 3 * Math.sin(now * 0.6) };
  if (mood === "talk") {
    const talk = Math.abs(Math.sin(now * 9)) * (0.55 + 0.45 * Math.abs(Math.sin(now * 2.7)));
    Object.assign(L, { mouth: 0.15 + 0.85 * talk, smile: 0.25, brow: 0.25 + 0.2 * Math.sin(now * 3.1), gaze: gazeAt || [0.5, 0.35] });
    L.tilt += 3 * Math.sin(now * 3.3);
  } else if (mood === "think") Object.assign(L, { gaze: [0.7, -0.85], smile: 0, brow: 0.7, tilt: 6 + L.tilt, mouth: 0 });
  else if (mood === "listen") Object.assign(L, { gaze: [0.95, 0.1], smile: 0.55, brow: 0.3 });
  else if (mood === "happy") {
    Object.assign(L, { smile: 1, brow: 0.7, tongue: 0.9, blink: Math.max(L.blink, 0.6), tilt: -6 + 3 * Math.sin(now * 5) });
    L.bob += 3 * Math.sin(now * 8);
  }
  return L;
}

function roundRectPts(cx, cy, w, h, r, n = 7) {
  const pts = [];
  for (const [sx, sy, a0] of [[1, 1, 0], [-1, 1, 90], [-1, -1, 180], [1, -1, 270]]) {
    const ox = cx + sx * (w / 2 - r), oy = cy + sy * (h / 2 - r);
    for (let i = 0; i <= n; i++) { const a = ((a0 + (90 * i) / n) * Math.PI) / 180; pts.push([ox + r * Math.cos(a), oy + r * Math.sin(a)]); }
  }
  return pts;
}

function facePts(a = 58, b = 70, n = 40) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n, c = Math.cos(t), s = Math.sin(t);
    let x = a * Math.sign(c) * Math.abs(c) ** 0.8;
    const y = b * Math.sign(s) * Math.abs(s) ** 0.9;
    if (s > 0) x *= 1 - 0.24 * s ** 1.5;
    pts.push([x, y]);
  }
  return pts;
}

const BACK_HAIR = [[-62, -22, 21], [-70, -4, 19], [-66, 18, 16], [-52, -48, 23], [-30, -66, 24], [-5, -74, 24],
  [22, -70, 24], [46, -58, 23], [62, -34, 22], [70, -8, 19], [66, 16, 16], [0, -52, 36]];
const FRINGE = [[-44, -50, 15], [-24, -56, 14], [-4, -58, 14], [16, -56, 14], [36, -52, 14], [52, -42, 12], [-56, -38, 12]];
const CURL_MARKS = [[-30, -70, 10], [6, -76, 9], [40, -64, 9], [-58, -44, 8], [60, -22, 8], [-4, -52, 7]];

class Pen {
  constructor(ctx, ink, fill, accent) { this.c = ctx; this.ink = ink; this.fill = fill; this.accent = accent; this.hair = HAIR; this.curl = "rgb(139,140,149)"; }
  path(pts, closed) { const c = this.c; c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); if (closed) c.closePath(); }
  poly(pts, { fill = null, ink = null, width = 3, closed = true } = {}) {
    this.path(pts, closed);
    if (fill) { this.c.fillStyle = fill; this.c.fill(); }
    if (width > 0) { this.c.strokeStyle = ink || this.ink; this.c.lineWidth = width; this.c.stroke(); }
  }
  line(a, b, width = 3, color = null) { this.poly([a, b], { width, ink: color, closed: false }); }
  circle(p, r, { fill = null, width = 0, color = null } = {}) {
    const c = this.c; c.beginPath(); c.arc(p[0], p[1], Math.max(0.5, r), 0, 6.2832);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (width > 0) { c.strokeStyle = color || this.ink; c.lineWidth = width; c.stroke(); }
  }
  ellipse(p, [rx, ry], { fill = null, width = 0, color = null, start = 0, end = 360, angle = 0 } = {}) {
    const c = this.c, d = Math.PI / 180;
    c.beginPath(); c.ellipse(p[0], p[1], Math.max(0.5, rx), Math.max(0.5, ry), angle * d, start * d, end * d);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (width > 0) { c.strokeStyle = color || this.ink; c.lineWidth = width; c.stroke(); }
  }
  curve(pts, width = 3, color = null) { this.poly(pts, { width, ink: color, closed: false }); }
}

function blobs(pen, circles, tf, inkW = 3) {
  for (const [x, y, r] of circles) pen.circle(tf([x, y]), r + inkW / 2, { fill: pen.ink });
  for (const [x, y, r] of circles) pen.circle(tf([x, y]), r - inkW / 2, { fill: pen.hair });
}

function drawFigure(pen, cx, top, look) {
  const hx = cx + look.lean * 0.5, hy = top + 132 + look.bob;
  const neck = [cx + look.lean * 0.2, hy + 66];
  const a = (look.tilt * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
  const head = ([x, y]) => { const X = hx + x - neck[0], Y = hy + y - neck[1]; return [X * ca - Y * sa + neck[0], X * sa + Y * ca + neck[1]]; };
  const shY = neck[1] + 28 + look.bob * 0.4, ln = look.lean;
  pen.poly([[cx - 104 + ln, 520], [cx - 110 + ln, shY + 130], [cx - 118 + ln, shY + 52], [cx - 128 + ln, shY + 18],
    [cx - 112 + ln, shY - 2], [cx - 62 + ln * 0.5, shY - 10], [cx - 28, neck[1] + 8], [cx + 28, neck[1] + 8],
    [cx + 62 + ln * 0.5, shY - 10], [cx + 112 + ln, shY - 2], [cx + 128 + ln, shY + 18], [cx + 118 + ln, shY + 52],
    [cx + 110 + ln, shY + 130], [cx + 104 + ln, 520]], { fill: pen.fill, width: 3.2 });
  pen.curve([[cx - 44, neck[1] + 6], [cx - 24, neck[1] + 34], [cx, neck[1] + 42], [cx + 24, neck[1] + 34], [cx + 44, neck[1] + 6]], 2.6);
  pen.poly([[neck[0] - 26, hy + 48], [neck[0] - 24, neck[1] + 10], [neck[0] + 24, neck[1] + 10], [neck[0] + 26, hy + 48]],
    { fill: pen.fill, width: 2.8, closed: false });
  blobs(pen, BACK_HAIR, head);
  for (const ex of [-1, 1]) pen.ellipse(head([ex * 58, 8]), [9, 15], { fill: pen.fill, width: 2.6, angle: look.tilt });
  pen.poly(facePts().map(head), { fill: pen.fill, width: 3.2 });
  blobs(pen, FRINGE, head, 2.8);
  for (const [x, y, r] of CURL_MARKS) pen.ellipse(head([x, y]), [r, r * 0.8], { width: 1.8, start: 200, end: 470, angle: look.tilt, color: pen.curl });
  const [gx, gy] = look.gaze;
  for (const ex of [-1, 1]) {
    const ecx = ex * 30, ecy = -6;
    pen.poly(roundRectPts(ecx, ecy, 50, 38, 10).map(head), { width: 3.6 });
    const eye = head([ecx + gx * 7, ecy + gy * 5]);
    if (look.blink > 0.75) pen.line(head([ecx - 8 + gx * 7, ecy + gy * 5]), head([ecx + 8 + gx * 7, ecy + gy * 5]), 2.6);
    else if (look.blink > 0.3) pen.ellipse(eye, [8, 5], { width: 2.6, start: 180, end: 360, angle: look.tilt });
    else pen.circle(eye, 4.6, { fill: pen.ink });
    const browY = ecy - 29 - look.brow * 9, t = -ex * look.brow * 3;
    pen.line(head([ecx - 20, browY + t * 0.4]), head([ecx + 20, browY - t * 0.4 - ex * 1.5]), 4.2);
  }
  pen.line(head([-5, -8]), head([5, -8]), 3);
  for (const ex of [-1, 1]) pen.line(head([ex * 55, -10]), head([ex * 59, -4]), 2.6);
  pen.curve([[-3, 6], [-7, 24], [0, 28], [7, 24]].map(head), 2.4);
  const sm = look.smile, my = 44;
  pen.curve([[-24, my - 8 + 2 * sm], [-12, my - 14], [0, my - 10], [12, my - 14], [24, my - 8 + 2 * sm]].map(head), 3.4);
  if (look.mouth > 0.08) {
    pen.ellipse(head([0, my + 4 + 3 * look.mouth]), [13 + 3 * look.mouth, 3 + 10 * look.mouth], { fill: pen.ink, angle: look.tilt });
    if (look.mouth > 0.45) pen.ellipse(head([0, my + 8 + 8 * look.mouth]), [8, 4], { fill: pen.accent, angle: look.tilt });
  } else {
    pen.curve([[-16, my + 3 - 2 * sm], [-8, my + 7 + 5 * sm], [0, my + 8 + 6 * sm], [8, my + 7 + 5 * sm], [16, my + 3 - 2 * sm]].map(head), 3);
    if (look.tongue > 0.1) {
      pen.ellipse(head([2, my + 10 + 5 * look.tongue]), [9, 4 + 7 * look.tongue], { fill: pen.accent, width: 2.2, start: 0, end: 180, angle: look.tilt });
      pen.line(head([2, my + 9]), head([2, my + 9 + 6 * look.tongue]), 1.6);
    }
  }
  for (const [dx, dy] of [[-26, 58], [-15, 63], [-4, 66], [8, 65], [19, 61], [27, 54], [-33, 48], [34, 46], [0, 72], [-20, 70], [14, 71]]) {
    pen.circle(head([dx, dy]), 1.3, { fill: pen.ink });
  }
}

/**
 * Draw the friend in a card of w x h logical px (ctx already scaled to logical px, origin at the card's
 * top-left). scale / top size and place the character (see body_points in friend.json).
 */
export function drawAvatar(ctx, w, look, { ink, fill, accent, scale = 1.16, top = 0 } = {}) {
  ctx.save();
  ctx.scale(scale, scale);
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  drawFigure(new Pen(ctx, ink, fill, accent), w / 2 / scale, top, look);
  ctx.restore();
}
