// The multiplayer screen layout (ui/layout.py): named areas on a 1280 x 720 stage, saved in this browser.
export const STAGE = [1280, 720];
const KEY = "signoff.layout.v1";

export function defaultAreas() {
  const a = {
    local_player_area: { x: 16, y: 72, w: 760, h: 560, enabled: true, resizable: true },
    opponent_matrix_area: { x: 792, y: 72, w: 472, h: 560, enabled: true, resizable: true },
    toolbar_area: { x: 16, y: 644, w: 760, h: 60, enabled: true, resizable: true, minH: 30 },
    target_controls_area: { x: 792, y: 644, w: 472, h: 60, enabled: true, resizable: true, minH: 30 },
  };
  for (let i = 1; i <= 9; i++) {
    const col = (i - 1) % 3, row = Math.floor((i - 1) / 3);
    a[`opponent_slot_${i}`] = { x: 800 + col * 156, y: 80 + row * 130, w: 150, h: 120, enabled: false, resizable: true };
  }
  return a;
}

export function loadLayout() {
  const areas = defaultAreas();
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    for (const [k, v] of Object.entries(saved)) {
      if (areas[k]) for (const f of ["x", "y", "w", "h", "enabled"]) if (f in v) areas[k][f] = v[f];
    }
  } catch { /* a broken save: use the default */ }
  return areas;
}

export function saveLayout(areas) {
  const out = {};
  for (const [k, a] of Object.entries(areas)) out[k] = { x: a.x, y: a.y, w: a.w, h: a.h, enabled: a.enabled };
  try { localStorage.setItem(KEY, JSON.stringify(out)); } catch { /* storage off */ }
}

export const rectOf = (a) => [a.x, a.y, a.w, a.h];

/** [rows, cols] for k tiles in a w x h area: the grid that shows the biggest 4:3 picture. */
export function gridDims(k, w = 0, h = 0, aspect = 4 / 3) {
  if (k <= 0) return [0, 0];
  if (w > 0 && h > 0) {
    let best = null;
    for (let rows = 1; rows <= k; rows++) {
      const cols = Math.ceil(k / rows);
      if ((rows - 1) * cols >= k) continue;
      const pic = Math.round(Math.min(w / cols, (h / rows) * aspect) * 1000) / 1000;
      const score = [pic, -(rows * cols - k)];
      if (!best || score[0] > best[0][0] || (score[0] === best[0][0] && score[1] > best[0][1])) best = [score, [rows, cols]];
    }
    return best[1];
  }
  return k === 1 ? [1, 1] : k === 2 ? [1, 2] : k <= 4 ? [2, 2] : k <= 6 ? [2, 3] : [3, 3];
}

export function subdivideGrid([x, y, w, h], k, gap = 8, pad = 8, top = 0) {
  if (!k) return [];
  x += pad; y += pad + top; w -= 2 * pad; h -= 2 * pad + top;
  const [rows, cols] = gridDims(k, w, h);
  const tw = (w - gap * (cols - 1)) / cols, th = (h - gap * (rows - 1)) / rows;
  return Array.from({ length: k }, (_, i) => {
    const r = Math.floor(i / cols), c = i % cols;
    return [Math.round(x + c * (tw + gap)), Math.round(y + r * (th + gap)), Math.floor(tw), Math.floor(th)];
  });
}

/** Where each of k opponents goes: [[slot 1..k, rect, detached], ...]. */
export function opponentTileRects(areas, k, gap = 8) {
  const attached = [];
  for (let i = 1; i <= k; i++) if (!(areas[`opponent_slot_${i}`] || {}).enabled) attached.push(i);
  const tiles = subdivideGrid(rectOf(areas.opponent_matrix_area), attached.length, gap, 8, 22);
  let t = 0;
  const out = [];
  for (let i = 1; i <= k; i++) out.push(attached.includes(i) ? [i, tiles[t++], false] : [i, rectOf(areas[`opponent_slot_${i}`]), true]);
  return out;
}
