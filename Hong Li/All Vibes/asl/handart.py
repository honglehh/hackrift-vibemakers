"""Original line-art hands drawn from 21 landmarks (no image assets).

A hand is drawn like a cartoon: a palm with a bit of wrist, and five fingers
as tapered tubes. Each part is drawn farthest first, with an ink outline and a
light fill, so nearer fingers cover the ones behind them. Knuckle creases and
J / Z motion arrows finish it off.

    img, wrist = render_hand(features, palm_px=90, mirror=False, letter="J")
    # img: (h, w, 4) RGBA uint8; wrist: (x, y) of the wrist inside img

Used by Learn mode as a translucent "fit your hand into this" overlay.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SUB = 16                    # cv2 sub-pixel factor (shift=4)
_PALM = (0, 1, 5, 9, 13, 17)
_FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
# finger tube radius as a fraction of palm length (wrist -> middle knuckle), base -> tip
_RADIUS = ((0.125, 0.10), (0.10, 0.08), (0.105, 0.085), (0.10, 0.08), (0.085, 0.068))


def palm_length(pts) -> float:
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 3 if np.size(pts) == 63 else 2)
    return float(np.linalg.norm(p[9, :2] - p[0, :2]))


def _paint(rgb, alpha, mask, color, a):
    """Overwrite-composite a coverage mask (uint8 0..255) with colour and alpha a.
    Only the mask's bounding box is touched."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return
    m = mask[y:y + h, x:x + w].astype(np.float32) * (1.0 / 255.0)
    sub = rgb[y:y + h, x:x + w]
    m3 = m[..., None]
    sub *= 1 - m3
    sub += np.asarray(color, np.float32) * m3
    al = alpha[y:y + h, x:x + w]
    al *= 1 - m
    al += a * m


def _dilate(m, kern):
    """cv2.dilate limited to the mask's bounding box (much faster on big sprites)."""
    x, y, w, h = cv2.boundingRect(m)
    out = np.zeros_like(m)
    if w == 0 or h == 0:
        return out
    r = kern.shape[0] // 2 + 1
    x0, y0 = max(0, x - r), max(0, y - r)
    x1, y1 = min(m.shape[1], x + w + r), min(m.shape[0], y + h + r)
    out[y0:y1, x0:x1] = cv2.dilate(m[y0:y1, x0:x1], kern)
    return out


def _P(xy):
    return (np.asarray(xy, np.float64) * SUB).round().astype(np.int32)


def render_hand(features, palm_px: float, mirror: bool = False, letter: str = "", *,
                fill=(255, 255, 255), ink=(30, 42, 90), fill_alpha=0.35, line_alpha=0.9,
                stroke: float | None = None, halo=None, detail: bool = False):
    """RGBA sprite of the hand, scaled so the palm is ``palm_px`` long.
    ``mirror`` flips it for a left hand. ``halo`` (a colour) adds a light line
    inside the ink outline so it reads on dark and light backgrounds.
    ``detail`` draws a more lifelike hand (the Digital Friend's): the thumb grows out of the palm
    (no seam at its base), fingernails show where you see the back of a finger, palm lines where
    you see the palm, and parts farther away are a shade darker so folded fingers read clearly.
    Returns (image, wrist_xy_in_image)."""
    f = np.asarray(features, dtype=np.float32).reshape(21, 3)
    xy = f[:, :2].copy()
    if mirror:
        xy[:, 0] *= -1
    L0 = max(palm_length(f), 1e-6)
    s = palm_px / L0
    xy *= s
    L = palm_px
    z = f[:, 2] * s
    P3 = np.column_stack([xy, z])                 # as drawn (x mirrored), z: smaller = nearer you
    n_palm = np.cross(P3[5] - P3[0], P3[17] - P3[0])
    n_palm *= (1.0 if mirror else -1.0) / max(float(np.linalg.norm(n_palm)), 1e-6)   # out of the palm
    facing = float(-n_palm[2])                    # > 0: you see the palm, < 0: the back of the hand
    stroke = stroke or max(2.0, L * 0.035)
    # canvas around the hand (+ room for the wrist stub, outline and motion arrows)
    down = xy[0] - xy[9]
    down = down / max(float(np.linalg.norm(down)), 1e-6)
    wrist_end = xy[0] + down * 0.62 * L
    extra = np.vstack([xy, wrist_end[None]])
    pad = 0.35 * L + 3 * stroke
    lo = extra.min(0) - pad
    hi = extra.max(0) + pad
    if letter in ("J", "Z"):
        lo -= 0.7 * L
        hi += 0.7 * L
    W, H = int(math.ceil(hi[0] - lo[0])), int(math.ceil(hi[1] - lo[1]))
    xy -= lo
    wrist_end -= lo
    P3 = np.column_stack([xy, z])
    rgb = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    sw = stroke
    hw = stroke * 0.7

    def part(draw, shade=0.0):
        """Each draw(m, grow) is called with a growth in px, so outlines are the
        same shapes drawn fatter (exact and much faster than dilating)."""
        layers = [(sw + hw, ink), (sw, halo)] if halo is not None else [(sw, ink)]
        for grow, col in layers:
            m = np.zeros((H, W), np.uint8)
            draw(m, grow)
            _paint(rgb, alpha, m, col, line_alpha)
        m = np.zeros((H, W), np.uint8)
        draw(m, 0.0)
        col = fill if not shade else tuple(float(c) * (1 - shade) + float(k) * shade for c, k in zip(fill, ink))
        _paint(rgb, alpha, m, col, fill_alpha)

    # palm + wrist
    pw = float(np.linalg.norm(xy[5] - xy[17]))
    side = np.array([-down[1], down[0]])
    if np.dot(side, xy[17] - xy[5]) < 0:
        side = -side

    # heel of the hand: either side of the wrist point, thumb side narrower
    heel_t = xy[0] - side * 0.22 * pw
    heel_p = xy[0] + side * 0.42 * pw + (xy[17] - xy[0]) * 0.08

    knuckles = []
    if detail and facing < -0.2:
        for k in range(1, 5):
            mcp, tip = _FINGERS[k][0], _FINGERS[k][3]
            if np.linalg.norm(P3[tip] - P3[0]) < 1.15 * np.linalg.norm(P3[mcp] - P3[0]):   # folded down
                knuckles.append((xy[mcp] + (xy[9] - xy[0]) * 0.04, _RADIUS[k][0] * L * 0.95))

    def palm(m, grow):
        # with detail, the web of skin to the thumb's first joint is part of the palm (the thumb's
        # fleshy base), so the thumb grows out of the hand instead of sitting on it
        mound = [xy[2]] if detail and np.dot(xy[2] - xy[0], side) < np.dot(xy[5] - xy[0], side) else []
        poly = [heel_t, xy[1]] + mound + [xy[5], xy[9], xy[13], xy[17], heel_p]
        cv2.fillPoly(m, [_P(poly)], 255, cv2.LINE_AA, shift=4)
        for c, rad in knuckles:                   # detail, back of a fist: the knuckles stand out
            cv2.circle(m, tuple(_P(c)), int(round((rad + grow) * SUB)), 255, -1, cv2.LINE_AA, shift=4)
        r = 0.09 * L + grow
        for a, b in zip(poly, poly[1:] + poly[:1]):           # rounded edges
            cv2.line(m, tuple(_P(a)), tuple(_P(b)), 255, max(1, int(round(2 * r))), cv2.LINE_AA,
                     shift=4)
        # wrist: continues the heel straight down (the cut end is not outlined)
        quad = [heel_t - side * grow, heel_p + side * grow, heel_p + side * grow + down * 0.55 * L,
                heel_t - side * grow + down * 0.55 * L]
        cv2.fillPoly(m, [_P(quad)], 255, cv2.LINE_AA, shift=4)

    def finger(k):
        chain = _FINGERS[k]
        r0, r1 = _RADIUS[k]
        start = (xy[2] if detail else xy[0] * 0.25 + xy[1] * 0.75) if k == 0 else xy[chain[0]]
        pts = [start] + [xy[i] for i in chain[1:]]

        def draw(m, grow):
            n = len(pts) - 1
            for i, (a, b) in enumerate(zip(pts, pts[1:])):
                r = (r0 + (r1 - r0) * (i + 1) / n) * L + grow
                cv2.line(m, tuple(_P(a)), tuple(_P(b)), 255, max(1, int(round(2 * r))), cv2.LINE_AA,
                         shift=4)
                cv2.circle(m, tuple(_P(b)), int(round(r * SUB)), 255, -1, cv2.LINE_AA, shift=4)
            cv2.circle(m, tuple(_P(pts[0])), int(round((r0 * L + grow) * SUB)), 255, -1, cv2.LINE_AA,
                       shift=4)
        return draw, pts

    # farthest part first (smaller z = nearer the camera)
    parts = [("palm", float(np.mean(f[list(_PALM), 2])))]
    parts += [(k, float(np.mean(f[list(_FINGERS[k][1:]), 2]))) for k in range(5)]
    parts.sort(key=lambda p: -p[1])
    z_near = min(d for _, d in parts)
    for name, depth in parts:
        # only parts clearly behind the nearest one are shaded (a flat hand stays one colour)
        shade = DEPTH_SHADE * float(np.clip((depth - z_near) / L0 / DEPTH_SPAN - 0.15, 0.0, 1.0)) if detail else 0.0
        if name == "palm":
            part(palm, shade)
            if len(knuckles) > 1:                 # creases between the knuckles of a fist
                m = np.zeros((H, W), np.uint8)
                down = (xy[0] - xy[9]) / max(float(np.linalg.norm(xy[0] - xy[9])), 1e-6)
                for (c0, _), (c1, _) in zip(knuckles, knuckles[1:]):
                    v = (c0 + c1) / 2 + down * 0.04 * L
                    cv2.line(m, tuple(_P(v)), tuple(_P(v + down * 0.16 * L)), 255,
                             max(1, int(round(stroke * 0.6))), cv2.LINE_AA, shift=4)
                _paint(rgb, alpha, m, ink, line_alpha * 0.7)
            if detail and facing > 0.25:
                _palm_lines(rgb, alpha, xy, heel_t, heel_p, ink, line_alpha * min(1.0, facing) * 0.6, stroke)
            continue
        draw, pts = finger(name)
        part(draw, shade)
        if detail and name > 0:
            _nail(rgb, alpha, P3, name, n_palm, L, ink, line_alpha, stroke)
        # knuckle creases at the middle joints
        crease = np.zeros((H, W), np.uint8)
        for j in (1, 2):
            if j >= len(pts) - 1:
                continue
            a, b = pts[j - 1], pts[j + 1]
            d = b - a
            d = d / max(float(np.linalg.norm(d)), 1e-6)
            nrm = np.array([-d[1], d[0]]) * _RADIUS[name][1] * L * 0.6
            c = pts[j]
            cv2.line(crease, tuple(_P(c - nrm)), tuple(_P(c + nrm)), 255,
                     max(1, int(round(stroke * 0.6))), cv2.LINE_AA, shift=4)
        _paint(rgb, alpha, crease, ink, line_alpha * 0.7)

    if letter in ("J", "Z"):
        _motion_arrow(rgb, alpha, xy, L, letter, mirror, ink, line_alpha, stroke, halo)

    img = np.dstack([rgb, alpha * 255.0]).clip(0, 255).astype(np.uint8)
    return img, (float(-lo[0]), float(-lo[1]))


DEPTH_SHADE = 0.14          # detail: a part well behind the rest is this much of the way to the ink colour
DEPTH_SPAN = 0.5            # ... "well behind": this far (in palm lengths) behind the nearest part


def _bez(a, b, c, n=12):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c


def _palm_lines(rgb, alpha, xy, heel_t, heel_p, ink, a, stroke):
    """Heart, head and life lines (detail, palm toward you): faint curves placed in the palm's own
    quad (index knuckle, pinky knuckle, heel), so they turn and squash with the hand."""
    top_t, top_p = xy[5], xy[17]

    def at(u, v):                                 # u: 0 thumb side .. 1 pinky side, v: 0 knuckles .. 1 heel
        top = top_t + (top_p - top_t) * u
        bot = heel_t + (heel_p - heel_t) * u
        return top + (bot - top) * v

    m = np.zeros(alpha.shape, np.uint8)
    lw = max(1, int(round(stroke * 0.55)))
    for pts in ((at(0.98, 0.24), at(0.6, 0.2), at(0.3, 0.3)),     # heart line
                (at(0.04, 0.36), at(0.45, 0.4), at(0.82, 0.55)),   # head line
                (at(0.06, 0.4), at(0.28, 0.62), at(0.3, 0.96))):   # life line, round the thumb's base
        curve = _bez(*[np.asarray(p, np.float64) for p in pts])
        cv2.polylines(m, [_P(curve)], False, 255, lw, cv2.LINE_AA, shift=4)
    _paint(rgb, alpha, m, ink, a)


def _nail(rgb, alpha, P3, k, n_palm, L, ink, a, stroke):
    """Fingernail on finger ``k`` (1 index .. 4 pinky) where you see the back of its last joint."""
    chain = _FINGERS[k]
    tip, dip = P3[chain[3]], P3[chain[2]]
    d = tip - dip
    across = P3[17] - P3[5]
    nail_n = np.cross(across, d)
    up = P3[9] - P3[0]
    if np.dot(np.cross(across, up), -n_palm) < 0:   # oriented so a straight finger's nail = back of hand
        nail_n = -nail_n
    nn = float(np.linalg.norm(nail_n))
    if nn < 1e-6:
        return
    vis = float(-nail_n[2] / nn)                  # how squarely the nail faces you
    d2 = d[:2]
    n2 = float(np.linalg.norm(d2))
    if vis < 0.3 or n2 < 0.06 * L:
        return
    u = d2 / n2
    r = _RADIUS[k][1] * L
    c = tip[:2] - u * min(0.42 * n2, 0.75 * r)
    ln = min(0.5 * n2, 1.1 * r)
    ang = math.degrees(math.atan2(u[1], u[0]))
    m = np.zeros(alpha.shape, np.uint8)
    cv2.ellipse(m, tuple(_P(c)), (int(ln * SUB), int(r * 0.62 * min(1.0, vis + 0.2) * SUB)), ang, 0, 360, 255,
                max(1, int(round(stroke * 0.6))), cv2.LINE_AA, shift=4)
    _paint(rgb, alpha, m, ink, a * 0.8)


def _motion_arrow(rgb, alpha, xy, L, letter, mirror, ink, a, stroke, halo=None):
    """Dashed path with an arrowhead showing how J / Z are drawn in the air."""
    sx = -1.0 if mirror else 1.0
    if letter == "Z":                       # from the index tip: right, down-left, right
        o = xy[8] + np.array([0.25 * L * sx, -0.15 * L])
        w, h = 0.75 * L * sx, 0.6 * L
        path = [o, o + (w, 0), o + (0, h), o + (w, h)]
    else:                                   # beside the pinky: down, then hook back under
        o = xy[20] + np.array([0.35 * L * sx, 0.05 * L])
        r = 0.28 * L
        path = [o, o + (0, 0.75 * L)]
        c = o + np.array([-r * sx, 0.75 * L])
        path += [c + np.array([r * sx * math.cos(t), r * math.sin(t)])
                 for t in np.linspace(0, math.pi, 14)[1:]]
    dense = []
    for p, q in zip(path, path[1:]):
        n = max(2, int(np.linalg.norm(np.asarray(q) - p) / 3))
        dense += [np.asarray(p) + (np.asarray(q) - p) * i / n for i in range(n)]
    dense.append(np.asarray(path[-1]))
    m = np.zeros(alpha.shape, np.uint8)
    dash, gap, run, on = 0.1 * L, 0.06 * L, 0.0, True
    lw = max(1, int(round(stroke * 1.3)))
    for p, q in zip(dense, dense[1:]):
        seg = float(np.linalg.norm(q - p))
        if on:
            cv2.line(m, tuple(_P(p)), tuple(_P(q)), 255, lw, cv2.LINE_AA, shift=4)
        run += seg
        if run >= (dash if on else gap):
            run, on = 0.0, not on
    end, prev = dense[-1], dense[-4]
    d = (end - prev) / max(float(np.linalg.norm(end - prev)), 1e-6)
    nrm = np.array([-d[1], d[0]])
    head = [end + d * 0.12 * L, end - d * 0.06 * L + nrm * 0.09 * L, end - d * 0.06 * L - nrm * 0.09 * L]
    cv2.fillPoly(m, [_P(head)], 255, cv2.LINE_AA, shift=4)
    if halo is not None:                      # ink edge + light core, like the outline
        k = max(1, int(round(stroke * 0.7)))
        edge = _dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
        _paint(rgb, alpha, edge, ink, a)
        _paint(rgb, alpha, m, halo, a)
    else:
        _paint(rgb, alpha, m, ink, a)
