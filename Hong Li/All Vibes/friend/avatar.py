"""The friend's face and body: simple moving line art, drawn with OpenCV (no image files needed).

The character is a curly-haired person with glasses and a little stubble. It breathes, blinks,
tilts its head, talks while it signs, looks up while it "thinks", and sticks its tongue out when
you get a word right. ``mood_look`` turns the conversation state into one frame of that, and
``draw_avatar`` draws it.

Want your own art? Drop a transparent PNG called ``friend_avatar.png`` next to ``main.py`` and it is
used instead (it just bobs gently - see README).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

import config
from ui import toolkit as ui

CUSTOM_FILE = config.ROOT / "friend_avatar.png"
FIGURE_SCALE = 1.16            # the character is drawn at 1.0 then enlarged to fill the card
MOODS = ("idle", "talk", "think", "listen", "happy")


@dataclass
class Look:
    """One frame of the face: every number is already smoothed/animated."""
    bob: float = 0.0               # body up/down, logical px
    tilt: float = 0.0              # head tilt, degrees (+ = clockwise)
    gaze: tuple = (0.0, 0.0)       # where the eyes look, -1..1 (x right, y down)
    blink: float = 0.0             # 0 open .. 1 shut
    mouth: float = 0.0             # 0 closed .. 1 wide open
    smile: float = 0.3             # -1 frown .. 1 big smile
    brow: float = 0.0              # -1 lowered .. 1 raised
    tongue: float = 0.0            # 0 .. 1 (cheeky)
    lean: float = 0.0              # whole upper body sways sideways, logical px


def _blink(now: float) -> float:
    phase = now % 3.9
    if phase > 0.17:
        return 0.0
    return 1.0 - abs(phase - 0.085) / 0.085


def mood_look(mood: str, now: float, gaze_at=None) -> Look:
    """The face for ``mood`` (one of MOODS) at time ``now``. ``gaze_at`` is an (x, y) in -1..1 the
    eyes follow while talking (the signing hand)."""
    look = Look(bob=2.2 * math.sin(now * 1.7), tilt=2.2 * math.sin(now * 0.8) + 1.0 * math.sin(now * 2.3),
                lean=3.0 * math.sin(now * 0.6), blink=_blink(now), smile=0.35)
    if mood == "talk":
        talk = abs(math.sin(now * 9.0)) * (0.55 + 0.45 * abs(math.sin(now * 2.7)))
        look.mouth, look.smile, look.brow = 0.15 + 0.85 * talk, 0.25, 0.25 + 0.2 * math.sin(now * 3.1)
        look.gaze = gaze_at or (0.5, 0.35)
        look.tilt += 3.0 * math.sin(now * 3.3)
    elif mood == "think":
        look.gaze, look.smile, look.brow, look.tilt = (0.7, -0.85), 0.0, 0.7, 6.0 + look.tilt
        look.mouth = 0.0
    elif mood == "listen":
        look.gaze, look.smile, look.brow = (0.95, 0.1), 0.55, 0.3
    elif mood == "happy":
        look.smile, look.brow, look.tongue = 1.0, 0.7, 0.9
        look.blink = max(look.blink, 0.6)                      # happy squint
        look.tilt = -6.0 + 3.0 * math.sin(now * 5.0)
        look.bob += 3.0 * math.sin(now * 8.0)
    return look


# ----------------------------------------------------------------------------- geometry helpers
def _rot(pts, ang_deg, cx, cy):
    a = math.radians(ang_deg)
    c, s = math.cos(a), math.sin(a)
    return [((x - cx) * c - (y - cy) * s + cx, (x - cx) * s + (y - cy) * c + cy) for x, y in pts]


def _round_rect(cx, cy, w, h, r, n=7):
    """Points of a rounded rectangle centred on (cx, cy)."""
    pts = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        ox, oy = cx + sx * (w / 2 - r), cy + sy * (h / 2 - r)
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((ox + r * math.cos(a), oy + r * math.sin(a)))
    return pts


def _face(a=58.0, b=70.0, n=40):
    """Head outline: a slightly squarish oval with a narrower chin (head centre = 0, 0)."""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** 0.8, c)
        y = b * math.copysign(abs(s) ** 0.9, s)
        if s > 0:
            x *= 1 - 0.24 * s ** 1.5                             # jaw narrows toward the chin
        pts.append((x, y))
    return pts


# (cx, cy, radius) of the curls, in head coordinates
BACK_HAIR = [(-62, -22, 21), (-70, -4, 19), (-66, 18, 16), (-52, -48, 23), (-30, -66, 24), (-5, -74, 24),
             (22, -70, 24), (46, -58, 23), (62, -34, 22), (70, -8, 19), (66, 16, 16), (0, -52, 36)]
FRINGE = [(-44, -50, 15), (-24, -56, 14), (-4, -58, 14), (16, -56, 14), (36, -52, 14), (52, -42, 12),
          (-56, -38, 12)]
CURL_MARKS = [(-30, -70, 10), (6, -76, 9), (40, -64, 9), (-58, -44, 8), (60, -22, 8), (-4, -52, 7)]


class _Pen:
    """Draws in logical px on an OpenCV image (``k`` = pixels per logical px)."""

    def __init__(self, img, k, ink, fill, accent, hair=None):
        self.img, self.k, self.ink, self.fill, self.accent = img, k, ink, fill, accent
        self.hair = hair if hair is not None else fill
        self.curl = tuple(min(255, int(c * 0.55 + 120)) for c in self.hair)       # lighter curl squiggles

    def p(self, pt):
        return (int(round(pt[0] * self.k)), int(round(pt[1] * self.k)))

    def poly(self, pts, *, fill=None, ink=None, width=3.0, closed=True):
        arr = np.array([self.p(q) for q in pts], np.int32)
        if fill is not None:
            cv2.fillPoly(self.img, [arr], fill, cv2.LINE_AA)
        if width > 0:
            cv2.polylines(self.img, [arr], closed, ink if ink is not None else self.ink,
                          max(1, int(round(width * self.k))), cv2.LINE_AA)

    def line(self, a, b, width=3.0, color=None):
        cv2.line(self.img, self.p(a), self.p(b), color or self.ink, max(1, int(round(width * self.k))),
                 cv2.LINE_AA)

    def circle(self, c, r, *, fill=None, width=0.0, color=None):
        if fill is not None:
            cv2.circle(self.img, self.p(c), max(1, int(round(r * self.k))), fill, -1, cv2.LINE_AA)
        if width > 0:
            cv2.circle(self.img, self.p(c), max(1, int(round(r * self.k))), color or self.ink,
                       max(1, int(round(width * self.k))), cv2.LINE_AA)

    def ellipse(self, c, axes, *, fill=None, width=0.0, color=None, start=0, end=360, angle=0):
        ax = (max(1, int(round(axes[0] * self.k))), max(1, int(round(axes[1] * self.k))))
        if fill is not None:
            cv2.ellipse(self.img, self.p(c), ax, angle, start, end, fill, -1, cv2.LINE_AA)
        if width > 0:
            cv2.ellipse(self.img, self.p(c), ax, angle, start, end, color or self.ink,
                        max(1, int(round(width * self.k))), cv2.LINE_AA)

    def curve(self, pts, width=3.0, color=None):
        self.poly(pts, width=width, ink=color, closed=False)


def _blobs(pen: _Pen, circles, tf, ink_w=3.0):
    """A cloud of circles drawn as ONE outlined shape (outline of the union), filled with hair colour."""
    for cx, cy, r in circles:
        pen.circle(tf((cx, cy)), r + ink_w / 2, fill=pen.ink)
    for cx, cy, r in circles:
        pen.circle(tf((cx, cy)), r - ink_w / 2, fill=pen.hair)


def _draw_figure(pen: _Pen, cx: float, top: float, look: Look):
    """The whole character; (cx, top) = centre-top of the area it lives in, logical px."""
    hx, hy = cx + look.lean * 0.5, top + 132 + look.bob
    neck = (cx + look.lean * 0.2, hy + 66)

    def head(pt):                                              # head space -> card space (with tilt)
        x, y = pt
        return _rot([(hx + x, hy + y)], look.tilt, neck[0], neck[1])[0]

    # body: the torso in a tee - no arms. The arms are drawn on top by the signing code (friend.py), from
    # the shoulder joints in body_points(), so they can move freely instead of hanging painted at the sides.
    sh_y = neck[1] + 28 + look.bob * 0.4
    ln = look.lean
    body = [(cx - 104 + ln, 520), (cx - 110 + ln, sh_y + 130), (cx - 118 + ln, sh_y + 52),
            (cx - 128 + ln, sh_y + 18), (cx - 112 + ln, sh_y - 2), (cx - 62 + ln * 0.5, sh_y - 10),
            (cx - 28, neck[1] + 8), (cx + 28, neck[1] + 8), (cx + 62 + ln * 0.5, sh_y - 10),
            (cx + 112 + ln, sh_y - 2), (cx + 128 + ln, sh_y + 18), (cx + 118 + ln, sh_y + 52),
            (cx + 110 + ln, sh_y + 130), (cx + 104 + ln, 520)]
    pen.poly(body, fill=pen.fill, width=3.2)
    pen.curve([(cx - 44, neck[1] + 6), (cx - 24, neck[1] + 34), (cx, neck[1] + 42), (cx + 24, neck[1] + 34),
               (cx + 44, neck[1] + 6)], width=2.6)                      # collar
    # neck
    pen.poly([(neck[0] - 26, hy + 48), (neck[0] - 24, neck[1] + 10), (neck[0] + 24, neck[1] + 10),
              (neck[0] + 26, hy + 48)], fill=pen.fill, width=2.8, closed=False)

    _blobs(pen, BACK_HAIR, head)                                         # hair behind the head
    for ex in (-1, 1):                                                   # ears
        pen.ellipse(head((ex * 58, 8)), (9, 15), fill=pen.fill, width=2.6, angle=int(look.tilt))
    pen.poly([head(q) for q in _face()], fill=pen.fill, width=3.2)       # face
    _blobs(pen, FRINGE, head, ink_w=2.8)                                 # fringe over the forehead
    for cx0, cy0, r in CURL_MARKS:                                       # a few curl squiggles
        pen.ellipse(head((cx0, cy0)), (r, r * 0.8), width=1.8, start=200, end=470, angle=int(look.tilt),
                    color=pen.curl)

    # eyes + glasses
    gx, gy = look.gaze
    for ex in (-1, 1):
        ecx, ecy = ex * 30, -6
        lens = _round_rect(ecx, ecy, 50, 38, 10)
        pen.poly([head(q) for q in lens], width=3.6)
        eye = head((ecx + gx * 7, ecy + gy * 5))
        if look.blink > 0.75:
            pen.line(head((ecx - 8 + gx * 7, ecy + gy * 5)), head((ecx + 8 + gx * 7, ecy + gy * 5)), 2.6)
        elif look.blink > 0.3:                                           # happy / half-closed squint
            pen.ellipse(eye, (8, 5), width=2.6, start=180, end=360, angle=int(look.tilt))
        else:
            pen.circle(eye, 4.6, fill=pen.ink)
        brow_y = ecy - 29 - look.brow * 9
        tilt = -ex * look.brow * 3
        pen.line(head((ecx - 20, brow_y + tilt * 0.4)), head((ecx + 20, brow_y - tilt * 0.4 - ex * 1.5)), 4.2)
    pen.line(head((-5, -8)), head((5, -8)), 3.0)                         # glasses bridge
    for ex in (-1, 1):                                                   # temples toward the ears
        pen.line(head((ex * 55, -10)), head((ex * 59, -4)), 2.6)

    # nose, moustache, stubble, mouth
    pen.curve([head(q) for q in ((-3, 6), (-7, 24), (0, 28), (7, 24))], width=2.4)
    sm = look.smile
    my = 44 + (1 - look.mouth) * 0
    pen.curve([head(q) for q in ((-24, my - 8 + 2 * sm), (-12, my - 14), (0, my - 10), (12, my - 14),
                                 (24, my - 8 + 2 * sm))], width=3.4)       # moustache
    if look.mouth > 0.08:
        pen.ellipse(head((0, my + 4 + 3 * look.mouth)), (13 + 3 * look.mouth, 3 + 10 * look.mouth),
                    fill=pen.ink, angle=int(look.tilt))
        if look.mouth > 0.45:                                            # tongue inside a wide mouth
            pen.ellipse(head((0, my + 8 + 8 * look.mouth)), (8, 4), fill=pen.accent, angle=int(look.tilt))
    else:
        pen.curve([head(q) for q in ((-16, my + 3 - 2 * sm), (-8, my + 7 + 5 * sm), (0, my + 8 + 6 * sm),
                                     (8, my + 7 + 5 * sm), (16, my + 3 - 2 * sm))], width=3.0)
        if look.tongue > 0.1:                                            # cheeky tongue out
            tp = head((2, my + 10 + 5 * look.tongue))
            pen.ellipse(tp, (9, 4 + 7 * look.tongue), fill=pen.accent, width=2.2, start=0, end=180,
                        angle=int(look.tilt))
            pen.line(head((2, my + 9)), head((2, my + 9 + 6 * look.tongue)), 1.6)
    for dx, dy in ((-26, 58), (-15, 63), (-4, 66), (8, 65), (19, 61), (27, 54), (-33, 48), (34, 46), (0, 72),
                   (-20, 70), (14, 71)):                                 # stubble dots
        pen.circle(head((dx, dy)), 1.3, fill=pen.ink)


_custom_cache: dict = {}


def load_custom():
    """The optional ``friend_avatar.png`` (RGBA) or None."""
    try:
        key = (str(CUSTOM_FILE), CUSTOM_FILE.stat().st_mtime)
    except OSError:
        return None
    if key not in _custom_cache:
        img = cv2.imread(str(CUSTOM_FILE), cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        _custom_cache.clear()
        _custom_cache[key] = img if (img is not None and img.ndim == 3 and img.shape[2] == 4) else None
    return _custom_cache[key]


def _rounded_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


def body_points(scale: float = FIGURE_SCALE, top: float = 0.0) -> dict:
    """Where things are on the drawn figure, as (x from the card's centre, y from the card's top) in
    logical px, for a figure drawn with the same ``scale`` / ``top`` (no lean, bob or tilt).
    x > 0 is the viewer's right: the friend signs like a mirror, so its signing hand is on that side."""
    hy = top + 132                      # head centre
    sh = hy + 94                        # shoulder line
    pts = {
        "forehead": (6, hy - 42), "temple": (44, hy - 30), "salute": (60, hy - 14), "eyes": (0, hy - 4), "eye": (30, hy - 2), "ear": (60, hy + 8),
        "cheek": (36, hy + 24), "mouth": (0, hy + 48), "mouth_side": (18, hy + 46), "chin": (0, hy + 68),
        "spell": (118, hy + 50),        # beside the chin, in front of the shoulder: fingerspelling
        "point": (58, sh - 6),          # a finger aimed at you (YOU), chest high
        "chest": (8, sh + 40), "cross": (-44, sh + 40), "space": (70, sh + 46), "base": (-6, sh + 118),
        "pair": (34, sh + 96),          # two hands that meet in front of the chest
        "front": (74, sh + 110),        # two hands held apart in front of the body (WANT, PLAY, WHAT)
        "shoulder": (106, sh + 20),     # the shoulder joint the arm turns about
        "waist": (104, sh + 190),       # an arm hanging down has its elbow here
    }
    return {k: (dx * scale, fy * scale) for k, (dx, fy) in pts.items()}


def draw_avatar(canvas: np.ndarray, rect, look: Look, *, ink, fill, accent, radius=22, custom=None,
                scale: float = FIGURE_SCALE, top: float = 0.0) -> None:
    """Draw the friend inside ``rect`` (logical px, x y w h) of ``canvas`` (BGR, HiDPI-aware via ui.px).
    ``ink`` / ``fill`` / ``accent`` are colours in any ui_toolkit format. Nothing is drawn outside the
    card's rounded corners. ``scale`` / ``top`` size and place the drawn character (see body_points)."""
    x, y, w, h = rect
    X, Y, Wp, Hp = ui.px(x), ui.px(y), ui.px(w), ui.px(h)
    k = Wp / float(w)
    roi = canvas[Y:Y + Hp, X:X + Wp].copy()
    ink_c, fill_c, acc_c = ui.parse_color(ink), ui.parse_color(fill), ui.parse_color(accent)
    if custom is not None:
        ch = int(Hp * 0.96)
        cw = int(custom.shape[1] * ch / custom.shape[0])
        sprite = cv2.resize(custom, (cw, ch), interpolation=cv2.INTER_AREA)
        sx = (Wp - cw) // 2 + int(look.lean * k)
        sy = Hp - ch + int(look.bob * k)
        sub = sprite[max(0, -sy):, :]
        y0 = max(0, sy)
        hh = min(sub.shape[0], Hp - y0)
        x0, x1 = max(0, sx), min(Wp, sx + cw)
        if hh > 0 and x1 > x0:
            a = sub[:hh, x0 - sx:x1 - sx, 3:4].astype(np.float32) / 255.0
            dst = roi[y0:y0 + hh, x0:x1].astype(np.float32)
            roi[y0:y0 + hh, x0:x1] = (dst * (1 - a) + sub[:hh, x0 - sx:x1 - sx, :3] * a).astype(np.uint8)
    else:
        pen = _Pen(roi, k * scale, ink_c, fill_c, acc_c, hair=(52, 36, 34))
        _draw_figure(pen, w / 2 / scale, top, look)
    mask = _rounded_mask(Wp, Hp, max(1, int(radius * k)))[..., None].astype(np.float32) / 255.0
    base = canvas[Y:Y + Hp, X:X + Wp].astype(np.float32)
    canvas[Y:Y + Hp, X:X + Wp] = (base * (1 - mask) + roi.astype(np.float32) * mask).astype(np.uint8)
