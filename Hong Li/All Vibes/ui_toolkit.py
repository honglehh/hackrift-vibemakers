"""ui_toolkit.py - a self-contained UI creation tool & visual layout editor for OpenCV.

Everything renders onto ordinary OpenCV BGR ``numpy`` canvases, so it can be
layered straight on top of a live webcam frame. Only ``numpy`` and ``cv2`` are
required; nothing in here knows about ASL, so the module can be reused in any
OpenCV project.

    python ui_toolkit.py          # interactive sandbox / standalone layout editor

Sections (search for the headers):

    SECTION 1: COLORS, THEMES & GRADIENTS        parse_color, THEMES, gradients
    SECTION 2: VERSATILE SHAPE PRIMITIVES        draw_shape, rings, progress bars, text
    SECTION 3: VISUAL EFFECTS ENGINE             Effects, shadow / glow / pulse / flash
    SECTION 4: INTERACTIVE BUTTONS & HUD WIDGETS UIManager, UIButton, UILabel, ...
    SECTION 5: MOVABLE & RESIZABLE PLAYER AREAS  UIArea, Layout, LayoutEditor, grids
    SECTION 6: DEVELOPER COOKBOOK & EXAMPLES     recipes + the __main__ sandbox

Coordinates are LOGICAL pixels with (0, 0) at the top-left (the default design
canvas is 1280 x 720). A "rect" is the tuple ``(x, y, w, h)``.

HiDPI / crisp rendering: call ``enable_hidpi()`` once at start-up. On a 150 %
Windows display it sets the render scale to 1.5, so every draw_* function and
widget renders at the screen's real pixel density (no blurry OS stretching),
while your code keeps using the same logical coordinates. Allocate the canvas
with ``new_canvas(1280, 720)``. Text uses TrueType fonts (Segoe UI / Arial /
DejaVu via Pillow) when available, falling back to OpenCV's Hershey fonts.
The low-level helpers ``shape_mask``, ``composite``, ``apply_*`` and
``paint_mask`` work in raw canvas pixels.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

Rect = tuple  # (x, y, w, h)

# ---- render scale (HiDPI) ------------------------------------------------------
_SCALE = 1.0


def set_render_scale(scale: float) -> None:
    """Logical -> canvas pixel factor used by every draw_* function and widget."""
    global _SCALE
    _SCALE = max(0.25, float(scale))
    _TEXT_CACHE.clear()


def render_scale() -> float:
    return _SCALE


def px(v: float) -> int:
    """Logical length -> canvas pixels."""
    return int(round(v * _SCALE))


def new_canvas(w: int, h: int) -> np.ndarray:
    """Blank BGR canvas for a logical size (pixel size = logical x render scale)."""
    return np.zeros((px(h), px(w), 3), np.uint8)


def logical_size(canvas: np.ndarray) -> tuple:
    h, w = canvas.shape[:2]
    return int(round(w / _SCALE)), int(round(h / _SCALE))


def enable_hidpi(logical=(1280, 720), fit=0.92) -> float:
    """Opt out of OS bitmap stretching and render at the display's real density.

    Windows: marks the process DPI-aware and uses (system DPI / 96) as the render
    scale, capped so the logical canvas still fits on the screen. Other OSes keep
    1.0. Call before creating any window. Returns the scale in use."""
    scale = 1.0
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)        # per-monitor aware
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
        user32 = ctypes.windll.user32
        dpi = user32.GetDpiForSystem() if hasattr(user32, "GetDpiForSystem") else 96
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        scale = dpi / 96.0
        scale = min(scale, fit * sw / logical[0], fit * sh / logical[1])
        scale = max(1.0, round(scale * 4) / 4)                    # 1.0, 1.25, 1.5, ...
    except (AttributeError, OSError, ImportError):
        scale = 1.0
    set_render_scale(scale)
    return scale


# =============================================================================
# === SECTION 1: COLORS, THEMES & GRADIENTS ===
# =============================================================================
#
# OpenCV stores pixels as B, G, R - the opposite of almost every colour picker.
# To make channel mix-ups impossible, every colour in this module goes through
# ``parse_color`` which ALWAYS returns an OpenCV-ready (B, G, R) tuple:
#
#     parse_color("#00F5D4")        hex (#RGB, #RRGGBB, #RRGGBBAA - alpha ignored)
#     parse_color((0, 245, 212))    plain tuple/list  = RGB (like a colour picker)
#     parse_color(RGB(0, 245, 212)) explicit RGB
#     parse_color(BGR(212, 245, 0)) explicit BGR (e.g. a value copied from cv2 code)
#     parse_color("cyan")           a few named colours (NAMED_COLORS)
#
# All of these give (212, 245, 0).


class RGB(tuple):
    """Explicitly-RGB colour: ``RGB(255, 0, 0)`` is red."""

    def __new__(cls, r: int, g: int, b: int):
        return super().__new__(cls, (int(r), int(g), int(b)))


class BGR(tuple):
    """Explicitly-BGR colour (OpenCV order): ``BGR(0, 0, 255)`` is red."""

    def __new__(cls, b: int, g: int, r: int):
        return super().__new__(cls, (int(b), int(g), int(r)))


NAMED_COLORS = {
    "white": "#FFFFFF", "black": "#000000", "red": "#FF3B4E", "green": "#3DDC84",
    "blue": "#3A86FF", "cyan": "#00F5D4", "magenta": "#F15BB5", "yellow": "#FEE440",
    "orange": "#FF9F1C", "gray": "#8D99AE", "grey": "#8D99AE",
}


def parse_color(color) -> tuple | None:
    """Return an OpenCV (B, G, R) int tuple for any supported colour format.

    ``None`` passes through (meaning "don't draw"). Raises ValueError for junk.
    """
    if color is None:
        return None
    if isinstance(color, BGR):
        return tuple(int(c) for c in color)
    if isinstance(color, RGB):
        r, g, b = color
        return (b, g, r)
    if isinstance(color, str):
        s = NAMED_COLORS.get(color.strip().lower(), color).strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) not in (6, 8):
            raise ValueError(f"bad hex colour: {color!r}")
        r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)
    if isinstance(color, (tuple, list, np.ndarray)) and len(color) in (3, 4):
        r, g, b = (int(np.clip(c, 0, 255)) for c in list(color)[:3])
        return (b, g, r)
    raise ValueError(f"unsupported colour: {color!r}")


def mix(c1, c2, t: float) -> tuple:
    """Blend two colours (any format) -> BGR. t=0 gives c1, t=1 gives c2."""
    a, b = np.array(parse_color(c1), float), np.array(parse_color(c2), float)
    return BGR(*(int(v) for v in (a + (b - a) * float(np.clip(t, 0, 1)))))   # tagged BGR


@dataclass(frozen=True)
class Theme:
    """A named palette. Widgets read their default colours from a Theme;
    any widget can still override a single colour (per-widget overrides)."""
    name: str
    bg: str          # window background
    bg2: str         # second background stop (gradients)
    panel: str       # panels / cards
    panel_hi: str    # hovered panels
    accent: str      # primary highlight (active letter, buttons)
    accent2: str     # secondary highlight
    text: str
    muted: str
    good: str
    bad: str
    warn: str
    shadow: str = "#000000"
    ink: str = "#000000"       # outlines, hard "sticker" shadows, dark pills
    light: bool = False        # light background: no black text shadows, sticker buttons
    confetti: tuple = ()       # extra colours for the background decorations

    @property
    def on_ink(self) -> str:
        """Text colour that reads on an ``ink`` pill."""
        return "#FFF8E7" if self.light else self.text


CYBER_DARK = Theme("CYBER_DARK", "#0B0F1A", "#141B2D", "#1A2235", "#25304A",
                   "#00F5D4", "#9B5DE5", "#E8ECF5", "#8C96AC", "#3DDC84", "#FF3B4E", "#FEC43C")
NEON_ARCADE = Theme("NEON_ARCADE", "#120024", "#2B0045", "#22093D", "#35105E",
                    "#F15BB5", "#00BBF9", "#FFF7FF", "#B79CCF", "#00F5A0", "#FF2E63", "#FEE440")
CLEAN_SLATE = Theme("CLEAN_SLATE", "#E9EDF3", "#CBD5E1", "#FFFFFF", "#F1F5F9",
                    "#2563EB", "#7C3AED", "#0F172A", "#64748B", "#16A34A", "#DC2626", "#D97706",
                    shadow="#334155")
# Bright, illustrated look: sunflower background, royal-blue headings, flat
# colour "sticker" buttons with navy outlines and hard offset shadows.
FESTIVAL = Theme("FESTIVAL", "#F6CB3F", "#FBE27F", "#FFF8E7", "#FFEDB8",
                 "#2D4EB5", "#E64D8D", "#1E2A5A", "#5E6489", "#2E9F5E", "#E2453B", "#EE8320",
                 shadow="#1E2A5A", ink="#1E2A5A", light=True,
                 confetti=("#2D4EB5", "#E64D8D", "#2E9F5E", "#E2453B", "#7B52C1", "#7FA7EE",
                           "#FFFFFF"))
THEMES = {t.name: t for t in (FESTIVAL, CYBER_DARK, NEON_ARCADE, CLEAN_SLATE)}
DEFAULT_THEME = "FESTIVAL"


def luminance(color) -> float:
    """Perceived brightness 0..1 of a colour."""
    b, g, r = parse_color(color)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def contrast_text(fill, theme=None) -> str:
    """Navy-ish or white text, whichever reads better on ``fill``."""
    dark = theme.ink if theme is not None and theme.light else "#10131C"
    return dark if luminance(fill) > 0.62 else "#FFFFFF"


def get_theme(name_or_theme=DEFAULT_THEME) -> Theme:
    if isinstance(name_or_theme, Theme):
        return name_or_theme
    return THEMES[str(name_or_theme).upper()]


def create_linear_gradient(w: int, h: int, color_start, color_end,
                           direction="horizontal") -> np.ndarray:
    """(h, w, 3) uint8 BGR image fading color_start -> color_end.

    direction: "horizontal" (left->right), "vertical" (top->bottom),
    "diagonal" (top-left->bottom-right) or an angle in degrees (0 = left->right,
    90 = top->bottom). Pure NumPy broadcasting - no Python loops.
    """
    w, h = max(1, int(w)), max(1, int(h))
    angle = {"horizontal": 0.0, "vertical": 90.0, "diagonal": 45.0}.get(direction, direction)
    a = math.radians(float(angle))
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    t = xs * math.cos(a) + ys * math.sin(a)
    t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
    c0 = np.array(parse_color(color_start), np.float32)
    c1 = np.array(parse_color(color_end), np.float32)
    return (c0 + (c1 - c0) * t[..., None]).astype(np.uint8)


@lru_cache(maxsize=128)
def _gradient_cached(w, h, color_start, color_end, direction="horizontal") -> np.ndarray:
    """Read-only cached create_linear_gradient (colours must be hashable)."""
    g = create_linear_gradient(w, h, color_start, color_end, direction)
    g.setflags(write=False)
    return g


def create_radial_gradient(w: int, h: int, inner_color, outer_color,
                           center=None, radius=None) -> np.ndarray:
    """(h, w, 3) uint8 BGR image: inner_color at the centre fading to outer_color."""
    w, h = max(1, int(w)), max(1, int(h))
    cx, cy = center if center is not None else (w / 2.0, h / 2.0)
    radius = radius or math.hypot(max(cx, w - cx), max(cy, h - cy))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip(np.hypot(xx - cx, yy - cy) / float(radius), 0.0, 1.0)
    c0 = np.array(parse_color(inner_color), np.float32)
    c1 = np.array(parse_color(outer_color), np.float32)
    return (c0 + (c1 - c0) * t[..., None]).astype(np.uint8)


# =============================================================================
# === SECTION 2: VERSATILE SHAPE PRIMITIVES ===
# =============================================================================
#
# Every shape is first rendered as an anti-aliased float mask (0..1) in its own
# small box, then "painted" onto the canvas. Masks are cached, so drawing the
# same button every frame costs almost nothing. Supported shapes:
#
#   'rect'          sharp corners
#   'rounded_rect'  border_radius=...
#   'pill'          capsule (radius = min(w, h) // 2)
#   'circle'        circle / ellipse filling the box
#   'polygon'       regular polygon: sides=6 hexagon, sides=8 octagon,
#                   'diamond' (= sides 4), or points=[(fx, fy), ...] as
#                   fractions 0..1 of the box for custom badges / arrows
#   'diamond'       shortcut for a 4-sided polygon
#
# Plus dedicated helpers: draw_radial_ring (arc gauges, e.g. the sign-hold
# timer), draw_progress_bar (smooth/segmented, horizontal/vertical), text.

SHAPES = ("rect", "rounded_rect", "pill", "circle", "polygon", "diamond")


def _shape_points(w, h, sides, rotation, points):
    if points:
        return np.array([(fx * (w - 1), fy * (h - 1)) for fx, fy in points], np.float32)
    cx, cy, r = (w - 1) / 2.0, (h - 1) / 2.0, (min(w, h) - 1) / 2.0
    start = math.radians(rotation) - math.pi / 2
    sx, sy = (w - 1) / max(min(w, h) - 1, 1), (h - 1) / max(min(w, h) - 1, 1)
    return np.array([(cx + r * sx * math.cos(start + 2 * math.pi * i / sides),
                      cy + r * sy * math.sin(start + 2 * math.pi * i / sides))
                     for i in range(sides)], np.float32)


@lru_cache(maxsize=1024)
def _cached_mask(shape, w, h, border_radius, sides, rotation, points, outline):
    w, h = max(1, int(w)), max(1, int(h))
    if outline and outline > 0:
        outer = _cached_mask(shape, w, h, border_radius, sides, rotation, points, 0)
        t = int(outline)
        if w - 2 * t <= 0 or h - 2 * t <= 0:
            return outer
        inner = _cached_mask(shape, w - 2 * t, h - 2 * t, max(0, border_radius - t),
                             sides, rotation, points, 0)
        m = outer.copy()
        m[t:t + inner.shape[0], t:t + inner.shape[1]] -= inner
        m = np.clip(m, 0, 1)
        m.setflags(write=False)
        return m

    S = 4 if min(w, h) < 64 else 2          # supersample small shapes for smooth edges
    W, H = w * S, h * S
    m = np.zeros((H, W), np.uint8)
    if shape == "rect":
        m[:] = 255
    elif shape in ("rounded_rect", "pill"):
        r = min(W, H) // 2 if shape == "pill" else min(int(border_radius) * S, W // 2, H // 2)
        if r <= 0:
            m[:] = 255
        else:
            cv2.rectangle(m, (r, 0), (W - 1 - r, H - 1), 255, -1)
            cv2.rectangle(m, (0, r), (W - 1, H - 1 - r), 255, -1)
            for cx, cy in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
                cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    elif shape == "circle":
        cv2.ellipse(m, (((W - 1) / 2, (H - 1) / 2), (W - 1, H - 1), 0.0), 255, -1, cv2.LINE_AA)
    elif shape in ("polygon", "diamond"):
        n = 4 if shape == "diamond" else int(sides)
        pts = _shape_points(W, H, n, rotation, points)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    else:
        raise ValueError(f"unknown shape {shape!r}; use one of {SHAPES}")
    if S > 1:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    out = m.astype(np.float32) / 255.0
    out.setflags(write=False)
    return out


def shape_mask(shape: str, w: int, h: int, *, border_radius=12, sides=6, rotation=0.0,
               points=None, outline=0) -> np.ndarray:
    """Anti-aliased (h, w) float32 mask in 0..1 for a shape. outline>0 = ring of that width.

    The returned array is cached and read-only; ``.copy()`` it before editing.
    """
    pts = tuple(tuple(map(float, p)) for p in points) if points else None
    return _cached_mask(shape, int(w), int(h), int(border_radius), int(sides),
                        float(rotation), pts, int(outline))


_CORE_CACHE: dict = {}


def _find_core(m: np.ndarray):
    """For a (cached) mask, the largest centred rectangle that is entirely opaque
    ("full") or entirely transparent ("empty"): (kind, r0, r1, c0, c1) inclusive."""
    h, w = m.shape
    if h < 24 or w < 24:
        return None
    rc = h // 2
    for kind, test in (("full", m[rc] >= 0.999), ("empty", m[rc] <= 0.001)):
        if not test[w // 2]:
            continue
        c0 = w // 2 - int(np.argmin(test[w // 2::-1])) + 1 if not test[0] else 0
        c1 = w // 2 + int(np.argmin(test[w // 2:])) - 1 if not test[-1] else w - 1
        if c1 - c0 + 1 < w // 2:
            continue
        band = m[:, c0:c1 + 1]
        rows = (band >= 0.999).all(1) if kind == "full" else (band <= 0.001).all(1)
        if not rows[rc]:
            continue
        r0 = rc - int(np.argmin(rows[rc::-1])) + 1 if not rows[0] else 0
        r1 = rc + int(np.argmin(rows[rc:])) - 1 if not rows[-1] else h - 1
        if (r1 - r0 + 1) * (c1 - c0 + 1) >= 0.35 * h * w:
            return (kind, r0, r1, c0, c1)
    return None


def _prep_mask(alpha):
    """Per cached (read-only) mask: its core + pre-split blend bands, each with a
    contiguous alpha and its complement, so per-frame blending allocates nothing."""
    hit = _CORE_CACHE.get(id(alpha))
    if hit is not None and hit[0] is alpha:
        return hit[1]
    if len(_CORE_CACHE) > 4096:
        _CORE_CACHE.clear()
    h, w = alpha.shape
    core = _find_core(alpha)
    rects = [(0, h, 0, w)] if core is None else [
        (0, core[1], 0, w), (core[2] + 1, h, 0, w),
        (core[1], core[2] + 1, 0, core[3]), (core[1], core[2] + 1, core[4] + 1, w)]
    bands = []
    for ra, rb, ca, cb in rects:
        if rb > ra and cb > ca:
            a = np.ascontiguousarray(alpha[ra:rb, ca:cb], dtype=np.float32)
            if a.any():
                bands.append((ra, ca, a, 1.0 - a))
    info = (core, bands)
    _CORE_CACHE[id(alpha)] = (alpha, info)
    return info


def composite(canvas: np.ndarray, x: int, y: int, layer, alpha: np.ndarray,
              opacity: float = 1.0) -> None:
    """Alpha-blend ``layer`` (BGR image or colour) onto canvas at (x, y) using a
    0..1 mask. Clips to the canvas; works only on the touched ROI.

    Speed-up for cached (read-only) masks such as shape_mask(): the solid core of
    a shape is copied instead of blended, the empty core of a ring is skipped, and
    the edge bands are blended with pre-computed weights. ``opacity`` scales the
    whole mask (use it instead of ``mask * k`` to keep that fast path)."""
    if opacity <= 0:
        return
    x, y = int(x), int(y)
    if alpha.flags.writeable or alpha.ndim != 2:
        _blend(canvas, x, y, layer, alpha if opacity >= 1 else alpha * opacity)
        return
    core, bands = _prep_mask(alpha)
    img = isinstance(layer, np.ndarray)
    H, W = canvas.shape[:2]
    color = None if img else parse_color(layer)
    for ra, ca, a, inv in bands:
        bh, bw = a.shape
        X, Y = x + ca, y + ra
        sub = layer[ra:ra + bh, ca:ca + bw] if img else layer
        if opacity >= 1 and X >= 0 and Y >= 0 and X + bw <= W and Y + bh <= H:
            roi = canvas[Y:Y + bh, X:X + bw]               # fully inside: no copies
            if img:
                src = sub if sub.flags.c_contiguous else np.ascontiguousarray(sub)
            else:
                src = np.empty((bh, bw, 3), np.uint8)
                src[:] = color
            cv2.blendLinear(src, roi, a, inv, dst=roi)
        else:
            _blend(canvas, X, Y, sub, a if opacity >= 1 else a * opacity)
    if core is not None and core[0] == "full":
        _, r0, r1, c0, c1 = core
        X0, Y0 = max(x + c0, 0), max(y + r0, 0)
        X1, Y1 = min(x + c1 + 1, W), min(y + r1 + 1, H)
        if X0 < X1 and Y0 < Y1:
            roi = canvas[Y0:Y1, X0:X1]
            if img:
                src = layer[Y0 - y:Y1 - y, X0 - x:X1 - x]
            else:
                src = np.empty_like(roi)
                src[:] = color
            if opacity >= 1:
                roi[:] = src
            else:
                cv2.addWeighted(np.ascontiguousarray(src), float(opacity),
                                np.ascontiguousarray(roi), 1.0 - float(opacity), 0.0, dst=roi)


def _blend(canvas: np.ndarray, x: int, y: int, layer, alpha: np.ndarray) -> None:
    """Generic clipped alpha blend (any mask)."""
    h, w = alpha.shape[:2]
    H, W = canvas.shape[:2]
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    if not a.any():
        return
    roi = canvas[y0:y1, x0:x1]
    if isinstance(layer, np.ndarray):
        src = np.ascontiguousarray(layer[y0 - y:y1 - y, x0 - x:x1 - x], dtype=np.uint8)
    else:
        src = np.empty_like(roi)
        src[:] = parse_color(layer)
    a = np.ascontiguousarray(a, dtype=np.float32)
    # cv2.blendLinear = src*a + roi*(1-a), multithreaded and ~6x faster than numpy floats.
    roi[:] = cv2.blendLinear(src, np.ascontiguousarray(roi), a, 1.0 - a)


def _fit_fill(fill, w, h):
    """Colour stays a colour; an image is resized to (w, h) if needed."""
    if isinstance(fill, np.ndarray):
        return fill if fill.shape[:2] == (h, w) else cv2.resize(fill, (w, h))
    return fill


def draw_shape(canvas, shape, rect, fill=None, outline=None, outline_width=2, *,
               border_radius=12, sides=6, rotation=0.0, points=None, effects=None,
               t=None, glow_on_outline=False) -> Rect:
    """Draw a filled and/or outlined shape with optional effects.

    fill     colour (any parse_color format) or a BGR image (e.g. a gradient,
             a camera frame - resized to fit; pass one already at ``px`` size
             for full sharpness)
    outline  colour of the border, or None
    effects  an ``Effects`` (SECTION 3) - shadow, glow, translucency, pulse, flash
    t        time in seconds (for pulsing); defaults to time.perf_counter()
    glow_on_outline  halo around the border ring only (fill=None "selection" frames)

        draw_shape(frame, "pill", (40, 40, 200, 48), fill="#00F5D4",
                   effects=Effects(glow_color="#00F5D4", shadow_alpha=.5, shadow_blur=8))
    """
    x0, y0 = px(rect[0]), px(rect[1])
    w, h = px(rect[0] + rect[2]) - x0, px(rect[1] + rect[3]) - y0
    if w <= 0 or h <= 0:
        return tuple(rect)
    br = px(border_radius)
    kw = dict(border_radius=br, sides=sides, rotation=rotation, points=points)
    mask = shape_mask(shape, w, h, **kw)
    omask = shape_mask(shape, w, h, outline=max(1, px(outline_width)), **kw) if outline else None
    key = (shape, w, h, br, sides, rotation, str(points), "o" if glow_on_outline else "")
    paint_mask(canvas, x0, y0, mask, _fit_fill(fill, w, h), effects=_scale_fx(effects), t=t,
               outline_mask=omask, outline_color=outline, cache_key=key,
               glow_mask=omask if glow_on_outline and omask is not None else None)
    return tuple(rect)


@lru_cache(maxsize=8)
def festival_background(w: int, h: int, theme="FESTIVAL", bunting=True, confetti=1.0,
                        seed=7) -> np.ndarray:
    """Background (canvas pixels w x h) in the illustrated style: a warm radial
    gradient, bunting flags strung across the top corners and scattered confetti
    (dots, sparkles, squiggles). Cached - treat the result as read-only."""
    th = get_theme(theme)
    img = create_radial_gradient(w, h, th.bg2, th.bg, center=(w * 0.5, h * 0.32))
    S = w / 1280.0                                   # logical 1280-wide units -> pixels
    rng = np.random.default_rng(seed)
    cols = [parse_color(c) for c in (th.confetti or (th.accent, th.accent2, th.good, th.bad))]
    ink = parse_color(th.ink)
    sh = 4                                            # 4-bit sub-pixel coordinates

    def P(pts):
        return (np.asarray(pts, np.float64) * 16).round().astype(np.int32)

    over = img.copy()
    # big, soft paper blobs for texture
    for _ in range(6):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(120, 260) * S
        cv2.circle(over, (int(cx), int(cy)), int(r), parse_color(mix(th.bg, "#FFFFFF", 0.25)),
                   -1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)

    # confetti: dots, 4-point sparkles and little squiggles, kept sparse
    n = int(46 * confetti)
    for i in range(n):
        x, y = rng.uniform(0, w), rng.uniform(70 * S if bunting else 0, h)
        c = cols[int(rng.integers(len(cols)))]
        kind = rng.integers(3)
        a = rng.uniform(0.6, 0.9)
        layer = img.copy()
        if kind == 0:
            cv2.circle(layer, (int(x), int(y)), max(2, int(rng.uniform(3, 6) * S)), c, -1, cv2.LINE_AA)
        elif kind == 1:
            r = rng.uniform(5, 9) * S
            pts = [(x, y - r), (x + r * .22, y - r * .22), (x + r, y), (x + r * .22, y + r * .22),
                   (x, y + r), (x - r * .22, y + r * .22), (x - r, y), (x - r * .22, y - r * .22)]
            cv2.fillPoly(layer, [P(pts)], c, cv2.LINE_AA, shift=sh)
        else:
            r = rng.uniform(8, 13) * S
            t = np.linspace(0, 2 * np.pi, 24)
            ang = rng.uniform(0, np.pi)
            xs, ys = np.linspace(-r, r, 24), np.sin(t) * r * 0.25
            pts = np.stack([x + xs * np.cos(ang) - ys * np.sin(ang),
                            y + xs * np.sin(ang) + ys * np.cos(ang)], 1)
            cv2.polylines(layer, [P(pts)], False, c, max(2, int(2.2 * S)), cv2.LINE_AA, shift=sh)
        img = cv2.addWeighted(layer, a, img, 1 - a, 0)

    if bunting:
        def string(x0, y0, x1, y1, sag, flip):
            t = np.linspace(0, 1, 120)
            xs = x0 + (x1 - x0) * t
            ys = y0 + (y1 - y0) * t + sag * 4 * t * (1 - t)
            cv2.polylines(img, [P(np.stack([xs, ys], 1))], False, ink, max(1, int(2 * S)),
                          cv2.LINE_AA, shift=sh)
            length = abs(x1 - x0)
            k = int(length / (44 * S))
            for j in range(k):
                tt = (j + 0.5) / k
                fx = x0 + (x1 - x0) * tt
                fy = y0 + (y1 - y0) * tt + sag * 4 * tt * (1 - tt)
                fw, fh = 30 * S, 40 * S
                c = cols[(j + (3 if flip else 0)) % len(cols)]
                if c == parse_color("#FFFFFF"):
                    c = parse_color(th.panel)
                tri = [(fx - fw / 2, fy), (fx + fw / 2, fy), (fx, fy + fh)]
                cv2.fillPoly(img, [P(tri)], c, cv2.LINE_AA, shift=sh)
                cv2.polylines(img, [P(tri)], True, ink, max(1, int(1.6 * S)), cv2.LINE_AA, shift=sh)
        string(-20 * S, 8 * S, w * 0.34, -6 * S, 46 * S, False)
        string(w * 0.66, -6 * S, w + 20 * S, 8 * S, 46 * S, True)
    img.setflags(write=False)
    return img


def sticker_fx(theme, depth=5, alpha=1.0) -> "Effects":
    """Flat illustrated look: a hard, unblurred offset shadow in the theme's ink."""
    return Effects(shadow_offset=(0, depth), shadow_blur=1, shadow_alpha=alpha,
                   shadow_color=theme.ink)


def draw_sticker(canvas, rect, fill, theme, *, shape="rounded_rect", border_radius=16,
                 depth=5, outline_width=2.5, alpha=1.0, outline=None, t=None) -> Rect:
    """A card / panel in the theme's sticker style (ink outline + hard shadow)."""
    th = get_theme(theme)
    fx = sticker_fx(th, depth, 0.9 * alpha).with_(alpha=alpha) if depth else Effects(alpha=alpha)
    return draw_shape(canvas, shape, rect, fill, outline=outline or th.ink,
                      outline_width=outline_width, border_radius=border_radius, effects=fx, t=t)


def draw_radial_ring(canvas, center, radius, thickness, progress, color, track_color=None, *,
                     start_angle=-90.0, effects=None, t=None) -> None:
    """Circular gauge: a full track ring plus an arc covering ``progress`` (0..1).

    Used for the 0.7 s sign-hold timer:
        draw_radial_ring(frame, (100, 100), 60, 10, hold / 0.7, "#3DDC84", "#25304A")
    """
    cx, cy = (px(v) for v in center)
    r, th = px(radius), max(1, px(thickness))
    effects = _scale_fx(effects)
    size = 2 * (r + th) + 4
    ox, oy = cx - size // 2, cy - size // 2
    c = (size // 2, size // 2)
    if track_color is not None:
        tm = np.zeros((size, size), np.uint8)
        cv2.circle(tm, c, r, 255, th, cv2.LINE_AA)
        paint_mask(canvas, ox, oy, tm.astype(np.float32) / 255.0, track_color,
                   effects=Effects(alpha=(effects.alpha if effects else 1.0)))
    p = float(np.clip(progress, 0.0, 1.0))
    if p <= 0:
        return
    am = np.zeros((size, size), np.uint8)
    cv2.ellipse(am, c, (r, r), 0, start_angle, start_angle + 360.0 * p, 255, th, cv2.LINE_AA)
    for ang in (start_angle, start_angle + 360.0 * p):          # round caps
        cap_x = int(c[0] + r * math.cos(math.radians(ang)))
        py = int(c[1] + r * math.sin(math.radians(ang)))
        cv2.circle(am, (cap_x, py), th // 2, 255, -1, cv2.LINE_AA)
    paint_mask(canvas, ox, oy, am.astype(np.float32) / 255.0, color, effects=effects, t=t)


def draw_progress_bar(canvas, rect, value, color, track_color="#25304A", *,
                      orientation="horizontal", segments=0, gap=3, border_radius=None,
                      color_end=None, effects=None, t=None) -> None:
    """Horizontal or vertical bar filled to ``value`` (0..1).

    segments=0 -> smooth bar; segments=N -> N blocks (the last one partially lit).
    color_end  -> fill is a gradient from color to color_end (e.g. HP red->green).
        draw_progress_bar(frame, (20, 20, 300, 16), hp / 20, "#FF3B4E", color_end="#3DDC84")
    """
    x, y, w, h = (int(v) for v in rect)
    v = float(np.clip(value, 0.0, 1.0))
    horiz = orientation == "horizontal"
    br = (min(w, h) // 2) if border_radius is None else border_radius
    base_fx = effects or Effects()
    if not segments:
        if track_color is not None:
            draw_shape(canvas, "rounded_rect", (x, y, w, h), track_color, border_radius=br,
                       effects=Effects(alpha=base_fx.alpha))
        if v <= 0:
            return
        fw, fh = (max(int(w * v), min(h, w)), h) if horiz else (w, max(int(h * v), min(w, h)))
        fx, fy = (x, y) if horiz else (x, y + h - fh)
        fill = color
        if color_end is not None:
            full = _gradient_cached(w, h, color, color_end,
                                          "horizontal" if horiz else 270)
            fill = full[:fh, :fw] if horiz else full[h - fh:, :fw]
        draw_shape(canvas, "rounded_rect", (fx, fy, fw, fh), fill, border_radius=br,
                   effects=effects, t=t)
        return
    n = int(segments)
    total = (w if horiz else h) - gap * (n - 1)
    seg = total / n
    lit = v * n
    for i in range(n):
        off = int(round(i * (seg + gap)))
        r = (x + off, y, int(seg), h) if horiz else (x, y + h - off - int(seg), w, int(seg))
        if track_color is not None:
            draw_shape(canvas, "rounded_rect", r, track_color, border_radius=min(br, 4),
                       effects=Effects(alpha=base_fx.alpha))
        a = float(np.clip(lit - i, 0.0, 1.0))
        if a > 0:
            col = color if color_end is None else mix(color, color_end, i / max(n - 1, 1))
            fx = replace(base_fx, alpha=base_fx.alpha * a)
            draw_shape(canvas, "rounded_rect", r, col, border_radius=min(br, 4), effects=fx, t=t)


# ---- text ---------------------------------------------------------------------
# Text is drawn with TrueType fonts through Pillow (crisp, proportional, kerned)
# and cached as alpha masks, so a label that doesn't change costs one blend per
# frame. Pass font=FONT (regular) or FONT_BOLD; thickness 2 = semibold,
# thickness 3+ = bold. Without Pillow / a system font it falls back to Hershey.
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_BOLD = cv2.FONT_HERSHEY_TRIPLEX
_ANCHORS = {"topleft": (0, 0), "midtop": (.5, 0), "topright": (1, 0), "midleft": (0, .5),
            "center": (.5, .5), "midright": (1, .5), "bottomleft": (0, 1),
            "midbottom": (.5, 1), "bottomright": (1, 1)}
TTF_PX_PER_SCALE = 30           # font size in logical px for scale=1.0
# The game's font is Boogaloo (fonts/, SIL Open Font License); system fonts are
# fallbacks. Fonts that run small at a given size are scaled up to match.
_FONT_SIZE_FACTOR = {"Boogaloo-Regular.ttf": 1.1}
_FONT_FILES = {
    "regular": ("Boogaloo-Regular.ttf", "segoeui.ttf", "SegoeUI.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc",
                "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
    "semibold": ("Boogaloo-Regular.ttf", "seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf",
                 "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
    "bold": ("Boogaloo-Regular.ttf", "segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf",
             "LiberationSans-Bold.ttf"),
    # headings, big letters and numbers (FONT_BOLD): rounded and chunky
    "display": ("Boogaloo-Regular.ttf", "ARLRDBD.TTF", "Arial Rounded Bold.ttf", "seguibl.ttf", "Arial Black.ttf",
                "ariblk.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
                "LiberationSans-Bold.ttf"),
}
_FONT_DIRS = (Path(__file__).resolve().parent / "fonts", Path("C:/Windows/Fonts"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
              Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"),
              Path("/Library/Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
              Path("/usr/share/fonts/TTF"), Path("/usr/share/fonts/truetype/liberation"))
_TEXT_CACHE: dict = {}
_TEXT_SHADOW = {"color": "#000000", "opacity": 0.75}


def use_theme(theme) -> "Theme":
    """Make module-level styling (text shadows) match ``theme``; returns it.
    Light themes get no black drop shadow under text."""
    th = get_theme(theme)
    _TEXT_SHADOW.update(color=th.ink, opacity=0.0 if th.light else 0.75)
    return th

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:              # pragma: no cover - Pillow missing -> Hershey fallback
    ImageFont = None


@lru_cache(maxsize=None)
def _font_path(weight: str):
    if ImageFont is None:
        return None
    for name in _FONT_FILES[weight]:
        for d in _FONT_DIRS:
            if (d / name).exists():
                return str(d / name)
    return None


def font_scale(weight: str = "regular") -> float:
    """Size multiplier for the font file used by ``weight`` (1.0 for most fonts)."""
    path = _font_path(weight)
    return _FONT_SIZE_FACTOR.get(Path(path).name, 1.0) if path else 1.0


def font_path(weight: str = "regular"):
    """Path of the TrueType file used for a weight ("regular", "semibold", "bold",
    "display"), or None. Lets other renderers (pygame) use the same fonts."""
    return _font_path(weight)


@lru_cache(maxsize=256)
def _ttf(weight: str, size: int):
    path = _font_path(weight)
    return ImageFont.truetype(path, max(1, round(size * font_scale(weight)))) if path else None


def _weight(font, thickness) -> str:
    if font == FONT_BOLD:
        return "display"
    if thickness >= 3:
        return "bold"
    return "semibold" if thickness == 2 else "regular"


def _text_mask(text: str, weight: str, size: int):
    """(float mask, width px, height px) for one line, cached."""
    key = (text, weight, size)
    hit = _TEXT_CACHE.get(key)
    if hit is not None:
        return hit
    f = _ttf(weight, size)
    asc, desc = f.getmetrics()
    w = int(math.ceil(f.getlength(text))) + 2
    h = asc + desc
    # Fonts reserve room above capitals for accents, so capitals sit low in the
    # ascent+descent box. Shift so the cap height is centred: "center" anchors
    # then look centred for letters, numbers and labels.
    _, cap_top, _, cap_bot = f.getbbox("H")
    shift = int(round(h / 2 - (cap_top + cap_bot) / 2))
    img = Image.new("L", (max(w, 1), max(h, 1)), 0)
    ImageDraw.Draw(img).text((1, shift), text, font=f, fill=255)
    m = np.asarray(img, dtype=np.float32) / 255.0
    m.setflags(write=False)
    if len(_TEXT_CACHE) > 4000:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = (m, w, h)
    return _TEXT_CACHE[key]


def _ttf_ok(font, thickness) -> bool:
    return ImageFont is not None and _font_path(_weight(font, thickness)) is not None


def text_size(text: str, scale=0.6, thickness=1, font=FONT) -> tuple:
    """(width, height) in logical pixels of a single line of text."""
    text = str(text)
    if _ttf_ok(font, thickness):
        size = max(6, int(round(scale * TTF_PX_PER_SCALE * _SCALE)))
        _, w, h = _text_mask(text, _weight(font, thickness), size)
        return w / _SCALE, h / _SCALE
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    return tw, th + base


def draw_text(canvas, text, pos, *, scale=0.6, color="#FFFFFF", thickness=1,
              anchor="topleft", shadow=True, font=FONT, max_width=None) -> Rect:
    """Draw one line of text. ``anchor`` picks which point of the text box sits
    at ``pos`` (e.g. "center"). ``max_width`` shrinks the text to fit. Returns its
    logical rect."""
    text = str(text)
    tw, th = text_size(text, scale, thickness, font)
    if max_width and tw > max_width:
        scale *= max_width / tw
        tw, th = text_size(text, scale, thickness, font)
    ax, ay = _ANCHORS[anchor]
    x, y = pos[0] - ax * tw, pos[1] - ay * th
    if _ttf_ok(font, thickness):
        size = max(6, int(round(scale * TTF_PX_PER_SCALE * _SCALE)))
        m, _, _ = _text_mask(text, _weight(font, thickness), size)
        X, Y = int(round(x * _SCALE)), int(round(y * _SCALE))
        if shadow and _TEXT_SHADOW["opacity"] > 0:
            o = max(1, int(round(_SCALE * (1 + scale))))
            composite(canvas, X + o, Y + o, _TEXT_SHADOW["color"], m,
                      opacity=_TEXT_SHADOW["opacity"])
        composite(canvas, X, Y, color, m)
        return (x, y, tw, th)
    # Hershey fallback (draws in canvas pixels)
    sc = scale * _SCALE
    th_ = max(1, int(round(thickness * _SCALE)))
    X, base = int(x * _SCALE), int((y + th - th * 0.22) * _SCALE)
    if shadow and _TEXT_SHADOW["opacity"] > 0:
        cv2.putText(canvas, text, (X + 1, base + 1), font, sc, (0, 0, 0), th_, cv2.LINE_AA)
    cv2.putText(canvas, text, (X, base), font, sc, parse_color(color), th_, cv2.LINE_AA)
    return (x, y, tw, th)


def draw_dashed_rect(canvas, rect, color, dash=8, gap=6, thickness=1) -> None:
    """Dashed outline - used for layout-editor guides."""
    x, y, w, h = (px(v) for v in rect)
    dash, gap, thickness = px(dash), px(gap), max(1, px(thickness))
    col = parse_color(color)
    for (ax, ay), (bx, by) in (((x, y), (x + w, y)), ((x + w, y), (x + w, y + h)),
                               ((x + w, y + h), (x, y + h)), ((x, y + h), (x, y))):
        length = max(math.hypot(bx - ax, by - ay), 1)
        n = int(length // (dash + gap)) + 1
        for i in range(n):
            s, e = i * (dash + gap) / length, min((i * (dash + gap) + dash) / length, 1.0)
            if s >= 1:
                break
            cv2.line(canvas, (int(ax + (bx - ax) * s), int(ay + (by - ay) * s)),
                     (int(ax + (bx - ax) * e), int(ay + (by - ay) * e)), col, thickness, cv2.LINE_AA)


def fit_image(img: np.ndarray, w: int, h: int, mode="cover") -> np.ndarray:
    """Resize an image to exactly (w, h). mode "cover" crops, "contain" letterboxes."""
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0 or w <= 0 or h <= 0:
        return np.zeros((max(h, 1), max(w, 1), 3), np.uint8)
    s = max(w / iw, h / ih) if mode == "cover" else min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if mode == "cover":
        x0, y0 = (nw - w) // 2, (nh - h) // 2
        return r[y0:y0 + h, x0:x0 + w]
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


# =============================================================================
# === SECTION 3: VISUAL EFFECTS ENGINE ===
# =============================================================================
#
# ``Effects`` is a plain bag of settings that any shape, button or area accepts.
# All effects run on the cropped bounding box (plus blur padding) of the thing
# being drawn, never on the whole frame, so dozens of them stay at 30+ FPS.
#
#   alpha / frost       translucency; frost>0 also blurs what's behind (glass)
#   shadow_*            soft Gaussian drop shadow
#   glow_*              multi-pass blurred neon halo
#   pulse_speed         Hz; >0 makes glow + outline "breathe" (targeted / low HP)
#   flash_alpha         one-off colour flash over the shape (hit feedback); use
#                       ``Flash`` to animate it fading out
#
# Combine freely:
#     Effects(alpha=.6, frost=6, shadow_alpha=.5, shadow_blur=12, shadow_offset=(0, 6),
#             glow_color="#F15BB5", glow_radius=16, pulse_speed=1.5)


@dataclass
class Effects:
    alpha: float = 1.0
    frost: float = 0.0
    shadow_offset: tuple = (0, 0)
    shadow_blur: float = 0.0
    shadow_alpha: float = 0.0
    shadow_color: Any = "#000000"
    glow_color: Any = None
    glow_radius: float = 14.0
    glow_intensity: float = 1.0
    pulse_speed: float = 0.0
    pulse_min: float = 0.35
    flash_alpha: float = 0.0
    flash_color: Any = "#FFFFFF"

    def with_(self, **changes) -> "Effects":
        """Copy with some fields changed: ``fx.with_(glow_color="#F00")``."""
        return replace(self, **changes)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Effects":
        d = dict(d or {})
        for k in ("shadow_offset",):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["shadow_offset"] = list(self.shadow_offset)
        return {k: v for k, v in d.items() if v != getattr(Effects(), k) or k == "alpha"}


# Ready-made combinations.
GLASS = Effects(alpha=0.55, frost=5)
FLOATING = Effects(shadow_offset=(0, 6), shadow_blur=12, shadow_alpha=0.55)
NEON = Effects(glow_color="#00F5D4", glow_radius=16, glow_intensity=1.2)


def pulse_value(t: float, speed: float, lo: float = 0.35, hi: float = 1.0) -> float:
    """Sine wave between lo and hi at ``speed`` Hz (1.0 when speed <= 0)."""
    if speed <= 0:
        return hi
    return lo + (hi - lo) * (0.5 + 0.5 * math.sin(2 * math.pi * speed * t))


_BLUR_CACHE: dict = {}


def _blur_padded(mask: np.ndarray, radius: float, cache_key=None):
    """Blur a mask after padding it so the blur can spread outside its box.
    Returns (pad, blurred). Results are cached when cache_key is given."""
    radius = max(float(radius), 0.5)
    key = (cache_key, round(radius, 1)) if cache_key is not None else None
    if key is not None and key in _BLUR_CACHE:
        return _BLUR_CACHE[key]
    pad = int(radius * 2) + 2
    m = cv2.copyMakeBorder(np.ascontiguousarray(mask), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    b = cv2.GaussianBlur(m, (0, 0), sigmaX=radius / 2.0)
    if key is not None:
        if len(_BLUR_CACHE) > 512:
            _BLUR_CACHE.clear()
        _BLUR_CACHE[key] = (pad, b)
    return pad, b


_FX_CACHE: dict = {}


def _fx_alpha(key, build):
    """Cache a finished (read-only) shadow/glow alpha so composite() can skip work."""
    if key is None:
        return build()
    a = _FX_CACHE.get(key)
    if a is None:
        if len(_FX_CACHE) > 1024:
            _FX_CACHE.clear()
        a = build()
        a.setflags(write=False)
        _FX_CACHE[key] = a
    return a


def apply_shadow(canvas, x, y, mask, *, offset=(0, 6), blur=10, alpha=0.5,
                 color="#000000", cache_key=None) -> None:
    """Soft drop shadow of ``mask`` placed at (x, y) + offset. blur <= 1 gives a
    hard "sticker" shadow, drawn straight from the (cached) mask - no blur pass."""
    if blur <= 1.0:
        composite(canvas, x + offset[0], y + offset[1], color, mask, opacity=float(min(alpha, 1.0)))
        return
    pad, b = _blur_padded(mask, blur, cache_key)
    key = None if cache_key is None else ("shadow", cache_key, round(float(blur), 1), round(alpha, 2))
    a = _fx_alpha(key, lambda: np.clip(b * alpha, 0, 1))
    composite(canvas, x + offset[0] - pad, y + offset[1] - pad, color, a)


def apply_glow(canvas, x, y, mask, *, color="#00F5D4", radius=14, intensity=1.0,
               cache_key=None) -> None:
    """Neon halo: two blur passes (tight + wide) added together around ``mask``."""
    p1, b1 = _blur_padded(mask, radius * 0.45, cache_key)
    p2, b2 = _blur_padded(mask, radius, cache_key)

    def build():
        glow = b2 * 0.9
        off = p2 - p1
        glow[off:off + b1.shape[0], off:off + b1.shape[1]] += b1 * 0.8
        return np.clip(glow * intensity, 0, 1)
    # intensity is quantised so pulsing glows reuse ~20 cached alphas
    q = round(intensity * 20) / 20
    key = None if cache_key is None else ("glow", cache_key, round(float(radius), 1), q)
    composite(canvas, x - p2, y - p2, color, _fx_alpha(key, build))


def apply_frost(canvas, x, y, mask, radius=6) -> None:
    """Glassmorphism: blur whatever is already under ``mask``."""
    h, w = mask.shape
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    roi = canvas[y0:y1, x0:x1]
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=radius)
    composite(canvas, x0, y0, blurred, mask[y0 - y:y1 - y, x0 - x:x1 - x])


def _scale_fx(fx):
    """Effects in logical units -> canvas pixels (blur radii, offsets)."""
    if fx is None or _SCALE == 1.0:
        return fx
    return replace(fx, shadow_offset=(fx.shadow_offset[0] * _SCALE, fx.shadow_offset[1] * _SCALE),
                   shadow_blur=fx.shadow_blur * _SCALE, glow_radius=fx.glow_radius * _SCALE,
                   frost=fx.frost * _SCALE)


def paint_mask(canvas, x, y, mask, fill, *, effects=None, t=None, outline_mask=None,
               outline_color=None, cache_key=None, glow_mask=None) -> None:
    """The heart of the renderer: paint a mask with fill + every effect, in order
    shadow -> glow -> frost -> fill -> outline -> flash. Works in canvas pixels.
    ``glow_mask`` (optional) makes the halo follow a different mask (e.g. the outline)."""
    fx = effects or Effects()
    t = time.perf_counter() if t is None else t
    pulse = pulse_value(t, fx.pulse_speed, fx.pulse_min, 1.0)
    if fx.shadow_alpha > 0:
        apply_shadow(canvas, int(x), int(y), mask, offset=(int(round(fx.shadow_offset[0])),
                                                           int(round(fx.shadow_offset[1]))),
                     blur=max(fx.shadow_blur, 1),
                     alpha=fx.shadow_alpha * fx.alpha, color=fx.shadow_color, cache_key=cache_key)
    if fx.glow_color is not None and fx.glow_intensity > 0:
        apply_glow(canvas, x, y, mask if glow_mask is None else glow_mask, color=fx.glow_color,
                   radius=fx.glow_radius,
                   intensity=fx.glow_intensity * pulse * min(1.0, fx.alpha + 0.3), cache_key=cache_key)
    if fx.frost > 0:
        apply_frost(canvas, x, y, mask, fx.frost)
    if fill is not None:
        composite(canvas, x, y, fill, mask, opacity=fx.alpha)
    if outline_mask is not None and outline_color is not None:
        oa = min(1.0, fx.alpha + 0.25) * (pulse if fx.pulse_speed > 0 else 1.0)
        composite(canvas, x, y, outline_color, outline_mask, opacity=oa)
    if fx.flash_alpha > 0:
        composite(canvas, x, y, fx.flash_color, mask, opacity=float(np.clip(fx.flash_alpha, 0, 1)))


class Flash:
    """A fading flash: ``trigger()`` it, then read ``alpha(now)`` every frame.

        hit = Flash(duration=0.45, color="#FF3B4E")
        hit.trigger()                                    # when an attack lands
        fx = Effects(flash_alpha=hit.alpha(), flash_color=hit.color)
    """

    def __init__(self, duration=0.4, color="#FFFFFF", peak=0.65):
        self.duration, self.color, self.peak = duration, color, peak
        self._start = -1e9

    def trigger(self, color=None, now=None):
        self._start = time.perf_counter() if now is None else now
        if color is not None:
            self.color = color

    def alpha(self, now=None) -> float:
        now = time.perf_counter() if now is None else now
        k = (now - self._start) / self.duration
        return 0.0 if k < 0 or k >= 1 else self.peak * (1 - k) ** 2

    @property
    def active(self) -> bool:
        return self.alpha() > 0


def flash_screen(canvas, color, alpha, rect=None, border=0) -> None:
    """Full-screen (or rect) flash. border>0 flashes only a frame of that width."""
    if alpha <= 0:
        return
    if rect:
        x, y = px(rect[0]), px(rect[1])
        w, h = px(rect[0] + rect[2]) - x, px(rect[1] + rect[3]) - y
    else:
        x, y, w, h = 0, 0, canvas.shape[1], canvas.shape[0]
    border = min(px(border), w // 2, h // 2) if border else 0
    composite(canvas, x, y, color, _flash_mask(w, h, border), opacity=float(alpha))


@lru_cache(maxsize=64)
def _flash_mask(w, h, border):
    if border:
        m = np.zeros((h, w), np.float32)
        m[:border, :] = m[-border:, :] = m[:, :border] = m[:, -border:] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), border / 2)
    else:
        m = np.ones((h, w), np.float32)
    m.setflags(write=False)
    return m


# =============================================================================
# === SECTION 4: INTERACTIVE BUTTONS & HUD WIDGETS ===
# =============================================================================
#
# ``UIManager`` owns widgets, draws them, and turns OpenCV mouse events into
# hover / press / click / drag. Bind it to a window once:
#
#     ui = UIManager(theme="CYBER_DARK")
#     ui.attach("My Window")                      # cv2.setMouseCallback under the hood
#     ui.add(UIButton("go", "START", rect=(20, 20, 160, 48), on_click=lambda b: print("go!")))
#     ...
#     ui.draw(frame)                              # every frame, after your own drawing
#
# Widgets can be placed absolutely (rect=...) or anchored to a layout area
# (anchor=("toolbar_area", dx, dy)) so they follow that area when it is moved
# in the layout editor (SECTION 5).


class UIWidget:
    """Base class. Subclasses implement draw(canvas, t, ui)."""
    clickable = False

    def __init__(self, wid: str, rect=None, *, anchor=None, size=None, visible=True,
                 enabled=True, z=0, theme=None):
        self.id = wid
        self._rect = tuple(rect) if rect else (0, 0, *(size or (0, 0)))
        self.anchor = anchor          # (area_name, dx, dy) -> follows a layout area
        self.visible, self.enabled, self.z = visible, enabled, z
        self.theme = get_theme(theme) if theme else None
        self.ui: UIManager | None = None
        self.hovered = self.pressed = False

    @property
    def rect(self) -> Rect:
        if self.anchor and self.ui and self.ui.layout and self.anchor[0] in self.ui.layout.areas:
            a = self.ui.layout.areas[self.anchor[0]]
            return (a.x + self.anchor[1], a.y + self.anchor[2], self._rect[2], self._rect[3])
        return self._rect

    @rect.setter
    def rect(self, value):
        self._rect = tuple(int(v) for v in value)
        self.anchor = None

    def contains(self, x, y) -> bool:
        rx, ry, rw, rh = self.rect
        return rx <= x < rx + rw and ry <= y < ry + rh

    def th(self) -> Theme:
        return self.theme or (self.ui.theme if self.ui else CYBER_DARK)

    def draw(self, canvas, t, ui):  # pragma: no cover - abstract
        raise NotImplementedError


class UIButton(UIWidget):
    """Clickable button.

        UIButton("start", "START MATCH", rect=(20, 20, 180, 46), shape="pill",
                 colors={"normal": "#00F5D4", "hover": "#5CFFE4", "text": "#0B0F1A"},
                 effects=Effects(shadow_alpha=.5, shadow_blur=10, shadow_offset=(0, 5)),
                 hover_effects=Effects(glow_color="#00F5D4", glow_radius=18),
                 icon=">", on_click=lambda btn: print("clicked", btn.id))

    shape:   'rect' | 'rounded_rect' | 'pill' | 'polygon' | 'circle' | 'diamond'
    colors:  any of normal / hover / pressed / disabled / text / outline (rest from theme)
    effects: Effects used normally; hover_effects are merged on top while hovered
    toggle:  True makes it a toggle; read/write ``.on``
    """
    clickable = True

    def __init__(self, wid, text="", rect=None, *, shape="rounded_rect", colors=None,
                 effects=None, hover_effects=None, icon=None, on_click=None, font_scale=0.55,
                 border_radius=10, sides=6, toggle=False, tooltip=None, **kw):
        super().__init__(wid, rect, **kw)
        self.text, self.shape, self.icon = text, shape, icon
        self.colors = dict(colors or {})
        self.effects = effects or Effects(shadow_alpha=0.45, shadow_blur=8, shadow_offset=(0, 4))
        self.hover_effects = hover_effects
        self.on_click = on_click
        self.font_scale, self.border_radius, self.sides = font_scale, border_radius, sides
        self.toggle, self.on, self.tooltip = toggle, False, tooltip

    def color(self, key):
        th = self.th()
        if th.light:
            base = self.colors.get("normal", th.panel)
            default = {"normal": th.panel, "hover": mix(base, "#FFFFFF", .18),
                       "pressed": th.accent, "disabled": mix(th.panel, th.bg, .55),
                       "text": None, "outline": th.ink}
        else:
            default = {"normal": th.panel_hi, "hover": mix(th.panel_hi, th.accent, .35),
                       "pressed": th.accent, "disabled": mix(th.panel, th.bg, .5),
                       "text": th.text, "outline": th.accent}
        return self.colors.get(key, default[key])

    def click(self):
        if not self.enabled:
            return
        if self.toggle:
            self.on = not self.on
        if self.on_click:
            self.on_click(self)

    def draw(self, canvas, t, ui):
        state = ("disabled" if not self.enabled else "pressed" if (self.pressed and self.hovered)
                 or (self.toggle and self.on) else "hover" if self.hovered else "normal")
        fx = self.effects
        if self.hovered and self.enabled and self.hover_effects is not None:
            fx = replace(fx, **{k: v for k, v in asdict(self.hover_effects).items()
                                if v != getattr(Effects(), k)})
        x, y, w, h = self.rect
        th = self.th()
        fill = self.color(state)
        if th.light:
            # sticker: ink outline + hard shadow; lifts on hover, squashes when pressed
            depth = {"normal": 5, "hover": 7, "pressed": 2, "disabled": 0}[state]
            if self.toggle and self.on and not self.pressed:
                depth = 3
            y += {"hover": -2, "pressed": 3}.get(state, 0) if not (self.toggle and self.on) else 2
            fx = sticker_fx(th, depth, 0.95) if depth else Effects()
            draw_shape(canvas, self.shape, (x, y, w, h), fill,
                       outline=self.color("outline") if state != "disabled" else mix(th.ink, th.bg, .6),
                       outline_width=2.5, border_radius=self.border_radius, sides=self.sides,
                       effects=fx, t=t)
        else:
            if state == "pressed":
                y += 2
            draw_shape(canvas, self.shape, (x, y, w, h), fill,
                       outline=self.color("outline") if state in ("hover", "pressed") else None,
                       outline_width=2, border_radius=self.border_radius, sides=self.sides,
                       effects=fx, t=t)
        label = f"{self.icon}  {self.text}" if self.icon and self.text else (self.icon or self.text)
        if not self.enabled:
            tc = th.muted
        elif self.toggle and self.on:                 # lit toggles: readable on the lit colour
            tc = self.colors.get("text_on", contrast_text(fill, th) if th.light else th.bg)
        else:
            tc = self.color("text") or contrast_text(fill, th)
        draw_text(canvas, label, (x + w / 2, y + h / 2), scale=self.font_scale, color=tc,
                  anchor="center", thickness=2 if th.light else 1, max_width=w - 12, shadow=False)


class UILabel(UIWidget):
    """Text. ``UILabel("score", "SCORE 120", pos=(20, 20), scale=.8, color="#FEE440")``
    Change it any time with ``label.text = ...``. ``align`` says which point of the
    text sits at pos ("topleft", "center", ...). bg="#000" adds a pill behind it."""

    def __init__(self, wid, text="", pos=(0, 0), *, scale=0.6, color=None, thickness=1,
                 align="topleft", shadow=True, bg=None, bg_alpha=0.6, **kw):
        super().__init__(wid, (pos[0], pos[1], 0, 0), **kw)
        self.text, self.scale, self.color, self.thickness = text, scale, color, thickness
        self.text_anchor, self.shadow, self.bg, self.bg_alpha = align, shadow, bg, bg_alpha

    def draw(self, canvas, t, ui):
        x, y = self.rect[:2]
        if self.bg is not None:
            tw, th = text_size(self.text, self.scale, self.thickness)
            ax, ay = _ANCHORS[self.text_anchor]
            draw_shape(canvas, "pill", (x - ax * tw - 10, y - ay * th - 4, tw + 20, th + 8),
                       self.bg, effects=Effects(alpha=self.bg_alpha))
        draw_text(canvas, self.text, (x, y), scale=self.scale, color=self.color or self.th().text,
                  thickness=self.thickness, anchor=self.text_anchor, shadow=self.shadow)


class UIBadge(UIWidget):
    """Small shape with centred text - names, ranks, levels.

        UIBadge("rank", "#3 / 10", rect=(20, 20, 110, 34), fill="#9B5DE5")
        UIBadge("lvl", "9", rect=(20, 60, 44, 44), shape="polygon", sides=6, fill="#FEE440",
                text_color="#000")
    """

    def __init__(self, wid, text="", rect=None, *, shape="pill", fill=None, text_color=None,
                 outline=None, effects=None, sides=6, rotation=0.0, font_scale=0.5, **kw):
        super().__init__(wid, rect, **kw)
        self.text, self.shape, self.fill, self.text_color = text, shape, fill, text_color
        self.outline, self.effects, self.sides, self.rotation = outline, effects, sides, rotation
        self.font_scale = font_scale

    def draw(self, canvas, t, ui):
        x, y, w, h = self.rect
        draw_shape(canvas, self.shape, (x, y, w, h), self.fill or self.th().accent2,
                   outline=self.outline, sides=self.sides, rotation=self.rotation,
                   border_radius=min(w, h) // 3, effects=self.effects, t=t)
        draw_text(canvas, self.text, (x + w / 2, y + h / 2), scale=self.font_scale,
                  color=self.text_color or self.th().text, anchor="center", max_width=w - 8,
                  shadow=False)


class UIProgressBar(UIWidget):
    """Bar bound to ``.value`` (0..1).

        hp = UIProgressBar("hp", rect=(20, 20, 300, 18), color="#FF3B4E", color_end="#3DDC84",
                           label="HP")
        hp.value = 0.4; hp.label = "HP 8.0s"
    """

    def __init__(self, wid, rect=None, *, value=0.0, color=None, color_end=None, track=None,
                 orientation="horizontal", segments=0, label=None, effects=None, **kw):
        super().__init__(wid, rect, **kw)
        self.value, self.color, self.color_end, self.track = value, color, color_end, track
        self.orientation, self.segments, self.label, self.effects = orientation, segments, label, effects

    def draw(self, canvas, t, ui):
        th = self.th()
        draw_progress_bar(canvas, self.rect, self.value, self.color or th.accent,
                          self.track or th.panel_hi, orientation=self.orientation,
                          segments=self.segments, color_end=self.color_end, effects=self.effects, t=t)
        if self.label:
            x, y, w, h = self.rect
            draw_text(canvas, self.label, (x + 8, y + h / 2), scale=max(0.35, h / 40),
                      anchor="midleft", color=th.text)


class UIRadialRing(UIWidget):
    """Circular gauge bound to ``.value`` (0..1) with a centred label.

        ring = UIRadialRing("hold", center=(90, 90), radius=60, thickness=10,
                            color="#3DDC84", label="A")
        ring.value = held / 0.7
    """

    def __init__(self, wid, center=(0, 0), radius=40, thickness=8, *, value=0.0, color=None,
                 track=None, label="", label_scale=1.4, sublabel="", effects=None, **kw):
        super().__init__(wid, (center[0] - radius, center[1] - radius, 2 * radius, 2 * radius), **kw)
        self.radius, self.thickness, self.value = radius, thickness, value
        self.color, self.track, self.label, self.label_scale = color, track, label, label_scale
        self.sublabel, self.effects = sublabel, effects

    def draw(self, canvas, t, ui):
        x, y, w, h = self.rect
        th = self.th()
        c = (x + w // 2, y + h // 2)
        draw_radial_ring(canvas, c, self.radius, self.thickness, self.value,
                         self.color or th.good, self.track or th.panel_hi, effects=self.effects, t=t)
        if self.label:
            draw_text(canvas, self.label, c, scale=self.label_scale, color=th.text,
                      anchor="center", thickness=2, font=FONT_BOLD)
        if self.sublabel:
            draw_text(canvas, self.sublabel, (c[0], c[1] + self.radius + self.thickness + 4),
                      scale=0.45, color=th.muted, anchor="midtop")


class UITextInput(UIWidget):
    """Single-line text box. Click to focus, type, ENTER submits, ESC / click away blurs.
    Route keys with ``ui.handle_key(cv2.waitKeyEx(...))``.

        name = UITextInput("name", "Ana", rect=(20, 20, 260, 44), placeholder="your name",
                           max_len=16, on_submit=lambda box: print(box.text))
    """
    clickable = True

    def __init__(self, wid, text="", rect=None, *, placeholder="", max_len=32, allowed=None,
                 on_submit=None, on_change=None, font_scale=0.6, label=None, **kw):
        super().__init__(wid, rect, **kw)
        self.text, self.placeholder, self.max_len = text, placeholder, max_len
        self.allowed, self.on_submit, self.on_change = allowed, on_submit, on_change
        self.font_scale, self.label, self.focus = font_scale, label, False

    def click(self):
        if self.enabled:
            self.focus = True

    def key(self, key: int) -> bool:
        k = key & 0xFF if key <= 0xFF else -1
        if k in (13, 10):                                     # ENTER
            self.focus = False
            if self.on_submit:
                self.on_submit(self)
        elif k == 27:                                         # ESC
            self.focus = False
        elif k == 8:                                          # BACKSPACE
            self.text = self.text[:-1]
            if self.on_change:
                self.on_change(self)
        elif 32 <= k < 127:
            ch = chr(k)
            if len(self.text) < self.max_len and (self.allowed is None or ch in self.allowed):
                self.text += ch
                if self.on_change:
                    self.on_change(self)
        else:
            return False
        return True

    def draw(self, canvas, t, ui):
        th = self.th()
        x, y, w, h = self.rect
        if self.label:
            draw_text(canvas, self.label, (x + 2, y - 5), scale=0.42, color=th.text if th.light
                      else th.muted, anchor="bottomleft", shadow=False, thickness=2)
        if th.light:
            draw_shape(canvas, "rounded_rect", (x, y, w, h), "#FFFFFF" if self.focus else th.panel,
                       outline=th.accent if self.focus else th.ink,
                       outline_width=3 if self.focus else 2.5, border_radius=12,
                       effects=sticker_fx(th, 4, 0.9))
        else:
            draw_shape(canvas, "rounded_rect", (x, y, w, h), th.panel,
                       outline=th.accent if self.focus else (th.panel_hi if not self.hovered else th.muted),
                       outline_width=2, border_radius=10,
                       effects=Effects(glow_color=th.accent, glow_radius=10, glow_intensity=0.6)
                       if self.focus else None, glow_on_outline=True)
        shown = self.text or self.placeholder
        col = th.text if self.text else th.muted
        r = draw_text(canvas, shown, (x + 14, y + h / 2), scale=self.font_scale, color=col,
                      anchor="midleft", shadow=False, max_width=w - 30)
        if self.focus and int(t * 2) % 2 == 0:
            cx = x + 14 + (r[2] if self.text else 0) + 2
            draw_shape(canvas, "rect", (cx, y + h * 0.25, 2, h * 0.5), th.accent)


class UIManager:
    """Owns widgets, routes mouse events, draws everything in z-order.

    Mouse flow: hover on move, ``pressed`` on button-down, ``click()`` on
    button-up over the same widget. Clicks that hit no widget go to
    ``on_background_click`` handlers (fn(x, y) -> None), right-clicks to
    ``on_right_click`` handlers. If a LayoutEditor is active it sees events first.
    """

    def __init__(self, theme="CYBER_DARK", layout: "Layout | None" = None):
        self.theme = get_theme(theme)
        self.layout = layout
        self.widgets: list[UIWidget] = []
        self.editor: LayoutEditor | None = None
        self.mouse = (-1, -1)
        self._pressed: UIWidget | None = None
        self.background_click_handlers: list[Callable] = []
        self.right_click_handlers: list[Callable] = []

    # -- registration
    def add(self, widget: UIWidget) -> UIWidget:
        widget.ui = self
        self.widgets.append(widget)
        return widget

    def remove(self, wid: str) -> None:
        self.widgets = [w for w in self.widgets if w.id != wid]

    def get(self, wid: str) -> UIWidget | None:
        return next((w for w in self.widgets if w.id == wid), None)

    def on_background_click(self, fn: Callable) -> None:
        self.background_click_handlers.append(fn)

    def on_right_click(self, fn: Callable) -> None:
        self.right_click_handlers.append(fn)

    def attach(self, window_name: str) -> None:
        """Bind to an OpenCV window (create it first with cv2.namedWindow).
        Mouse positions are converted from canvas pixels to logical coordinates."""
        def cb(event, x, y, flags, param):
            self.handle_mouse(event, int(x / _SCALE), int(y / _SCALE), flags, param)
        cv2.setMouseCallback(window_name, cb)

    def handle_key(self, key: int) -> bool:
        """Send a key (cv2.waitKeyEx code) to the focused text input. True = consumed."""
        w = self.focused
        if w is None or key == -1:
            return False
        return w.key(key)

    @property
    def focused(self):
        return next((w for w in self.widgets if getattr(w, "focus", False) and w.visible), None)

    # -- events
    def widget_at(self, x, y) -> UIWidget | None:
        for w in sorted(self.widgets, key=lambda w: -w.z):
            if w.visible and w.clickable and w.contains(x, y):
                return w
        return None

    def handle_mouse(self, event, x, y, flags=0, param=None) -> None:
        self.mouse = (x, y)
        if self.editor is not None and self.editor.active and self.editor.handle_mouse(event, x, y, flags):
            for w in self.widgets:
                w.hovered = False
            return
        hit = self.widget_at(x, y)
        for w in self.widgets:
            w.hovered = w is hit
        if event == cv2.EVENT_LBUTTONDOWN:
            for w in self.widgets:                      # clicking elsewhere blurs text inputs
                if getattr(w, "focus", False) and w is not hit:
                    w.focus = False
            self._pressed = hit
            if hit is not None:
                hit.pressed = True
            else:
                for fn in self.background_click_handlers:
                    fn(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            p, self._pressed = self._pressed, None
            if p is not None:
                p.pressed = False
                if p is hit:
                    p.click()
        elif event == cv2.EVENT_RBUTTONDOWN:
            for fn in self.right_click_handlers:
                fn(x, y)

    def click_at(self, x, y) -> None:
        """Simulate a full left click (handy for tests and keyboard shortcuts)."""
        self.handle_mouse(cv2.EVENT_MOUSEMOVE, x, y)
        self.handle_mouse(cv2.EVENT_LBUTTONDOWN, x, y)
        self.handle_mouse(cv2.EVENT_LBUTTONUP, x, y)

    # -- drawing
    def draw(self, canvas, t=None) -> None:
        t = time.perf_counter() if t is None else t
        for w in sorted(self.widgets, key=lambda w: w.z):
            if w.visible:
                w.draw(canvas, t, self)
        hov = next((w for w in self.widgets if w.hovered and getattr(w, "tooltip", None)), None)
        if hov is not None:
            mx, my = self.mouse
            tw, th = text_size(hov.tooltip, 0.45)
            draw_shape(canvas, "rounded_rect", (mx + 14, my + 18, tw + 16, th + 10),
                       self.theme.ink if self.theme.light else "#000000",
                       border_radius=8, effects=Effects(alpha=0.92 if self.theme.light else 0.75))
            draw_text(canvas, hov.tooltip, (mx + 22, my + 23), scale=0.45,
                      color=self.theme.on_ink if self.theme.light else "#FFFFFF", shadow=False)
        if self.editor is not None and self.editor.active:
            self.editor.draw(canvas, t)


# =============================================================================
# === SECTION 5: MOVABLE & RESIZABLE PLAYER AREAS (`UIArea` & `layout_config.json`) ===
# =============================================================================
#
# Every region of the screen is a named ``UIArea`` stored in a ``Layout`` and
# persisted to ``layout_config.json``. Default areas (1280 x 720 canvas):
#
#   local_player_area      your camera stage + HUD
#   opponent_matrix_area   container that tiles 1..9 opponents automatically
#   opponent_slot_1..9     optional per-opponent overrides; "enabled": true
#                          detaches that opponent from the grid to this rect
#   toolbar_area           anchor for the main buttons
#   target_controls_area   anchor for the targeting buttons
#
# Layout Edit Mode (``LayoutEditor``; F2 in the game, E or F2 in the sandbox):
#   drag the centre handle (or the body) to move, the bottom-right handle to
#   resize, G toggles 10 px grid snapping, right-click hooks let an app detach
#   opponent tiles, and the floating toolbar has Save Layout / Reset Default /
#   Exit Edit Mode buttons.

DEFAULT_CANVAS = (1280, 720)


@dataclass
class UIArea:
    """A movable / resizable rectangle with its own look.

        area = UIArea("stats_panel", 900, 40, 340, 180, title="STATS",
                      gradient=("#1A2235", "#3A1C71", "vertical"),
                      effects={"shadow_alpha": .6, "shadow_blur": 14, "shadow_offset": [0, 8]})
        layout.add(area)
    """
    name: str
    x: int
    y: int
    w: int
    h: int
    shape: str = "rounded_rect"
    border_radius: int = 16
    fill: Any = "#0B0F1A"
    fill_alpha: float = 0.35
    gradient: Any = None                 # (start, end, direction) or None
    outline: Any = "#25304A"
    outline_width: int = 2
    effects: dict = field(default_factory=dict)
    title: str = ""
    movable: bool = True
    resizable: bool = True
    enabled: bool = True
    min_w: int = 60
    min_h: int = 40
    persist: bool = True                 # False = not written to layout_config.json

    @property
    def rect(self) -> Rect:
        return (self.x, self.y, self.w, self.h)

    def set_rect(self, rect) -> None:
        self.x, self.y = int(rect[0]), int(rect[1])
        self.w, self.h = max(self.min_w, int(rect[2])), max(self.min_h, int(rect[3]))

    def contains(self, x, y) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def draw(self, canvas, t=None) -> None:
        """Draw the area's background panel (fill/gradient, outline, effects, title)."""
        fx = Effects.from_dict(self.effects)
        fx = replace(fx, alpha=fx.alpha * self.fill_alpha) if self.fill_alpha < 1 else fx
        fill = self.fill
        if self.gradient:
            g = list(self.gradient) + ["vertical"] * (3 - len(self.gradient))
            fill = create_linear_gradient(self.w, self.h, g[0], g[1], g[2])
        draw_shape(canvas, self.shape, self.rect, fill, outline=self.outline,
                   outline_width=self.outline_width, border_radius=self.border_radius,
                   effects=fx, t=t)
        if self.title:
            draw_text(canvas, self.title, (self.x + 14, self.y + 8), scale=0.45, color="#8C96AC")

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("name")
        return d

    @classmethod
    def from_dict(cls, name, d) -> "UIArea":
        keys = cls.__dataclass_fields__
        return cls(name=name, **{k: v for k, v in d.items() if k in keys and k != "name"})


def default_areas(canvas_size=DEFAULT_CANVAS) -> dict:
    """The factory layout (what Reset Default restores)."""
    W, H = canvas_size
    sx, sy = W / 1280.0, H / 720.0

    def r(x, y, w, h):
        return int(x * sx), int(y * sy), int(w * sx), int(h * sy)

    areas = {
        "local_player_area": UIArea("local_player_area", *r(16, 72, 760, 560), border_radius=18,
                                    fill="#000000", fill_alpha=1.0, outline="#00F5D4",
                                    effects={"shadow_alpha": 0.6, "shadow_blur": 16,
                                             "shadow_offset": [0, 8]}),
        "opponent_matrix_area": UIArea("opponent_matrix_area", *r(792, 72, 472, 560),
                                       title="OPPONENTS", fill_alpha=0.5),
        "toolbar_area": UIArea("toolbar_area", *r(16, 644, 760, 60), fill_alpha=0.0,
                               outline=None, min_h=30),
        "target_controls_area": UIArea("target_controls_area", *r(792, 644, 472, 60),
                                       fill_alpha=0.0, outline=None, min_h=30),
    }
    for i in range(1, 10):   # detached opponent slots, off by default
        col, row = (i - 1) % 3, (i - 1) // 3
        areas[f"opponent_slot_{i}"] = UIArea(f"opponent_slot_{i}", *r(800 + col * 156, 80 + row * 130, 150, 120),
                                             enabled=False, fill_alpha=0.6, outline="#9B5DE5",
                                             border_radius=12)
    return areas


class Layout:
    """All areas + JSON persistence.

        layout = Layout.load("layout_config.json")   # missing file/keys -> defaults
        layout.get("local_player_area").set_rect((10, 10, 800, 600))
        layout.save()
    """

    def __init__(self, areas=None, path="layout_config.json", canvas_size=DEFAULT_CANVAS):
        self.canvas_size = tuple(canvas_size)
        self.path = Path(path)
        self.areas: dict[str, UIArea] = areas if areas is not None else default_areas(canvas_size)

    @classmethod
    def load(cls, path="layout_config.json", canvas_size=DEFAULT_CANVAS) -> "Layout":
        layout = cls(path=path, canvas_size=canvas_size)
        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text())
                for name, d in data.get("areas", {}).items():
                    base = layout.areas.get(name)
                    merged = {**(base.to_dict() if base else {}), **d}
                    layout.areas[name] = UIArea.from_dict(name, merged)
            except (ValueError, TypeError) as exc:
                print(f"[ui_toolkit] ignoring broken {p}: {exc}")
        return layout

    def save(self, path=None) -> Path:
        p = Path(path) if path else self.path
        data = {"canvas_size": list(self.canvas_size),
                "areas": {n: a.to_dict() for n, a in self.areas.items() if a.persist}}
        p.write_text(json.dumps(data, indent=2))
        return p

    def reset(self) -> None:
        self.areas = default_areas(self.canvas_size)

    def add(self, area: UIArea) -> UIArea:
        self.areas[area.name] = area
        return area

    def get(self, name: str) -> UIArea:
        return self.areas[name]

    def editable(self) -> list[UIArea]:
        """Areas shown in the editor, top-most last (detached slots above the grid)."""
        return [a for a in self.areas.values() if a.enabled and a.movable]


def grid_dims(k: int, w: float = 0, h: float = 0, aspect: float = 4 / 3) -> tuple:
    """(rows, cols) for k opponents.

    Without a size: 1->1x1, 2->1x2, 3-4->2x2, 5-6->2x3, 7-9->3x3.
    With the area's size (w, h), picks the grid whose tiles hold the biggest
    ``aspect`` (camera, landscape) picture, so a tall area stacks tiles
    vertically: 2 -> 2x1, 5-6 -> 3x2."""
    if k <= 0:
        return (0, 0)
    if w > 0 and h > 0:
        best = None
        for rows in range(1, k + 1):
            cols = -(-k // rows)
            if (rows - 1) * cols >= k:          # a whole empty row: skip
                continue
            tw, th = w / cols, h / rows
            pic = min(tw, th * aspect)           # width of the camera picture that fits
            score = (round(pic, 3), -(rows * cols - k))
            if best is None or score > best[0]:
                best = (score, (rows, cols))
        return best[1]
    if k == 1:
        return (1, 1)
    if k == 2:
        return (1, 2)
    if k <= 4:
        return (2, 2)
    if k <= 6:
        return (2, 3)
    return (3, 3)


def subdivide_grid(rect, k: int, gap: int = 8, pad: int = 8, top: int = 0) -> list:
    """Split ``rect`` into k equal tiles (row-major), shaped to the rect by grid_dims.

    ``top`` reserves space for a title. Returns a list of k (x, y, w, h)."""
    if not k:
        return []
    x, y, w, h = rect
    x, y, w, h = x + pad, y + pad + top, w - 2 * pad, h - 2 * pad - top
    rows, cols = grid_dims(k, w, h)
    tw = (w - gap * (cols - 1)) / cols
    th = (h - gap * (rows - 1)) / rows
    out = []
    for i in range(k):
        r, c = divmod(i, cols)
        out.append((int(round(x + c * (tw + gap))), int(round(y + r * (th + gap))),
                    int(tw), int(th)))
    return out


def opponent_tile_rects(layout: Layout, k: int, gap=8) -> list:
    """Where each of k opponents is drawn: [(slot_index 1..k, rect, detached), ...].

    Opponent i uses ``opponent_slot_i`` if that area is enabled (detached);
    all others are tiled inside ``opponent_matrix_area``."""
    attached = [i for i in range(1, k + 1)
                if not layout.areas.get(f"opponent_slot_{i}", UIArea("x", 0, 0, 1, 1, enabled=False)).enabled]
    tiles = iter(subdivide_grid(layout.get("opponent_matrix_area").rect, len(attached), gap, top=22))
    out = []
    for i in range(1, k + 1):
        if i in attached:
            out.append((i, next(tiles), False))
        else:
            out.append((i, layout.get(f"opponent_slot_{i}").rect, True))
    return out


class LayoutEditor:
    """Drag-and-drop editor for a Layout. Toggle with ``.toggle()``.

    Mouse: centre handle / body = move, bottom-right handle = resize.
    Keys (call ``handle_key``): G grid snap on/off.
    Toolbar buttons: Save Layout, Reset Default, Exit Edit Mode.
    ``on_right_click(fn)`` - fn(x, y) is called on right-click (e.g. detach tiles).
    """
    HANDLE = 16

    def __init__(self, layout: Layout, theme="CYBER_DARK", grid=10, on_change=None):
        self.layout, self.theme = layout, get_theme(theme)
        self.grid, self.snap, self.active = grid, True, False
        self.on_change = on_change
        self.status, self._status_t = "", 0.0
        self._drag = None                 # (area, mode, start_mouse, start_rect)
        self._hover = None
        self.right_click_handlers: list[Callable] = []
        self._buttons_ui = UIManager(theme)
        bx = layout.canvas_size[0] // 2 - 255
        for i, (wid, label, fn, color) in enumerate((
                ("save", "Save Layout", self.save, "#3DDC84"),
                ("reset", "Reset Default", self.reset, "#FEC43C"),
                ("exit", "Exit Edit Mode", self.toggle, "#FF3B4E"))):
            self._buttons_ui.add(UIButton(f"edit_{wid}", label, rect=(bx + i * 172, 10, 164, 38),
                                          shape="pill", colors={"outline": color},
                                          hover_effects=Effects(glow_color=color, glow_radius=14),
                                          on_click=lambda b, f=fn: f(), font_scale=0.5, z=1000))
        self._buttons_ui.add(UIButton("edit_snap", "Snap 10px", rect=(bx + 3 * 172, 10, 120, 38),
                                      shape="pill", toggle=True, font_scale=0.45, z=1000,
                                      on_click=lambda b: self._set_snap(b.on)))
        self._buttons_ui.get("edit_snap").on = True

    # -- actions
    def toggle(self):
        self.active = not self.active
        self._drag = None

    def _set_snap(self, on):
        self.snap = on

    def _say(self, msg):
        self.status, self._status_t = msg, time.perf_counter()

    def save(self):
        p = self.layout.save()
        self._say(f"Saved {p.name}")

    def reset(self):
        self.layout.reset()
        self._say("Default layout restored (not saved yet)")
        if self.on_change:
            self.on_change()

    def on_right_click(self, fn):
        self.right_click_handlers.append(fn)

    def handle_key(self, key) -> bool:
        if key in (ord("g"), ord("G")):
            self.snap = not self.snap
            self._buttons_ui.get("edit_snap").on = self.snap
            return True
        return False

    # -- geometry
    def _snap(self, v):
        return int(round(v / self.grid) * self.grid) if self.snap else int(v)

    def _handles(self, a: UIArea):
        hs = self.HANDLE
        return ((a.x + a.w // 2 - hs // 2, a.y + a.h // 2 - hs // 2, hs, hs),
                (a.x + a.w - hs, a.y + a.h - hs, hs, hs))

    @staticmethod
    def _in(rect, x, y):
        return rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]

    def area_at(self, x, y):
        """(area, mode) under the mouse; mode is 'resize' or 'move'."""
        areas = self.layout.editable()
        for a in reversed(areas):                      # handles take priority
            center, corner = self._handles(a)
            if a.resizable and self._in(corner, x, y):
                return a, "resize"
            if self._in(center, x, y):
                return a, "move"
        for a in reversed(areas):
            if a.contains(x, y):
                return a, "move"
        return None, None

    def handle_mouse(self, event, x, y, flags=0) -> bool:
        if not self.active:
            return False
        if self._buttons_ui.widget_at(x, y) is not None or self._buttons_ui._pressed is not None:
            self._buttons_ui.handle_mouse(event, x, y, flags)
            return True
        self._buttons_ui.handle_mouse(cv2.EVENT_MOUSEMOVE, -1, -1)    # clear hover
        if event == cv2.EVENT_LBUTTONDOWN:
            a, mode = self.area_at(x, y)
            if a is not None:
                self._drag = (a, mode, (x, y), a.rect)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self._drag:
                a, mode, (mx, my), (rx, ry, rw, rh) = self._drag
                dx, dy = x - mx, y - my
                W, H = self.layout.canvas_size
                if mode == "move":
                    nx = min(max(self._snap(rx + dx), 0), W - rw)
                    ny = min(max(self._snap(ry + dy), 0), H - rh)
                    a.set_rect((nx, ny, rw, rh))
                else:
                    a.set_rect((rx, ry, min(self._snap(rw + dx), W - rx), min(self._snap(rh + dy), H - ry)))
                if self.on_change:
                    self.on_change()
            else:
                self._hover = self.area_at(x, y)[0]
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            for fn in self.right_click_handlers:
                fn(x, y)
        return True

    # -- drawing
    def draw(self, canvas, t=None):
        W, H = logical_size(canvas)
        if self.snap:          # faint grid
            grid = canvas.copy()
            ph, pw = canvas.shape[:2]
            for gx in range(0, W, self.grid * 4):
                cv2.line(grid, (px(gx), 0), (px(gx), ph), (70, 70, 70), 1)
            for gy in range(0, H, self.grid * 4):
                cv2.line(grid, (0, px(gy)), (pw, px(gy)), (70, 70, 70), 1)
            cv2.addWeighted(grid, 0.35, canvas, 0.65, 0, canvas)
        active = self._drag[0] if self._drag else self._hover
        for a in self.layout.editable():
            hot = a is active
            col = self.theme.accent if hot else self.theme.warn
            draw_dashed_rect(canvas, a.rect, col, thickness=2 if hot else 1)
            center, corner = self._handles(a)
            draw_shape(canvas, "circle", center, col, outline="#000000", outline_width=1)
            if a.resizable:
                draw_shape(canvas, "rect", corner, col, outline="#000000", outline_width=1)
            draw_text(canvas, a.name, (a.x + 6, a.y + 4), scale=0.42, color=col)
            if hot:
                tip = f"({a.x}, {a.y}, {a.w}, {a.h})"
                tw, th = text_size(tip, 0.45)
                tx, ty = min(a.x + a.w // 2 + 14, W - tw - 20), a.y + a.h // 2 + 12
                draw_shape(canvas, "rounded_rect", (tx, ty, tw + 14, th + 10), "#000000",
                           border_radius=6, effects=Effects(alpha=0.8))
                draw_text(canvas, tip, (tx + 7, ty + 5), scale=0.45, color="#FFFFFF")
        bar = (W // 2 - 270, 4, 680, 50)
        draw_shape(canvas, "rounded_rect", bar, "#000000", border_radius=14,
                   effects=Effects(alpha=0.6))
        self._buttons_ui.draw(canvas, t)
        msg = self.status if time.perf_counter() - self._status_t < 3 else \
            "LAYOUT EDIT: drag centre to move, corner to resize, G snap, right-click tile = detach"
        draw_text(canvas, msg, (W // 2, 62), scale=0.45, color=self.theme.warn, anchor="midtop")


# =============================================================================
# === SECTION 6: DEVELOPER COOKBOOK & CLEAR EXAMPLES ===
# =============================================================================
COOKBOOK = r'''
RECIPE 1 - a glowing pill button with an on_click handler
-----------------------------------------------------------
    import cv2, numpy as np
    from ui_toolkit import UIManager, UIButton, Effects

    ui = UIManager(theme="NEON_ARCADE")
    cv2.namedWindow("demo"); ui.attach("demo")

    def shout(btn):
        print("you clicked", btn.id)

    ui.add(UIButton("hello", "HELLO", rect=(40, 40, 200, 52), shape="pill", icon="*",
                    colors={"normal": "#F15BB5", "hover": "#FF7CCB", "text": "#120024"},
                    effects=Effects(glow_color="#F15BB5", glow_radius=14, pulse_speed=1.2),
                    hover_effects=Effects(glow_radius=24, glow_intensity=1.6),
                    on_click=shout))
    while cv2.waitKey(16) != 27:
        frame = np.zeros((300, 400, 3), np.uint8)
        ui.draw(frame); cv2.imshow("demo", frame)

RECIPE 2 - a new player area / HUD panel with gradient fill and drop shadow
---------------------------------------------------------------------------
    from ui_toolkit import Layout, UIArea, UILabel

    layout = Layout.load("layout_config.json")
    layout.add(UIArea("stats_panel", 900, 40, 340, 160, title="STATS",
                      gradient=("#1A2235", "#3A1C71", "vertical"), fill_alpha=0.9,
                      effects={"shadow_alpha": 0.6, "shadow_blur": 14, "shadow_offset": [0, 8]}))
    ui = UIManager(layout=layout)
    ui.add(UILabel("kills", "KOs: 0", anchor=("stats_panel", 20, 40),
                   scale=0.8, color="#FEE440"))
    # each frame:   layout.get("stats_panel").draw(frame);  ui.draw(frame)
    # the label follows the panel when you move it in the editor.

RECIPE 3 - move / resize player areas
-------------------------------------
    # in code:
    layout.get("local_player_area").set_rect((10, 70, 820, 600))
    layout.get("opponent_slot_1").enabled = True          # detach opponent 1 ...
    layout.get("opponent_slot_1").set_rect((1000, 500, 260, 200))   # ... and place it
    layout.save()                                         # -> layout_config.json
    # with the mouse:
    editor = LayoutEditor(layout); ui.editor = editor
    editor.toggle()       # bind to F2; then drag centre handles / corner handles,
                          # and click "Save Layout" in the floating toolbar.

RECIPE 4 - shapes & effects directly on a frame
-----------------------------------------------
    draw_shape(frame, "polygon", (20, 20, 80, 80), "#FEE440", sides=6)            # hexagon
    draw_shape(frame, "diamond", (120, 20, 60, 80), None, outline="#00F5D4", outline_width=3)
    draw_shape(frame, "rounded_rect", (20, 120, 300, 120),
               create_linear_gradient(300, 120, "#00BBF9", "#9B5DE5", "diagonal"),
               border_radius=20, effects=GLASS.with_(shadow_alpha=.5, shadow_blur=12))
    draw_radial_ring(frame, (420, 80), 50, 10, 0.66, "#3DDC84", "#25304A")
    draw_progress_bar(frame, (20, 260, 300, 18), 0.4, "#FF3B4E", color_end="#3DDC84", segments=10)
    hit = Flash(0.5, "#FF3B4E"); hit.trigger()   ...   flash_screen(frame, hit.color, hit.alpha(), border=30)
'''

KEY_F2 = {0x710000, 0xFFBF}   # F2 as returned by cv2.waitKeyEx on Windows / Linux (GTK)
KEY_ESC, KEY_TAB = 27, 9


def is_f2(key: int) -> bool:
    return key in KEY_F2


def run_sandbox(layout_path="layout_config.json"):
    """Interactive playground + standalone layout editor (``python ui_toolkit.py``).

    Keys: E/F2 edit layout | T theme | +/- opponents (1-9) | ESC quit.
    Right-click an opponent tile while editing to detach / re-attach it.
    """
    win = "ui_toolkit sandbox"
    layout = Layout.load(layout_path)
    theme_names = list(THEMES)
    state = {"theme": 0, "k": 5, "clicks": 0}
    ui = UIManager(theme_names[0], layout)
    editor = LayoutEditor(layout)
    ui.editor = editor
    hit = Flash(0.5, "#FF3B4E")

    # demo panel (RECIPE 2) - persist=False keeps it out of layout_config.json
    if "sandbox_demo_panel" not in layout.areas:
        layout.add(UIArea("sandbox_demo_panel", 40, 110, 330, 230, title="DEMO PANEL",
                          gradient=("#1A2235", "#3A1C71", "vertical"), fill_alpha=0.9,
                          effects={"shadow_alpha": 0.6, "shadow_blur": 14, "shadow_offset": [0, 8]},
                          persist=False))

    def bump(_):
        state["clicks"] += 1
        hit.trigger()

    ui.add(UIButton("glow", "CLICK ME", size=(200, 50), anchor=("sandbox_demo_panel", 20, 40),
                    shape="pill", icon="*",
                    colors={"normal": "#F15BB5", "hover": "#FF7CCB", "text": "#120024"},
                    effects=Effects(glow_color="#F15BB5", glow_radius=14, pulse_speed=1.0,
                                    shadow_alpha=0.5, shadow_blur=10, shadow_offset=(0, 5)),
                    hover_effects=Effects(glow_radius=24, glow_intensity=1.6), on_click=bump,
                    tooltip="flashes the screen"))
    counter = ui.add(UILabel("count", "", pos=(0, 0), anchor=("sandbox_demo_panel", 20, 110),
                             scale=0.6, color="#FEE440"))
    hp = ui.add(UIProgressBar("hp", size=(290, 16), anchor=("sandbox_demo_panel", 20, 150),
                              color="#FF3B4E", color_end="#3DDC84"))
    seg = ui.add(UIProgressBar("seg", size=(290, 12), anchor=("sandbox_demo_panel", 20, 180),
                               segments=12, color="#00F5D4"))
    ring = UIRadialRing("ring", center=(0, 0), radius=48, thickness=10, label="A",
                        sublabel="hold 0.7s", effects=Effects(glow_color="#3DDC84", glow_radius=10))
    ring._rect = (0, 0, 96, 96)
    ring.anchor = ("local_player_area", 30, 40)
    ui.add(ring)
    for i, (shape, kw, col) in enumerate((("polygon", {"sides": 6}, "#FEE440"),
                                          ("polygon", {"sides": 8}, "#00BBF9"),
                                          ("diamond", {}, "#F15BB5"),
                                          ("pill", {}, "#9B5DE5"))):
        b = UIBadge(f"badge{i}", ["HEX", "OCT", "DIA", "#1/6"][i], size=(64 if i < 3 else 90, 56),
                    anchor=("local_player_area", 160 + i * 100, 50), shape=shape,
                    fill=col, text_color="#000000", **kw,
                    effects=Effects(shadow_alpha=0.5, shadow_blur=8, shadow_offset=(0, 4)))
        ui.add(b)
    for i, name in enumerate(("Start Match", "Target: Random", "Edit Layout (F2)")):
        ui.add(UIButton(f"tb{i}", name, size=(220, 44), anchor=("toolbar_area", 8 + i * 236, 8),
                        on_click=(lambda b: editor.toggle()) if i == 2 else None))

    def detach(x, y):
        for idx, rect, detached in opponent_tile_rects(layout, state["k"]):
            if rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]:
                slot = layout.get(f"opponent_slot_{idx}")
                slot.enabled = not detached
                if slot.enabled:
                    slot.set_rect(rect)
                editor._say(f"opponent {idx} {'detached' if slot.enabled else 're-attached'}")
                return

    editor.on_right_click(detach)
    enable_hidpi(layout.canvas_size)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, px(layout.canvas_size[0]), px(layout.canvas_size[1]))
    ui.attach(win)
    W, H = layout.canvas_size
    bg_cache = {}
    t0 = time.perf_counter()
    fps, last = 0.0, t0
    while True:
        now = time.perf_counter()
        t = now - t0
        th = THEMES[theme_names[state["theme"]]]
        ui.theme = th
        if th.name not in bg_cache:
            bg_cache[th.name] = create_radial_gradient(px(W), px(H), th.bg2, th.bg,
                                                       center=(px(W) * .3, px(H) * .2))
        frame = bg_cache[th.name].copy()
        # fake "camera" in the local player area
        lp = layout.get("local_player_area")
        cam = create_linear_gradient(lp.w, lp.h, "#203040", "#101820", "diagonal")
        cv2.circle(cam, (int(lp.w * (.5 + .3 * math.sin(t))), lp.h // 2), 40, (90, 140, 160), -1)
        draw_shape(frame, lp.shape, lp.rect, cam, outline=th.accent, border_radius=lp.border_radius,
                   effects=Effects.from_dict(lp.effects))
        for name, a in layout.areas.items():
            if a.enabled and name not in ("local_player_area",) and not name.startswith("opponent_slot"):
                a.draw(frame, t)
        # opponents
        for idx, rect, detached in opponent_tile_rects(layout, state["k"]):
            fx = Effects(shadow_alpha=0.4, shadow_blur=8, shadow_offset=(0, 4))
            targeted = idx == 1 + int(t / 2) % state["k"]
            if targeted:
                fx = fx.with_(glow_color="#FF3B4E", glow_radius=14, pulse_speed=2.0)
            draw_shape(frame, "rounded_rect", rect,
                       create_linear_gradient(rect[2], rect[3], "#25304A", "#141B2D", "vertical"),
                       outline="#FF3B4E" if targeted else ("#9B5DE5" if detached else "#3A4664"),
                       effects=fx, border_radius=12, t=t)
            draw_text(frame, f"P{idx + 1}", (rect[0] + 8, rect[1] + 6), scale=0.5)
            draw_progress_bar(frame, (rect[0] + 8, rect[1] + rect[3] - 16, rect[2] - 16, 8),
                              0.5 + 0.5 * math.sin(t + idx), "#FF3B4E", color_end="#3DDC84")
        hp.value = 0.5 + 0.5 * math.sin(t * 0.7)
        seg.value = (t * 0.25) % 1.0
        ring.value = (t % 1.2) / 0.7
        ring.color = th.good if ring.value >= 1 else th.accent
        counter.text = f"clicked {state['clicks']}x"
        ui.draw(frame, t)
        flash_screen(frame, hit.color, hit.alpha(), border=40)
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
        last = now
        draw_text(frame, f"ui_toolkit sandbox  |  theme {th.name}  |  {fps:4.0f} fps  |  "
                         f"E/F2 edit  T theme  +/- opponents ({state['k']})  ESC quit",
                  (16, H - 12), scale=0.45, color=th.muted, anchor="bottomleft")
        cv2.imshow(win, frame)
        key = cv2.waitKeyEx(1)
        if key == KEY_ESC or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == -1:
            continue
        if editor.active and editor.handle_key(key & 0xFF):
            continue
        ch = key & 0xFF
        if is_f2(key) or ch in (ord("e"), ord("E")):
            editor.toggle()
        elif ch in (ord("t"), ord("T")):
            state["theme"] = (state["theme"] + 1) % len(theme_names)
        elif ch in (ord("+"), ord("=")):
            state["k"] = min(9, state["k"] + 1)
        elif ch in (ord("-"), ord("_")):
            state["k"] = max(1, state["k"] - 1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print(COOKBOOK)
    run_sandbox()
