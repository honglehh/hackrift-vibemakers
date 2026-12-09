"""ui_layout.py - movable / resizable screen areas and the visual layout editor (ui_toolkit part 2).

Split out of ``ui_toolkit.py`` (sections 5 and 6): ``UIArea``, ``Layout`` (saved to
``layout_config.json``), the opponent grids, ``LayoutEditor`` (F2), the developer cookbook and the
interactive sandbox. ``ui_toolkit`` still offers every name here (``ui.Layout``, ``ui.LayoutEditor``
...), so code that imports them from ``ui_toolkit`` keeps working.

    python ui/layout.py           # interactive sandbox / standalone layout editor
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import cv2
import config

from ui.toolkit import (THEMES, Effects, Flash, Rect, UIBadge, UIButton, UILabel, UIManager, UIProgressBar,
                        UIRadialRing, create_linear_gradient, create_radial_gradient, draw_dashed_rect,
                        draw_progress_bar, draw_shape, draw_text, enable_hidpi, flash_screen, get_theme,
                        logical_size, px, text_size)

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

        layout = Layout.load(str(config.LAYOUT_PATH))   # missing file/keys -> defaults
        layout.get("local_player_area").set_rect((10, 10, 800, 600))
        layout.save()
    """

    def __init__(self, areas=None, path=str(config.LAYOUT_PATH), canvas_size=DEFAULT_CANVAS):
        self.canvas_size = tuple(canvas_size)
        self.path = Path(path)
        self.areas: dict[str, UIArea] = areas if areas is not None else default_areas(canvas_size)

    @classmethod
    def load(cls, path=str(config.LAYOUT_PATH), canvas_size=DEFAULT_CANVAS) -> "Layout":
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
    from ui.toolkit import UIManager, UIButton, Effects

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
    from ui.toolkit import Layout, UIArea, UILabel

    layout = Layout.load(str(config.LAYOUT_PATH))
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


def run_sandbox(layout_path=str(config.LAYOUT_PATH)):
    """Interactive playground + standalone layout editor (``python ui/toolkit.py``).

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
