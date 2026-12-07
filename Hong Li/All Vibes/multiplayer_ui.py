"""Battle Royale HUD - rendered entirely with ui_toolkit (OpenCV window).

Pieces:
  * ``LocalClient``  - same interface as ``network_client.NetworkClient`` but runs a
                       ``server.Room`` in-process (solo mode / offline practice with bots).
  * ``Speller``      - the hold-to-confirm spelling logic (static letters + J/Z motion),
                       shared by both modes.
  * ``BattleHUD``    - layout, buttons, local player stage, opponent matrix, targeting.
  * ``run(...)``     - the main loop used by ``main.py``.

Controls: S / Start Match button | TAB cycle target | 1-9 target opponent N |
          click a tile = target it | R / L / A target mode random / lowest / attackers |
          F2 layout editor (right-click a tile there to detach it) | ESC quit
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import config
import ui_toolkit as ui
from asl import db
from asl.features import HAND_CONNECTIONS

WINDOW = "ASL Battle Royale"
MODE_LABELS = {"random": "Random", "lowest": "Lowest HP", "attackers": "Attackers",
               "player": "Manual"}


# ----------------------------------------------------------------------------- offline client
class LocalClient:
    """In-process stand-in for NetworkClient: owns a server.Room, no sockets."""

    def __init__(self, name="You", bots=0, bot_speed=1.0):
        import server
        self._server = server
        self.room_obj = server.Room(bots=bots, bot_speed=bot_speed,
                                    poses=server.load_canonical_poses())
        self.player_id = self.room_obj.add_player(name).id
        self.status = "offline"
        self._last = time.monotonic()
        self._seq = 0
        self._snapshot = None

    def start(self):
        return self

    def stop(self, timeout=0):
        pass

    @property
    def connected(self):
        return True

    def update_telemetry(self, frame=None, **fields):
        p = self.room_obj.players.get(self.player_id)
        if p is not None:
            p.detected_sign = fields.get("detected_sign")

    def send_letter(self, word_index, step_index):
        self.room_obj.submit_letter(self.player_id, word_index, step_index, time.monotonic())
        self._snapshot = None                  # refresh the view right away

    def request_start(self):
        self.room_obj.start(time.monotonic())
        self._snapshot = None

    def set_target(self, mode=None, target_id=None):
        self.room_obj.set_target(self.player_id, mode, target_id, time.monotonic())
        self._snapshot = None

    def room(self):
        now = time.monotonic()
        if self._snapshot is not None and now - self._last < 1 / 15:
            return self._snapshot              # same object -> HUD reuses cached layers
        self.room_obj.tick(now, min(now - self._last, 0.25))
        self._last = now
        snap = self.room_obj.snapshot(now, include_thumbs=False)
        for p in snap["players"]:
            p["thumb_img"] = None
        self._snapshot = snap
        return snap

    def pop_events(self):
        if self._snapshot is None:
            return []
        new = [e for e in self._snapshot["events"] if e["seq"] > self._seq]
        if new:
            self._seq = new[-1]["seq"]
        return new


# ----------------------------------------------------------------------------- spelling
class Speller:
    """Hold a static sign for config.HOLD_SECONDS (or perform J/Z) to confirm a letter."""

    def __init__(self, signs: dict):
        self.signs = signs
        self.word_index, self.seq, self.step = -1, [], 0
        self.hold, self.cooldown_until, self.last_t = 0.0, 0.0, None
        self.letter_started = time.perf_counter()

    def set_word(self, word_index, seq, step, now):
        self.word_index, self.seq, self.step = word_index, list(seq), step
        self.hold, self.last_t, self.letter_started = 0.0, None, now

    @property
    def target(self):
        return self.seq[self.step] if 0 <= self.step < len(self.seq) else None

    def advance(self, now):
        self.step += 1
        self.hold = 0.0
        self.cooldown_until = now + config.COOLDOWN_SECONDS
        self.letter_started = now

    def update(self, snap, dyn_events, now) -> bool:
        """True when the current target letter has just been confirmed."""
        target = self.target
        if target is None or snap is None or now < self.cooldown_until:
            self.hold = 0.0
            return False
        sign = self.signs.get(target)
        if sign and sign.motion_type == "dynamic":
            return any(ev.letter == target for ev in dyn_events)
        if self.last_t == snap["t"]:
            return False
        dt = 0.0 if self.last_t is None else min(snap["t"] - self.last_t, 0.1)
        self.last_t = snap["t"]
        pred = snap["pred"]
        self.hold = self.hold + dt if (pred is not None and pred.label == target) else 0.0
        return self.hold >= config.HOLD_SECONDS

    @property
    def progress(self):
        return min(1.0, self.hold / config.HOLD_SECONDS)


# ----------------------------------------------------------------------------- drawing helpers
def draw_word(canvas, seq, step, center, scale, th, done_color=None, max_width=None):
    """Letters of a word; finished ones green, the active one in an accent pill."""
    if not seq:
        return
    font, thick = ui.FONT_BOLD, max(1, int(scale * 1.6))
    sizes = [ui.text_size(c, scale, thick, font) for c in seq]
    gap = int(10 * scale) + 4
    total = sum(w for w, _ in sizes) + gap * (len(seq) - 1)
    if max_width and total > max_width:
        return draw_word(canvas, seq, step, center, scale * max_width / total, th, done_color)
    x = center[0] - total / 2
    for i, (c, (w, h)) in enumerate(zip(seq, sizes)):
        cx = x + w / 2
        if i == step:
            pad = int(8 * scale) + 3
            ui.draw_shape(canvas, "rounded_rect", (int(x - pad), int(center[1] - h / 2 - pad),
                                                   int(w + 2 * pad), int(h + 2 * pad)),
                          th.accent, border_radius=int(6 + 4 * scale),
                          effects=ui.Effects(glow_color=th.accent, glow_radius=int(8 + 6 * scale),
                                             glow_intensity=0.9))
            col = th.bg
        elif i < step:
            col = done_color or th.good
        else:
            col = th.muted
        ui.draw_text(canvas, c, (cx, center[1]), scale=scale, color=col, thickness=thick,
                     anchor="center", font=font, shadow=i != step)
        x += w + gap


def draw_bot_skeleton(canvas, rect, pts, color="#00F5D4"):
    """Draw a 21-point normalised hand (server skeleton) fitted into rect."""
    if not pts or len(pts) != 21:
        return
    a = np.asarray(pts, dtype=np.float32)
    lo, hi = a.min(0), a.max(0)
    S = ui.render_scale()
    x, y, w, h = (v * S for v in rect)                 # logical -> canvas pixels
    s = 0.8 * min(w / max(hi[0] - lo[0], 1e-3), h / max(hi[1] - lo[1], 1e-3))
    c = (lo + hi) / 2
    pts_px = np.round(((a - c) * s + (x + w / 2, y + h / 2)) * 16).astype(np.int32)  # 4-bit subpixel
    bgr = ui.parse_color(color)
    lw = max(2, int(min(w, h) / 45))
    for i, j in HAND_CONNECTIONS:
        cv2.line(canvas, tuple(pts_px[i]), tuple(pts_px[j]), bgr, lw, cv2.LINE_AA, shift=4)
    for p in pts_px:
        cv2.circle(canvas, tuple(p), (lw + 1) * 16, (255, 255, 255), -1, cv2.LINE_AA, shift=4)


def tile_order(players: list, me_id) -> list:
    """Opponents in a stable order (join order), max 9."""
    others = [p for p in players if p["player_id"] != me_id]
    others.sort(key=lambda p: int(p["player_id"][1:]) if p["player_id"][1:].isdigit() else 0)
    return others[:9]


# ----------------------------------------------------------------------------- the HUD
class BattleHUD:
    def __init__(self, client, signs, *, layout_path="layout_config.json", theme="CYBER_DARK",
                 mode="battle"):
        self.client, self.signs, self.mode = client, signs, mode
        self.layout = ui.Layout.load(layout_path)
        self.theme = ui.get_theme(theme)
        self.ui = ui.UIManager(self.theme, self.layout)
        self.editor = ui.LayoutEditor(self.layout, self.theme)
        self.ui.editor = self.editor
        self.editor.on_right_click(self._detach_tile)
        self.speller = Speller(signs)
        self.pending = None              # ((word_index, step_index), sent_at)
        self.hit_flash = ui.Flash(0.45, self.theme.bad, peak=0.55)
        self.tile_flash: dict = {}       # player_id -> Flash
        self.banner = ("", self.theme.text, 0.0)
        self.tiles: list = []            # [(player dict, rect)] from the last draw
        self.room = None
        self.quit = False
        self._bg, self._bg_key = None, None
        self._opp_layer, self._opp_key = None, None
        self._build_buttons()
        self.ui.on_background_click(self._click_tile)

    # -- widgets
    def _build_buttons(self):
        th = self.theme
        fx = ui.Effects(shadow_alpha=0.5, shadow_blur=8, shadow_offset=(0, 4))
        self.ui.add(ui.UIButton("start", "Start Match", size=(200, 44), anchor=("toolbar_area", 8, 8),
                                shape="pill", icon=">", effects=fx,
                                colors={"normal": th.good, "hover": ui.mix(th.good, "#FFFFFF", .25),
                                        "text": th.bg},
                                hover_effects=ui.Effects(glow_color=th.good, glow_radius=16),
                                on_click=lambda b: self.client.request_start(),
                                tooltip="S - start (or restart) the match for everyone"))
        self.ui.add(ui.UIButton("mode", "Target: Random", size=(220, 44),
                                anchor=("toolbar_area", 222, 8), shape="pill", effects=fx,
                                on_click=lambda b: self.cycle_mode(),
                                tooltip="cycle Random / Lowest HP / Attackers"))
        self.ui.add(ui.UIButton("edit", "Edit Layout (F2)", size=(200, 44),
                                anchor=("toolbar_area", 456, 8), shape="pill", effects=fx,
                                on_click=lambda b: self.editor.toggle()))
        for i, m in enumerate(("random", "lowest", "attackers")):
            self.ui.add(ui.UIButton(f"tm_{m}", MODE_LABELS[m], size=(146, 40),
                                    anchor=("target_controls_area", 6 + i * 154, 10),
                                    shape="rounded_rect", toggle=True, effects=fx, font_scale=0.5,
                                    colors={"pressed": th.bad, "text": th.text},
                                    on_click=lambda b, m=m: self.client.set_target(mode=m)))

    # -- room helpers
    def me(self):
        if not self.room or not self.client.player_id:
            return None
        return next((p for p in self.room["players"] if p["player_id"] == self.client.player_id), None)

    def cycle_mode(self):
        me = self.me()
        order = ["random", "lowest", "attackers"]
        cur = me["target_mode"] if me else "random"
        nxt = order[(order.index(cur) + 1) % 3] if cur in order else "random"
        self.client.set_target(mode=nxt)

    def target_index(self, n: int):
        """Keys 1-9: target the n-th opponent tile."""
        opp = tile_order(self.room["players"], self.client.player_id) if self.room else []
        if 1 <= n <= len(opp) and opp[n - 1]["alive"]:
            self.client.set_target(target_id=opp[n - 1]["player_id"])

    def cycle_target(self):
        opp = [p for p in tile_order(self.room["players"], self.client.player_id)
               if p["alive"]] if self.room else []
        me = self.me()
        if not opp or not me:
            return
        ids = [p["player_id"] for p in opp]
        i = ids.index(me["target_id"]) + 1 if me["target_id"] in ids else 0
        self.client.set_target(target_id=ids[i % len(ids)])

    def _click_tile(self, x, y):
        for p, (rx, ry, rw, rh) in self.tiles:
            if rx <= x < rx + rw and ry <= y < ry + rh and p["alive"]:
                self.client.set_target(target_id=p["player_id"])
                return

    def _detach_tile(self, x, y):
        for idx, (_, rect) in enumerate(self.tiles, start=1):
            if rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]:
                slot = self.layout.get(f"opponent_slot_{idx}")
                slot.enabled = not slot.enabled
                if slot.enabled:
                    slot.set_rect(rect)
                self.editor._say(f"opponent {idx} {'detached' if slot.enabled else 're-attached'}")
                return

    # -- per frame logic
    def update(self, snap, dyn_events, worker, now):
        self.room = self.client.room()
        for ev in self.client.pop_events():
            self._on_event(ev, now)
        me = self.me()
        playing = (me is not None and me["alive"] and self.room["state"] == "ACTIVE"
                   and self.room["countdown"] <= 0)
        if me is not None:
            w, s, seq = me["word_index"], me["step_index"], me["sequence"]
            pend = self.pending
            if pend and pend[0] == (w, s) and now - pend[1] < 1.5:
                pass                                   # server hasn't caught up yet
            elif (w, s) != (self.speller.word_index, self.speller.step) or seq != self.speller.seq:
                self.speller.set_word(w, seq, s, now)
                self.pending = None
        if playing and self.speller.update(snap, dyn_events, now):
            w, s = self.speller.word_index, self.speller.step
            self.client.send_letter(w, s)
            self.pending = ((w, s), now)
            self.speller.advance(now)
        tgt = self.speller.target if playing else None
        if worker is not None:
            worker.trail_letter = tgt if tgt in ("J", "Z") else None
        # telemetry (overwrite slot - cheap)
        pred = snap["pred"] if snap else None
        fields = {"detected_sign": pred.label if pred is not None else None}
        if me is not None:
            fields.update(player_id=me["player_id"], name=me["name"], hp=me["hp"],
                          score=me["score"], current_word=me["current_word"],
                          step_index=self.speller.step, alive=me["alive"],
                          target_id=me["target_id"])
        frame = cv2.cvtColor(snap["frame"], cv2.COLOR_RGB2BGR) if snap else None
        self.client.update_telemetry(frame=frame, **fields)

    def _on_event(self, ev, now):
        me = self.client.player_id
        names = {p["player_id"]: p["name"] for p in (self.room or {}).get("players", [])}
        th = self.theme
        if ev["type"] == "attack":
            if ev["to"] == me:
                self.hit_flash.trigger(th.bad, now)
                self.banner = (f"HIT by {names.get(ev['from'], '?')}  -{ev['damage']:g}s", th.bad, now + 1.4)
            elif ev["from"] == me:
                self.tile_flash.setdefault(ev["to"], ui.Flash(0.6, th.bad, peak=0.7)).trigger(now=now)
                self.banner = (f"ATTACK -> {names.get(ev['to'], '?')}", th.good, now + 1.2)
            else:
                self.tile_flash.setdefault(ev["to"], ui.Flash(0.5, th.warn, peak=0.5)).trigger(now=now)
        elif ev["type"] == "ko":
            if ev["player"] == me:
                self.banner = (f"K.O.  -  you placed #{ev['rank']}", th.bad, now + 3.0)
            elif ev.get("by") == me:
                self.banner = (f"You KO'd {names.get(ev['player'], '?')}!", th.warn, now + 1.8)
        elif ev["type"] == "start":
            self.banner = ("GET READY", th.accent, now + 1.0)
            self.pending = None

    # -- drawing
    def _static_layer(self, H, W, tile_rects):
        """Background, panels, drop shadows and empty tile cards change only when the
        layout / theme / opponent count changes, so they are rendered once and cached."""
        areas = self.layout.areas
        key = (H, W, self.theme.name, tuple(tile_rects),
               tuple((n, a.rect, a.enabled) for n, a in areas.items()))
        if key == self._bg_key:
            return self._bg
        th = self.theme
        img = ui.create_radial_gradient(W, H, th.bg2, th.bg, center=(W * .3, H * .2))
        for name in ("opponent_matrix_area", "toolbar_area", "target_controls_area"):
            if name in areas and areas[name].enabled:
                areas[name].draw(img, 0.0)
        lp = areas["local_player_area"]
        fx = ui.Effects.from_dict(lp.effects)
        if fx.shadow_alpha > 0:                 # shadow only (fill=None); camera goes on top
            ui.draw_shape(img, lp.shape, lp.rect, None, border_radius=lp.border_radius,
                          effects=ui.Effects(shadow_alpha=fx.shadow_alpha, shadow_blur=fx.shadow_blur,
                                             shadow_offset=fx.shadow_offset,
                                             shadow_color=fx.shadow_color))
        for rect in tile_rects:
            ui.draw_shape(img, "rounded_rect", rect,
                          ui.create_linear_gradient(rect[2], rect[3], th.panel_hi, th.panel, "vertical"),
                          outline="#3A4664", outline_width=1, border_radius=12,
                          effects=ui.Effects(shadow_alpha=0.45, shadow_blur=8, shadow_offset=(0, 4)))
        self._bg, self._bg_key = img, key
        return img

    def draw(self, canvas, snap, worker_error, now):
        th = self.theme
        H, W = canvas.shape[:2]
        opp = tile_order(self.room["players"], self.client.player_id) if self.room else []
        rects = ui.opponent_tile_rects(self.layout, len(opp))
        static = self._static_layer(H, W, [r for _, r, _ in rects])
        # Opponent tiles only change when a new room snapshot arrives (~12-15 Hz),
        # so they are rendered into a cached layer; flashes force a redraw.
        me = self.me()
        flashing = any(f.alpha(now) > 0 for f in self.tile_flash.values())
        key = (self._bg_key, id(self.room), me["target_id"] if me else None,
               now if flashing else None)
        if key != self._opp_key:
            self._opp_layer = static.copy()
            self._draw_opponents(self._opp_layer, now)
            self._opp_key = key
        canvas[:] = self._opp_layer
        self._draw_target_glow(canvas, now)
        self._draw_header(canvas)
        self._draw_local(canvas, snap, worker_error, now)
        mode = me["target_mode"] if me else "random"
        self.ui.get("mode").text = f"Target: {MODE_LABELS.get(mode, mode)}"
        for m in ("random", "lowest", "attackers"):
            self.ui.get(f"tm_{m}").on = mode == m
        state = self.room["state"] if self.room else "WAITING"
        self.ui.get("start").text = "Restart" if state == "FINISHED" else "Start Match"
        self.ui.get("start").enabled = state != "ACTIVE"
        self.ui.draw(canvas, now)
        a = self.hit_flash.alpha(now)
        if a > 0:
            ui.flash_screen(canvas, th.bad, a, rect=self.layout.get("local_player_area").rect, border=36)

    def _draw_header(self, canvas):
        th = self.theme
        ui.draw_text(canvas, "SIGN OFF  |  BATTLE ROYALE", (20, 22), scale=0.9, color=th.accent,
                     thickness=2, font=ui.FONT_BOLD)
        r = self.room
        status = getattr(self.client, "status", "")
        if r:
            info = f"match {r['match']}  |  {r['state'].upper()}  |  {r['alive_count']}/{r['total']} alive"
        else:
            info = f"server: {status}"
        if self.mode == "solo":
            info += "  |  offline"
        if getattr(self, "host_info", None):
            info = f"{self.host_info}   |   {info}"
        ui.draw_text(canvas, info, (1260, 30), scale=0.5, color=th.muted, anchor="topright")

    def _draw_local(self, canvas, snap, worker_error, now):
        th = self.theme
        area = self.layout.get("local_player_area")
        x, y, w, h = area.rect
        if snap is not None:
            cam = ui.fit_image(cv2.cvtColor(snap["frame"], cv2.COLOR_RGB2BGR), ui.px(w), ui.px(h),
                               "cover")
        else:
            cam = ui.create_linear_gradient(w, h, "#203040", "#101820", "diagonal")
        ui.draw_shape(canvas, area.shape, area.rect, cam, outline=area.outline,   # shadow is cached
                      outline_width=area.outline_width, border_radius=area.border_radius,
                      effects=ui.Effects.from_dict(area.effects).with_(shadow_alpha=0), t=now)
        if worker_error:
            ui.draw_text(canvas, "Camera / tracker error", (x + w / 2, y + h / 2 - 20), scale=0.8,
                         color=th.bad, anchor="center")
            ui.draw_text(canvas, worker_error, (x + w / 2, y + h / 2 + 16), scale=0.45,
                         anchor="center", max_width=w - 30)
        elif snap is None:
            ui.draw_text(canvas, "Starting camera + hand tracker...", (x + w / 2, y + h / 2),
                         scale=0.7, anchor="center")
        me = self.me()
        r = self.room
        # HP bar (top) - 20 s max shown as full
        if me is not None:
            hp = me["hp"]
            frac = min(1.0, hp / r["rules"]["hp_start"]) if r else 0
            low = hp < 6 and me["alive"]
            fx = ui.Effects(glow_color=th.bad, glow_radius=12, pulse_speed=2.5) if low else None
            ui.draw_shape(canvas, "rounded_rect", (x + 12, y + 12, 330, 40), "#000000",
                          border_radius=12, effects=ui.Effects(alpha=0.55))
            ui.draw_progress_bar(canvas, (x + 22, y + 34, 310, 12), frac, th.bad,
                                 color_end=th.good, segments=20, effects=fx, t=now)
            ui.draw_text(canvas, f"HP {hp:4.1f}s", (x + 22, y + 17), scale=0.45, color=th.text)
            ui.draw_text(canvas, f"SCORE {me['score']}", (x + 332, y + 17), scale=0.45,
                         color=th.warn, anchor="topright")
            # rank badge (top right)
            rank = (f"{r['alive_count']}/{r['total']} LEFT" if me["alive"] else f"#{me['ko_rank']}")
            ui.draw_shape(canvas, "polygon", (x + w - 70, y + 12, 58, 58),
                          th.accent2 if me["alive"] else th.bad, sides=6,
                          effects=ui.Effects(shadow_alpha=0.5, shadow_blur=8, shadow_offset=(0, 4)))
            ui.draw_text(canvas, f"#{r['alive_count']}" if me["alive"] else f"#{me['ko_rank']}",
                         (x + w - 41, y + 41), scale=0.7, anchor="center", thickness=2,
                         font=ui.FONT_BOLD)
            ui.draw_text(canvas, rank, (x + w - 41, y + 76), scale=0.4, anchor="midtop",
                         color=th.muted)
            # who I'm targeting / who targets me
            names = {p["player_id"]: p["name"] for p in r["players"]}
            if me["alive"] and me["target_id"]:
                ui.draw_text(canvas, f"TARGET: {names.get(me['target_id'], '?')}",
                             (x + 22, y + 62), scale=0.45, color=th.bad)
            hunters = [p["name"] for p in r["players"]
                       if p["alive"] and p["target_id"] == me["player_id"]]
            if hunters:
                ui.draw_text(canvas, f"TARGETED BY {len(hunters)}: " + ", ".join(hunters[:3]),
                             (x + 22, y + 82), scale=0.42, color=th.warn)
        # word strip (bottom)
        sp = self.speller
        if me is not None and sp.seq:
            ui.draw_shape(canvas, "rounded_rect", (x + 12, y + h - 96, w - 24, 84), "#000000",
                          border_radius=16, effects=ui.Effects(alpha=0.6))
            draw_word(canvas, sp.seq, sp.step, (x + (w - 120) / 2, y + h - 54), 1.5, th,
                      max_width=w - 190)
            tgt = sp.target
            if tgt:
                cx, cy, rad = x + w - 62, y + h - 54, 34
                dyn = self.signs.get(tgt) and self.signs[tgt].motion_type == "dynamic"
                val = sp.progress
                if dyn and snap:
                    st, prog = snap["dyn_state"].get(tgt, ("idle", 0.0))
                    val = prog if st == "arming" else (1.0 if st == "drawing" else 0.0)
                ui.draw_radial_ring(canvas, (cx, cy), rad, 8, val,
                                    th.good if val >= 1 else th.accent, th.panel_hi,
                                    effects=ui.Effects(glow_color=th.good, glow_radius=8) if val > .5 else None)
                ui.draw_text(canvas, tgt, (cx, cy), scale=1.1, anchor="center", thickness=2,
                             font=ui.FONT_BOLD)
                if dyn and snap:
                    st = snap["dyn_state"].get(tgt, ("idle", 0))[0]
                    hint = {"idle": "point & hold still", "arming": "hold still...",
                            "drawing": f"draw the {tgt}!"}[st]
                    ui.draw_text(canvas, hint, (x + w / 2, y + h - 108), scale=0.5,
                                 anchor="midbottom", color=th.warn)
                elif now - sp.letter_started > config.STRUGGLE_SECONDS and self.signs.get(tgt):
                    ui.draw_text(canvas, "Tip: " + self.signs[tgt].coaching_tip,
                                 (x + w / 2, y + h - 108), scale=0.45, anchor="midbottom",
                                 color=th.warn, max_width=w - 40)
        # detected sign chip
        if snap is not None:
            pred = snap["pred"]
            lab = pred.label if pred is not None and pred.label else "-"
            ui.draw_text(canvas, f"seeing: {lab}", (x + 22, y + h - 112), scale=0.45,
                         color=th.muted, anchor="bottomleft", shadow=True)
        # centre overlays
        if r is not None:
            msg, col, sc = None, th.text, 1.2
            if r["state"] == "WAITING":
                msg, sc = "Waiting for players - press Start Match (S)", 0.75
            elif r["state"] == "ACTIVE" and r["countdown"] > 0:
                msg, col, sc = str(int(math.ceil(r["countdown"]))), th.accent, 3.5
            elif r["state"] == "FINISHED":
                win = next((p["name"] for p in r["players"] if p["player_id"] == r["winner_id"]), "nobody")
                msg = "YOU WIN!" if r["winner_id"] == self.client.player_id else f"Winner: {win}"
                col = th.warn
            elif me is not None and not me["alive"]:
                msg, col = f"K.O.  #{me['ko_rank']}  - spectating", th.bad
            if msg:
                tw, tth = ui.text_size(msg, sc, 3, ui.FONT_BOLD)
                ui.draw_shape(canvas, "rounded_rect", (int(x + w / 2 - tw / 2 - 24),
                                                       int(y + h / 2 - tth / 2 - 18), tw + 48, tth + 36),
                              "#000000", border_radius=18, effects=ui.Effects(alpha=0.6))
                ui.draw_text(canvas, msg, (x + w / 2, y + h / 2), scale=sc, color=col,
                             thickness=3, anchor="center", font=ui.FONT_BOLD)
        text, col, until = self.banner
        if now < until:
            ui.draw_text(canvas, text, (x + w / 2, y + 120), scale=0.9, color=col, thickness=2,
                         anchor="center", font=ui.FONT_BOLD)

    def _draw_opponents(self, canvas, now):
        th = self.theme
        self.tiles = []
        if not self.room:
            return
        opp = tile_order(self.room["players"], self.client.player_id)
        me = self.me()
        my_target = me["target_id"] if me else None
        rects = ui.opponent_tile_rects(self.layout, len(opp))
        if not opp:
            a = self.layout.get("opponent_matrix_area")
            ui.draw_text(canvas, "no opponents yet", (a.x + a.w / 2, a.y + a.h / 2), scale=0.55,
                         color=th.muted, anchor="center")
        for p, (idx, rect, detached) in zip(opp, rects):
            self.tiles.append((p, rect))
            self._draw_tile(canvas, p, idx, rect, p["player_id"] == my_target,
                            me is not None and p["target_id"] == me["player_id"] and p["alive"], now)

    def _draw_target_glow(self, canvas, now):
        """Pulsing red neon ring around the tile I'm attacking (drawn every frame)."""
        me = self.me()
        if not me or not me["target_id"]:
            return
        for p, rect in self.tiles:
            if p["player_id"] == me["target_id"]:
                ui.draw_shape(canvas, "rounded_rect", rect, None, outline=self.theme.bad,
                              outline_width=3, border_radius=12, t=now, glow_on_outline=True,
                              effects=ui.Effects(glow_color=self.theme.bad, glow_radius=14,
                                                 glow_intensity=1.2, pulse_speed=2.0))

    def _draw_tile(self, canvas, p, idx, rect, targeted, targets_me, now):
        th = self.theme
        x, y, w, h = rect
        if w < 20 or h < 20:
            return
        # card background + shadow come from the cached static layer
        img = p.get("thumb_img")
        if img is not None:
            ui.draw_shape(canvas, "rounded_rect", rect,
                          ui.fit_image(img, ui.px(w), ui.px(h), "cover"), border_radius=12)
        if targeted or targets_me:
            col = th.bad if targeted else th.warn
            ui.draw_shape(canvas, "rounded_rect", rect, None, outline=col, outline_width=3,
                          border_radius=12)     # targeted: pulsing halo added per frame
        if img is None and p.get("skeleton"):
            draw_bot_skeleton(canvas, (x + 6, y + 24, w - 12, h - 56), p["skeleton"],
                              th.accent2 if p["is_bot"] else th.accent)
        small = h < 110
        # name badge + slot number
        name = f"{idx}  {p['name']}" + (" (bot)" if p["is_bot"] and not small else "")
        nw = ui.text_size(name, 0.42)[0] + 20
        ui.draw_shape(canvas, "pill", (x + 6, y + 6, min(w - 40, nw), 20),
                      "#000000", effects=ui.Effects(alpha=0.6))
        ui.draw_text(canvas, name, (x + 14, y + 16), scale=0.42, anchor="midleft", max_width=w - 56)
        if p.get("detected_sign"):
            ui.draw_text(canvas, p["detected_sign"], (x + w - 10, y + 16), scale=0.5,
                         anchor="midright", color=th.accent, thickness=2)
        # mini HP bar + word
        hp = p["hp"] / (self.room["rules"]["hp_start"] if self.room else 20)
        ui.draw_progress_bar(canvas, (x + 8, y + h - 14, w - 16, 7), min(1.0, hp), th.bad,
                             color_end=th.good)
        if p["sequence"] and p["alive"]:
            draw_word(canvas, p["sequence"], p["step_index"], (x + w / 2, y + h - 30),
                      0.55 if not small else 0.4, th, max_width=w - 16)
        if targets_me:
            ui.draw_text(canvas, "> YOU", (x + w - 8, y + 36), scale=0.4, color=th.warn,
                         anchor="topright")
        f = self.tile_flash.get(p["player_id"])
        if f is not None and f.alpha(now) > 0:
            ui.flash_screen(canvas, f.color, f.alpha(now), rect=rect, border=max(8, w // 8))
        if not p["alive"]:
            ui.draw_shape(canvas, "rounded_rect", rect, "#000000", border_radius=12,
                          effects=ui.Effects(alpha=0.65))
            ui.draw_text(canvas, "K.O.", (x + w / 2, y + h / 2 - 8), scale=min(1.4, w / 90),
                         color=th.bad, thickness=2, anchor="center", font=ui.FONT_BOLD)
            if p.get("ko_rank"):
                ui.draw_text(canvas, f"#{p['ko_rank']}", (x + w / 2, y + h / 2 + 22), scale=0.55,
                             anchor="center", color=th.muted)

    # -- keys
    def handle_key(self, key) -> None:
        if key == -1:
            return
        if ui.is_f2(key):
            self.editor.toggle()
            return
        k = key & 0xFF if key <= 0xFFFF else -1
        if self.editor.active:
            if k == ui.KEY_ESC:
                self.editor.toggle()
            else:
                self.editor.handle_key(k)
            return
        if k == ui.KEY_ESC:
            self.quit = True
        elif k == ui.KEY_TAB:
            self.cycle_target()
        elif ord("1") <= k <= ord("9"):
            self.target_index(k - ord("0"))
        elif k in (ord("s"), ord("S")):
            self.client.request_start()
        elif k in (ord("r"), ord("R")):
            self.client.set_target(mode="random")
        elif k in (ord("l"), ord("L")):
            self.client.set_target(mode="lowest")
        elif k in (ord("a"), ord("A")):
            self.client.set_target(mode="attackers")
        elif k in (ord("m"), ord("M")):
            self.cycle_mode()


# ----------------------------------------------------------------------------- main loop
def run(client, *, camera_index=config.CAMERA_INDEX, layout_path="layout_config.json",
        theme="CYBER_DARK", mode="battle", window=WINDOW, host_info=None, close_window=True):
    """Play until ESC. ``window`` may be an existing window (the menu's); ``host_info``
    is shown in the header when this machine hosts the server."""
    from asl.classifier import SignClassifier
    from game import VisionWorker

    conn = db.connect()
    signs = db.load_signs(conn)
    conn.close()
    classifier = SignClassifier()
    worker = VisionWorker(camera_index, classifier, {k: s.min_confidence for k, s in signs.items()})
    worker.start()
    client.start()
    hud = BattleHUD(client, signs, layout_path=layout_path, theme=theme, mode=mode)
    hud.host_info = host_info
    W, H = hud.layout.canvas_size
    open_window(window, W, H)
    hud.ui.attach(window)
    canvas = ui.new_canvas(W, H)
    try:
        while not hud.quit:
            now = time.perf_counter()
            events = []
            while not worker.events.empty():
                events.append(worker.events.get_nowait())
            snap = worker.latest()
            hud.update(snap, events, worker, now)
            hud.draw(canvas, snap, worker.error, now)
            cv2.imshow(window, canvas)
            hud.handle_key(cv2.waitKeyEx(1))
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                hud.closed = True
                break
    finally:
        worker.stop()
        client.stop()
        worker.join(timeout=2)
        if close_window:
            cv2.destroyAllWindows()
    return not getattr(hud, "closed", False)          # False = window was closed


def open_window(name, w, h):
    """Create (or reuse) a crisp HiDPI window sized for the logical canvas w x h."""
    ui.enable_hidpi((w, h))
    try:
        if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1:
            return
    except cv2.error:
        pass
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, ui.px(w), ui.px(h))
