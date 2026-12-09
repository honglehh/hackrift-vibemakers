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
          ESC quit. The layout editor lives in the menu (Settings > Edit Layout).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import config
from ui import toolkit as ui
from asl import db
from asl import startasl
from asl.coach import Coach
from asl.features import HAND_CONNECTIONS
from asl.wordsigns import display as sign_display
from asl.wordsigns import is_word_sign

WINDOW = "ASL Battle Royale"
MODE_LABELS = {"random": "Random", "lowest": "Lowest HP", "attackers": "Attackers",
               "player": "Manual"}


# ----------------------------------------------------------------------------- offline client
class LocalClient:
    """In-process stand-in for NetworkClient: owns a server.Room, no sockets."""

    def __init__(self, name="You", bots=0, bot_speed=0.7, match_mode="survival", duration=120.0,
                 word_style="spell"):
        from network import server
        self._server = server
        self.room_obj = server.Room(bots=bots, bot_speed=bot_speed,
                                    poses=server.load_canonical_poses(),
                                    mode=match_mode, duration=duration, word_style=word_style)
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

    def send_letter(self, word_index, step_index, signed=None):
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
    """Hold a static sign for config.HOLD_SECONDS (or perform J/Z, or a word sign)
    to confirm a step."""

    def __init__(self, signs: dict):
        self.signs = signs
        self.word_index, self.seq, self.step = -1, [], 0
        self.alt = None             # spell-or-sign: this word sign finishes the word
        self.signed = False         # True when update() returned because of the sign
        self.hold, self.cooldown_until, self.last_t = 0.0, 0.0, None
        self.letter_started = time.perf_counter()

    def set_word(self, word_index, seq, step, now, alt=None):
        self.word_index, self.seq, self.step = word_index, list(seq), step
        self.alt = alt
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
        self.signed = False
        if target is None or snap is None or now < self.cooldown_until:
            self.hold = 0.0
            return False
        if self.alt and any(ev.letter == self.alt for ev in dyn_events):
            self.signed = True                     # the word's sign: finishes the word
            return True
        sign = self.signs.get(target)
        if sign and sign.motion_type in ("dynamic", "sign"):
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
    seq = [sign_display(c) if is_word_sign(c) else c for c in seq]   # word signs: "THANK YOU"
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
            box = (int(x - pad), int(center[1] - h / 2 - pad), int(w + 2 * pad), int(h + 2 * pad))
            if th.light:
                ui.draw_sticker(canvas, box, th.accent, th, border_radius=int(6 + 4 * scale),
                                depth=max(2, int(3 * scale)), outline_width=max(1.5, 1.6 * scale))
                col = "#FFFFFF"
            else:
                ui.draw_shape(canvas, "rounded_rect", box, th.accent, border_radius=int(6 + 4 * scale),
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


def draw_bot_skeleton(canvas, rect, pts, color="#00F5D4", joint="#FFFFFF", joint_outline=None):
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
    jc = ui.parse_color(joint)
    oc = ui.parse_color(joint_outline) if joint_outline else None
    for p in pts_px:
        if oc is not None:
            cv2.circle(canvas, tuple(p), (lw + 1) * 16 + max(16, lw * 8), oc, -1, cv2.LINE_AA, shift=4)
        cv2.circle(canvas, tuple(p), (lw + 1) * 16, jc, -1, cv2.LINE_AA, shift=4)


def fmt_clock(seconds: float) -> str:
    m, sec = divmod(int(math.ceil(max(0.0, seconds))), 60)
    return f"{m}:{sec:02d}"


def chip(canvas, text, center, color, th, *, scale=0.45, now=0.0, pulse=False):
    """Small dark pill with coloured text and outline (status lines in the HUD)."""
    tw, tth = ui.text_size(text, scale, 2 if th.light else 1)
    w, h = tw + 28, tth + 14
    if th.light:
        rect = (center[0] - w / 2, center[1] - h / 2, w, h)
        if pulse:
            ui.draw_shape(canvas, "pill", rect, None, outline=color, outline_width=2, t=now,
                          glow_on_outline=True,
                          effects=ui.Effects(glow_color=color, glow_radius=10, pulse_speed=2.5))
        lit = color in (th.bad, th.good, th.accent, th.accent2)
        ui.draw_sticker(canvas, rect, color if lit else th.panel, th, shape="pill", depth=3,
                        outline_width=2)
        ui.draw_text(canvas, text, center, scale=scale, color="#FFFFFF" if lit else
                     (th.text if color == th.muted else ui.mix(color, th.ink, 0.25)),
                     anchor="center", shadow=False, thickness=2)
        return
    fx = ui.Effects(alpha=0.72, glow_color=color, glow_radius=10, pulse_speed=2.5) if pulse \
        else ui.Effects(alpha=0.72)
    ui.draw_shape(canvas, "pill", (center[0] - w / 2, center[1] - h / 2, w, h), "#000000",
                  outline=color, outline_width=1, effects=fx, t=now, glow_on_outline=pulse)
    ui.draw_text(canvas, text, center, scale=scale, color=color, anchor="center", shadow=False)


RULES_TEXT = {
    "survival": ["Last one standing.",
                 "Each letter adds 1.5 s to your word timer - finishing a word refills it.",
                 "The refill shrinks: 10 s, then 7 s at 2:00, 5 s at 4:00.",
                 "Empty timer = you bleed health until your next letter.",
                 "Every 20 s the player in last place takes 15 damage.",
                 "Each word you finish hits your target for 8."],
    "sprint": ["Most words before the buzzer wins.",
               "Nobody gets knocked out - just keep signing.",
               "Ties go to more letters, then whoever got there first."],
}


def tile_order(players: list, me_id) -> list:
    """Opponents in a stable order (join order), max 9."""
    others = [p for p in players if p["player_id"] != me_id]
    others.sort(key=lambda p: int(p["player_id"][1:]) if p["player_id"][1:].isdigit() else 0)
    return others[:9]


# ----------------------------------------------------------------------------- the HUD
class BattleHUD:
    def __init__(self, client, signs, *, layout_path=str(config.LAYOUT_PATH), theme=ui.DEFAULT_THEME,
                 mode="battle"):
        self.client, self.signs, self.mode = client, signs, mode
        self.layout = ui.Layout.load(layout_path)
        self.theme = ui.use_theme(theme)
        self.ui = ui.UIManager(self.theme, self.layout)
        self.editor = ui.LayoutEditor(self.layout, self.theme)
        self.ui.editor = self.editor
        self.editor.on_right_click(self._detach_tile)
        self.speller = Speller(signs)
        self.coach = Coach()
        self.pending = None              # ((word_index, first step sent, last + 1), sent_at)
        self.my_frame = None             # latest own camera frame (RGB), for the podium
        self.video_ok = startasl.available()   # Start ASL hover pop-up (Windows + Edge)
        self.video_tile = None           # its tile (logical rect), set while drawing
        self.video_sign = None
        self.video_state = "idle"        # idle | loading | playing
        self.hit_flash = ui.Flash(0.45, self.theme.bad, peak=0.55)
        self.phase_flash = ui.Flash(0.8, self.theme.warn, peak=0.45)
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
                                colors={"normal": th.good, "hover": ui.mix(th.good, "#FFFFFF", .25)}
                                if th.light else
                                {"normal": th.good, "hover": ui.mix(th.good, "#FFFFFF", .25),
                                 "text": th.bg},
                                hover_effects=ui.Effects(glow_color=th.good, glow_radius=16),
                                on_click=lambda b: self.client.request_start(),
                                tooltip="S - start (or restart) the match for everyone"))
        self.ui.add(ui.UIButton("mode", "Target: Random", size=(220, 44),
                                anchor=("toolbar_area", 222, 8), shape="pill", effects=fx,
                                on_click=lambda b: self.cycle_mode(),
                                tooltip="cycle Random / Lowest HP / Attackers"))
        for i, m in enumerate(("random", "lowest", "attackers")):
            self.ui.add(ui.UIButton(f"tm_{m}", MODE_LABELS[m], size=(146, 40),
                                    anchor=("target_controls_area", 6 + i * 154, 10),
                                    shape="rounded_rect", toggle=True, effects=fx, font_scale=0.5,
                                    colors={"pressed": th.bad} if th.light else
                                    {"pressed": th.bad, "text": th.text},
                                    on_click=lambda b, m=m: self.client.set_target(mode=m)))

    # -- room helpers
    def me(self):
        if not self.room or not self.client.player_id:
            return None
        return next((p for p in self.room["players"] if p["player_id"] == self.client.player_id), None)

    def _my_id(self):
        me = self.me()
        return me["player_id"] if me is not None else getattr(self.client, "player_id", None)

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
            if pend and pend[0][0] == w and pend[0][1] <= s < pend[0][2] and now - pend[1] < 1.5:
                pass                                   # server hasn't caught up yet
            elif (w, s) != (self.speller.word_index, self.speller.step) or seq != self.speller.seq:
                self.speller.set_word(w, seq, s, now, me.get("sign"))
                self.pending = None
        if playing and self.speller.update(snap, dyn_events, now):
            w, s = self.speller.word_index, self.speller.step
            last = len(self.speller.seq) if self.speller.signed else s + 1
            cur = self.speller.seq[s] if s < len(self.speller.seq) else None
            signed = self.speller.alt if self.speller.signed else (cur if is_word_sign(cur) else None)
            for step in range(s, last):                # the sign sends every letter left
                self.client.send_letter(w, step, signed=signed)
            self.pending = ((w, s, last), now)
            if self.speller.signed:
                sign = self.signs.get(self.speller.alt)
                self.banner = (f"Signed it: {sign.label if sign else self.speller.alt}!",
                               self.theme.good, now + 1.4)
                self.speller.step = last - 1
            self.speller.advance(now)
        tgt = self.speller.target if playing else None
        if worker is not None:
            alt = self.speller.alt if tgt else None
            worker.trail_letter = tgt if tgt in ("J", "Z") else None
            worker.sign_target = tgt if is_word_sign(tgt) else alt
            worker.sign_quiet = bool(alt) and not is_word_sign(tgt)
        if snap is not None and snap.get("frame") is not None:
            self.my_frame = snap["frame"]              # your picture for the podium (RGB)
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
        elif ev["type"] == "phase_soon":
            self.banner = (f"Speed up! Word timer drops to {ev['word_time']:g}s in {ev['seconds']:g}s",
                           th.warn, now + 3.0)
        elif ev["type"] == "phase":
            self.banner = (f"WORD TIMER NOW {ev['word_time']:g}s", th.warn, now + 2.5)
            self.phase_flash.trigger(th.warn, now)
        elif ev["type"] == "pressure":
            hit = ev["players"]
            if me in hit:
                self.hit_flash.trigger(th.bad, now)
                self.banner = (f"LAST PLACE  -{ev['damage']:g}", th.bad, now + 1.8)
            else:
                for pid in hit:
                    self.tile_flash.setdefault(pid, ui.Flash(0.6, th.warn, peak=0.6)).trigger(th.warn, now)
                who = ", ".join(names.get(pid, "?") for pid in hit[:2])
                self.banner = (f"{who} took {ev['damage']:g} for last place", th.muted, now + 1.6)
        elif ev["type"] == "overtake":
            if ev["player"] == me:
                self.banner = (f"UP TO #{ev['place']}!", th.good, now + 1.4)
            elif me in ev.get("passed", []):
                self.banner = (f"{names.get(ev['player'], '?')} passed you", th.warn, now + 1.4)

    # -- drawing
    def _card(self, canvas, rect, *, radius=12, alpha=0.6, depth=3):
        """Panel drawn over the camera: cream sticker (light themes) or dark glass."""
        th = self.theme
        if th.light:
            ui.draw_sticker(canvas, rect, th.panel, th, border_radius=radius, depth=depth,
                            outline_width=2, alpha=max(alpha, 0.94))
        else:
            ui.draw_shape(canvas, "rounded_rect", rect, "#000000", border_radius=radius,
                          effects=ui.Effects(alpha=alpha))

    def _static_layer(self, H, W, tile_rects):
        """Background, panels, drop shadows and empty tile cards change only when the
        layout / theme / opponent count changes, so they are rendered once and cached."""
        areas = self.layout.areas
        key = (H, W, self.theme.name, tuple(tile_rects),
               tuple((n, a.rect, a.enabled) for n, a in areas.items()))
        if key == self._bg_key:
            return self._bg
        th = self.theme
        if th.light:
            img = ui.festival_background(W, H, th.name, bunting=False, confetti=0.6).copy()
            a = areas["opponent_matrix_area"]
            if a.enabled:
                ui.draw_sticker(img, a.rect, ui.mix(th.bg, "#FFFFFF", 0.5), th, border_radius=18,
                                depth=6, outline_width=2.5)
                ui.draw_text(img, "OPPONENTS", (a.x + 16, a.y + 9), scale=0.45, color=th.text,
                             thickness=3, shadow=False)
        else:
            img = ui.create_radial_gradient(W, H, th.bg2, th.bg, center=(W * .3, H * .2))
            for name in ("opponent_matrix_area", "toolbar_area", "target_controls_area"):
                if name in areas and areas[name].enabled:
                    areas[name].draw(img, 0.0)
        lp = areas["local_player_area"]
        fx = ui.Effects.from_dict(lp.effects)
        if th.light:                            # hard sticker shadow under the camera
            ui.draw_shape(img, lp.shape, lp.rect, None, border_radius=lp.border_radius,
                          effects=ui.sticker_fx(th, 8))
        elif fx.shadow_alpha > 0:               # shadow only (fill=None); camera goes on top
            ui.draw_shape(img, lp.shape, lp.rect, None, border_radius=lp.border_radius,
                          effects=ui.Effects(shadow_alpha=fx.shadow_alpha, shadow_blur=fx.shadow_blur,
                                             shadow_offset=fx.shadow_offset,
                                             shadow_color=fx.shadow_color))
        for rect in tile_rects:
            if th.light:
                ui.draw_sticker(img, rect, ui.create_linear_gradient(
                    ui.px(rect[2]), ui.px(rect[3]), "#FFFFFF", th.panel_hi, "vertical"), th,
                    border_radius=12, depth=4, outline_width=2)
                continue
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
        attacks = not self.room or self.room.get("mode", "survival") == "survival"
        self.ui.get("mode").visible = attacks
        for m in ("random", "lowest", "attackers"):
            self.ui.get(f"tm_{m}").on = mode == m
            self.ui.get(f"tm_{m}").visible = attacks
        state = self.room["state"] if self.room else "WAITING"
        self.ui.get("start").text = "Restart" if state == "FINISHED" else "Start Match"
        self.ui.get("start").enabled = state != "ACTIVE"
        self.ui.draw(canvas, now)
        local = self.layout.get("local_player_area").rect
        a = self.hit_flash.alpha(now)
        if a > 0:
            ui.flash_screen(canvas, th.bad, a, rect=local, border=36)
        a = self.phase_flash.alpha(now)
        if a > 0:
            ui.flash_screen(canvas, th.warn, a, rect=local, border=28)
        if me is not None and self._overtime(me):        # steady red pulse while bleeding
            ui.flash_screen(canvas, th.bad, 0.18 + 0.14 * math.sin(now * 6.0), rect=local, border=30)

    def _draw_header(self, canvas):
        th = self.theme
        r = self.room
        label = (r.get("label") or "Battle Royale").upper() if r else "BATTLE ROYALE"
        if th.light:
            ui.draw_text(canvas, f"Sign Off   {label.title()}", (22, 20), scale=0.95,
                         color=th.accent2, font=ui.FONT_BOLD, shadow=False)
            ui.draw_text(canvas, f"Sign Off   {label.title()}", (20, 18), scale=0.95,
                         color=th.accent, font=ui.FONT_BOLD, shadow=False)
        else:
            ui.draw_text(canvas, f"SIGN OFF  |  {label}", (20, 22), scale=0.9, color=th.accent,
                         thickness=2, font=ui.FONT_BOLD)
        status = getattr(self.client, "status", "")
        if r:
            if r.get("mode") == "sprint":
                info = f"match {r['match']}  |  {r['state'].upper()}  |  {r['total']} players"
            else:
                info = f"match {r['match']}  |  {r['state'].upper()}  |  {r['alive_count']}/{r['total']} alive"
        else:
            info = f"server: {status}"
        if self.mode == "solo":
            info += "  |  offline"
        if getattr(self, "host_info", None):
            info = f"{self.host_info}   |   {info}"
        ui.draw_text(canvas, info, (1260, 30), scale=0.5, color=th.text if th.light else th.muted,
                     anchor="topright", thickness=2 if th.light else 1)

    def _draw_video_tile(self, canvas, me, midright):
        """Small "Start ASL video" tile: hover it to play the word's sign in a pop-up."""
        th, sp = self.theme, self.speller
        self.video_tile = None
        self.video_sign = startasl.video_sign(sp.target, sp.alt, me.get("current_word"))             if self.video_ok else None
        if self.video_sign is None:
            return None
        sign = self.signs.get(self.video_sign)
        label = startasl.tile_label(sign.label if sign else sign_display(self.video_sign),
                                    self.video_state)
        tw, tth = ui.text_size(label, 0.42, 2)
        w, h = tw + 46, tth + 16
        rect = (midright[0] - w, midright[1] - h / 2, w, h)
        hot = self.video_state != "idle"
        ui.draw_sticker(canvas, rect, th.accent2 if hot else th.ink, th, shape="pill", depth=3,
                        outline_width=2)
        cx, cy, r = rect[0] + 17, midright[1], 7                  # play triangle
        pts = np.array([[ui.px(cx - r * 0.6), ui.px(cy - r)], [ui.px(cx - r * 0.6), ui.px(cy + r)],
                        [ui.px(cx + r), ui.px(cy)]], np.int32)
        cv2.fillPoly(canvas, [pts], (255, 255, 255), cv2.LINE_AA)
        ui.draw_text(canvas, label, (rect[0] + 30, midright[1]), scale=0.42, anchor="midleft",
                     color="#FFFFFF", thickness=2, shadow=False)
        self.video_tile = rect
        return rect

    def _draw_local(self, canvas, snap, worker_error, now):
        th = self.theme
        area = self.layout.get("local_player_area")
        x, y, w, h = area.rect
        if snap is not None:
            cam = ui.fit_image(cv2.cvtColor(snap["frame"], cv2.COLOR_RGB2BGR), ui.px(w), ui.px(h),
                               "cover")
        else:
            cam = ui.create_linear_gradient(ui.px(w), ui.px(h), "#203040", "#101820", "diagonal") \
                if not th.light else ui.create_linear_gradient(
                    ui.px(w), ui.px(h), "#9CBDF3", th.confetti[5] if len(th.confetti) > 5 else th.accent,
                    "diagonal")
        ui.draw_shape(canvas, area.shape, area.rect, cam,           # shadow is cached
                      outline=th.ink if th.light else area.outline,
                      outline_width=3 if th.light else area.outline_width,
                      border_radius=area.border_radius,
                      effects=ui.Effects.from_dict(area.effects).with_(shadow_alpha=0), t=now)
        if worker_error:
            ui.draw_text(canvas, "Camera / tracker error", (x + w / 2, y + h / 2 - 20), scale=0.8,
                         color=th.bad, anchor="center")
            ui.draw_text(canvas, worker_error, (x + w / 2, y + h / 2 + 16), scale=0.45,
                         anchor="center", max_width=w - 30, color=th.text if th.light else "#FFFFFF")
        elif snap is None:
            ui.draw_text(canvas, getattr(self, "preview_text", None) or "Starting camera + hand tracker...",
                         (x + w / 2, y + h / 2), scale=0.7, anchor="center",
                         color=th.ink if th.light else "#FFFFFF", thickness=2 if th.light else 1)
        me = self.me()
        r = self.room
        if me is not None and r is not None:
            if r.get("mode") == "sprint":
                self._draw_sprint_status(canvas, me, r, area.rect, now)
            else:
                self._draw_survival_status(canvas, me, r, area.rect, now)
        # word strip (bottom)
        sp = self.speller
        if me is not None and sp.seq:
            self._card(canvas, (x + 12, y + h - 96, w - 24, 84), radius=16)
            draw_word(canvas, sp.seq, sp.step, (x + (w - 120) / 2, y + h - 54), 1.3, th,
                      max_width=w - 190)
            right = x + w - 26                      # chips above the strip, from the right
            tile = self._draw_video_tile(canvas, me, (right, y + h - 120))
            if tile is not None:
                right = tile[0] - 10
            if sp.alt and sp.target and not is_word_sign(sp.target):
                sign = self.signs.get(sp.alt)
                label = f"or sign {sign.label if sign else sign_display(sp.alt)}"
                tw = ui.text_size(label, 0.45, 2)[0]
                chip(canvas, label, (right - (tw + 28) / 2, y + h - 120), th.accent2, th, scale=0.45)
            if r is not None and r.get("mode", "survival") == "survival" and me["alive"] \
                    and r["state"] == "ACTIVE":
                frac, col, _ = self._fuse_look(me, r)
                ui.draw_progress_bar(canvas, (x + 30, y + h - 90, w - 160, 6), frac, col)
            tgt = sp.target
            if tgt:
                cx, cy, rad = x + w - 62, y + h - 54, 34
                dyn = self.signs.get(tgt) and self.signs[tgt].motion_type == "dynamic"
                wsign = self.signs.get(tgt) and self.signs[tgt].motion_type == "sign"
                val = sp.progress
                if wsign:
                    val = min(1.0, (snap or {}).get("sign_score", 0.0))
                if dyn and snap:
                    st, prog = snap["dyn_state"].get(tgt, ("idle", 0.0))
                    val = prog if st == "arming" else (1.0 if st == "drawing" else 0.0)
                ui.draw_radial_ring(canvas, (cx, cy), rad, 8, val,
                                    th.good if val >= 1 else th.accent, th.panel_hi,
                                    effects=ui.Effects(glow_color=th.good, glow_radius=8) if val > .5 else None)
                if wsign:
                    ui.draw_text(canvas, "SIGN", (cx, cy), scale=0.55, anchor="center", thickness=2,
                                 font=ui.FONT_BOLD, color=th.text, shadow=not th.light)
                else:
                    ui.draw_text(canvas, tgt, (cx, cy), scale=1.1, anchor="center", thickness=2,
                                 font=ui.FONT_BOLD, color=th.text, shadow=not th.light)
                if wsign:
                    sign = self.signs[tgt]
                    import textwrap
                    guide = (snap or {}).get("guide") or {}
                    step = guide.get("hint", "")
                    lines = textwrap.wrap(f"{sign.label}: {sign.coaching_tip}", 58)[:2]
                    if step:
                        lines.append(step[:1].upper() + step[1:])
                    for i, line in enumerate(reversed(lines)):     # bottom line first
                        self._note(canvas, line, (x + w / 2, y + h - 118 - i * 30), th.accent2,
                                   0.45, now, max_width=w - 60)
                elif dyn and snap:
                    st = snap["dyn_state"].get(tgt, ("idle", 0))[0]
                    hint = {"idle": "point & hold still", "arming": "hold still...",
                            "drawing": f"draw the {tgt}!"}[st]
                    self._note(canvas, hint, (x + w / 2, y + h - 118), th.warn, 0.5, now)
                elif (hint := self._coach_hint(snap, tgt, now)):
                    self._note(canvas, hint, (x + w / 2, y + h - 118), th.accent2, 0.5, now,
                               max_width=w - 60)
                elif now - sp.letter_started > config.STRUGGLE_SECONDS and self.signs.get(tgt):
                    self._note(canvas, "Tip: " + self.signs[tgt].coaching_tip,
                               (x + w / 2, y + h - 118), th.warn, 0.45, now, max_width=w - 60)
        # detected sign chip
        if snap is not None:
            pred = snap["pred"]
            lab = pred.label if pred is not None and pred.label else "-"
            if th.light:
                tw = ui.text_size(f"seeing: {lab}", 0.42, 2)[0]
                chip(canvas, f"seeing: {lab}", (x + 26 + tw / 2 + 14, y + h - 120), th.muted, th,
                     scale=0.42)
            else:
                ui.draw_text(canvas, f"seeing: {lab}", (x + 22, y + h - 112), scale=0.45,
                             color=th.muted, anchor="bottomleft", shadow=True)
        # centre overlays
        if r is not None:
            msg, col, sc = None, th.text, 1.2
            if r["state"] == "WAITING" and not getattr(self, "preview_text", None):
                self._draw_rules_card(canvas, r, area.rect)
            elif r["state"] == "ACTIVE" and r["countdown"] > 0:
                msg, col, sc = str(int(math.ceil(r["countdown"]))), th.accent, 3.5
            elif r["state"] == "FINISHED":
                self._draw_podium(canvas, r, area.rect, now)
            elif me is not None and not me["alive"]:
                msg, col = f"K.O.  #{me['ko_rank']}  - spectating", th.bad
            if msg:
                tw, tth = ui.text_size(msg, sc, 3, ui.FONT_BOLD)
                self._card(canvas, (int(x + w / 2 - tw / 2 - 28), int(y + h / 2 - tth / 2 - 20),
                                    tw + 56, tth + 40), radius=20, depth=6)
                if th.light and col == th.warn:
                    col = th.accent2                   # orange is weak on cream; winner in pink
                ui.draw_text(canvas, msg, (x + w / 2, y + h / 2), scale=sc, color=col,
                             thickness=3, anchor="center", font=ui.FONT_BOLD, shadow=not th.light)
        text, col, until = self.banner
        if now < until and not (r is not None and r["state"] == "FINISHED"):
            if th.light:
                tw, tth = ui.text_size(text, 0.9, 2, ui.FONT_BOLD)
                self._card(canvas, (x + w / 2 - tw / 2 - 22, y + 185 - tth / 2 - 12, tw + 44, tth + 24),
                           radius=16, depth=4)
            ui.draw_text(canvas, text, (x + w / 2, y + 185), scale=0.9, color=col, thickness=2,
                         anchor="center", font=ui.FONT_BOLD, shadow=not th.light)

    def _coach_hint(self, snap, tgt, now):
        """Live correction ("Curl your ring finger") once the player has tried for a bit."""
        sp, sign = self.speller, self.signs.get(tgt)
        hand = snap.get("hand") if snap else None
        pred = snap.get("pred") if snap else None
        if (sign is None or hand is None or now - sp.letter_started < 1.5
                or sign.motion_type == "sign" or (pred is not None and pred.label == tgt)):
            self.coach.reset()
            return None
        return self.coach.update(hand.features, sign.canonical_landmarks, tgt, pred, now)

    def _note(self, canvas, text, center, color, scale, now, max_width=None):
        """A line of text over the camera, readable on any background."""
        th = self.theme
        if th.light:
            if max_width:
                tw = ui.text_size(text, scale, 2)[0]
                if tw + 28 > max_width:
                    scale *= max_width / (tw + 28)
            chip(canvas, text, center, color, th, scale=scale, now=now)
        else:
            ui.draw_text(canvas, text, (center[0], center[1] + 10), scale=scale, anchor="midbottom",
                         color=color, max_width=max_width)

    # -- end of match
    @staticmethod
    def final_ranking(r) -> list:
        """Players in final order (1st first). At the finish every player has
        ko_rank = final placing; live ``place`` breaks any gaps."""
        return sorted(r["players"], key=lambda p: (p.get("ko_rank") or p.get("place") or 99,
                                                   -p.get("words_done", 0)))

    def _draw_podium(self, canvas, r, rect, now):
        """Top-3 podium over the camera: gold / silver / bronze blocks, avatars,
        names and scores, a crown for the winner and falling confetti."""
        th = self.theme
        x, y, w, h = rect
        lt = th.light
        sheet = (x + 12, y + 12, w - 24, h - 120)          # leaves the word strip visible
        self._card(canvas, sheet, radius=22, alpha=0.96, depth=7)
        sx, sy, sw, sh = sheet
        self._confetti(canvas, sheet, now)                 # behind the podium and names
        ranked = self.final_ranking(r)
        me_id = self.client.player_id
        title = "You win!" if r.get("winner_id") == me_id else \
            ("Nobody survived" if not ranked else "Final standings")
        tcol = th.accent2 if r.get("winner_id") == me_id else th.accent
        if lt:
            ui.draw_text(canvas, title, (sx + sw / 2 + 3, sy + 40 + 3), scale=1.25, anchor="center",
                         font=ui.FONT_BOLD, color=th.accent2 if tcol == th.accent else th.accent,
                         shadow=False)
        ui.draw_text(canvas, title, (sx + sw / 2, sy + 40), scale=1.25, anchor="center",
                     font=ui.FONT_BOLD, color=tcol, shadow=not lt, thickness=3)
        sprint = r.get("mode") == "sprint"
        blocks = ((1, 0, 124, "#F4B63A"), (0, 1, 88, "#C9D2E3"), (2, 2, 64, "#DE8C4E"))
        bw, gap = min(170, (sw - 80) / 3), 14
        base_y = sy + sh - 18
        left = sx + sw / 2 - (3 * bw + 2 * gap) / 2
        for slot, idx, bh, col in blocks:
            if idx >= len(ranked):
                continue
            p = ranked[idx]
            bx = left + slot * (bw + gap)
            top = base_y - bh
            ui.draw_shape(canvas, "rounded_rect", (bx, top, bw, bh + 10), col,
                          outline=th.ink if lt else None, outline_width=2.5, border_radius=12,
                          effects=ui.sticker_fx(th, 5) if lt else
                          ui.Effects(shadow_alpha=0.5, shadow_blur=10, shadow_offset=(0, 5)))
            ui.draw_text(canvas, str(idx + 1), (bx + bw / 2, top + min(bh / 2, 52)), scale=1.6,
                         anchor="center", font=ui.FONT_BOLD, color="#FFFFFF", shadow=not lt)
            # avatar: their camera picture if we have one, else a coloured initial
            rad = 34 if idx == 0 else 28
            acx, acy = bx + bw / 2, top - 64 - rad
            pal = th.confetti or (th.accent, th.accent2, th.good)
            avatar = pal[sum(map(ord, p["name"])) % max(1, len(pal) - 1)]
            img = p.get("thumb_img")
            if img is None and p["player_id"] == self._my_id() and self.my_frame is not None:
                img = cv2.cvtColor(self.my_frame, cv2.COLOR_RGB2BGR)     # you: your own camera
            ui.draw_shape(canvas, "circle", (acx - rad, acy - rad, 2 * rad, 2 * rad),
                          ui.fit_image(img, ui.px(2 * rad), ui.px(2 * rad), "cover")
                          if img is not None else avatar,
                          outline=th.ink if lt else "#FFFFFF", outline_width=2.5,
                          effects=ui.sticker_fx(th, 3) if lt else None)
            if img is None:
                ui.draw_text(canvas, p["name"][:1].upper(), (acx, acy + 1), scale=rad / 26,
                             anchor="center", font=ui.FONT_BOLD, color="#FFFFFF", shadow=False)
            if idx == 0:                                   # crown
                cw, cy0 = rad * 1.3, acy - rad - 4
                pts = [(acx - cw / 2, cy0), (acx - cw / 2, cy0 - 20), (acx - cw / 4, cy0 - 9),
                       (acx, cy0 - 26), (acx + cw / 4, cy0 - 9), (acx + cw / 2, cy0 - 20),
                       (acx + cw / 2, cy0)]
                ui.draw_shape(canvas, "polygon", (acx - cw / 2, cy0 - 26, cw, 26), "#F4B63A",
                              outline=th.ink if lt else None, outline_width=2,
                              points=[((px_ - (acx - cw / 2)) / cw, (py - (cy0 - 26)) / 26)
                                      for px_, py in pts])
            you = p["player_id"] == me_id
            name = p["name"] + ("  (you)" if you else "")
            ui.draw_text(canvas, name, (bx + bw / 2, top - 44), scale=0.52, anchor="center",
                         color=th.accent2 if you else th.text, thickness=2, max_width=bw + 10,
                         shadow=not lt)
            stat = f"{p.get('words_done', 0)} words" if sprint else \
                ("last one standing" if idx == 0 and p.get("alive") else
                 f"{p.get('words_done', 0)} words")
            ui.draw_text(canvas, stat, (bx + bw / 2, top - 20), scale=0.42, anchor="center",
                         color=th.muted, shadow=not lt, max_width=bw + 10)
        mine = next((i for i, p in enumerate(ranked) if p["player_id"] == me_id), None)
        if mine is not None and mine >= 3:
            chip(canvas, f"you placed #{mine + 1} of {len(ranked)}", (sx + sw / 2, sy + 80),
                 th.accent, th, scale=0.5)

    def _confetti(self, canvas, rect, now):
        """Cheap falling confetti: positions are a pure function of time."""
        th = self.theme
        x, y, w, h = rect
        cols = th.confetti or (th.accent, th.accent2, th.good, th.warn)
        rng = np.random.default_rng(3)
        n = 26
        xs, speeds = rng.uniform(0, 1, n), rng.uniform(40, 90, n)
        phase, sway = rng.uniform(0, 1, n), rng.uniform(4, 14, n)
        for i in range(n):
            fy = (phase[i] * h + now * speeds[i]) % h
            fx = x + xs[i] * w + math.sin(now * 2 + i) * sway[i]
            c = cols[i % len(cols)]
            if c.upper() == "#FFFFFF":
                c = th.accent2
            ui.draw_shape(canvas, "rect" if i % 3 else "circle", (fx, y + fy, 7, 10 if i % 3 else 7),
                          c, effects=ui.Effects(alpha=0.9))

    # -- status panels
    @staticmethod
    def _overtime(me) -> bool:
        return bool(me.get("alive")) and me.get("fuse", 1.0) <= 0.0 and "fuse_max" in me

    def _fuse_look(self, me, r):
        """(fill 0..1, colour, low?) for the word timer."""
        th = self.theme
        full = max(me.get("fuse_max") or 0.0, r.get("word_time") or 10.0, 0.1)
        fuse = me.get("fuse", 0.0)
        frac = min(1.0, fuse / full)
        if fuse <= 3.0:
            return frac, th.bad, True
        return frac, (th.warn if frac < 0.5 else th.good), False

    def _draw_survival_status(self, canvas, me, r, rect, now):
        th = self.theme
        x, y, w, h = rect
        playing = r["state"] == "ACTIVE" and r["countdown"] <= 0 and me["alive"]
        names = {p["player_id"]: p["name"] for p in r["players"]}
        hunters = [p["name"] for p in r["players"] if p["alive"] and p["target_id"] == me["player_id"]]
        over = self._overtime(me) and playing
        extra = (1 if over else 0) + (1 if me["alive"] and me["target_id"] else 0) + (1 if hunters else 0)
        self._card(canvas, (x + 12, y + 12, 340, 84 + (22 * extra + 6 if extra else 0)))
        hp, hp_max = me["hp"], r["rules"]["hp_start"]
        low = hp < 30 and me["alive"]
        ui.draw_text(canvas, "HEALTH", (x + 24, y + 26), scale=0.42, color=th.muted, anchor="midleft",
                     thickness=2 if th.light else 1, shadow=not th.light)
        ui.draw_text(canvas, f"{hp:.0f}", (x + 340, y + 26), scale=0.5, anchor="midright",
                     color=th.bad if low else th.text, thickness=3 if th.light else 2,
                     shadow=not th.light)
        ui.draw_progress_bar(canvas, (x + 24, y + 36, 316, 10), hp / hp_max, th.bad,
                             color_end=th.good, segments=20, t=now,
                             effects=ui.Effects(glow_color=th.bad, glow_radius=10, pulse_speed=2.5)
                             if low else None)
        frac, col, short = self._fuse_look(me, r)
        ui.draw_text(canvas, "WORD TIMER", (x + 24, y + 62), scale=0.42, color=th.muted,
                     anchor="midleft", thickness=2 if th.light else 1, shadow=not th.light)
        if over:
            pulse = 0.5 + 0.5 * math.sin(now * 8)
            ui.draw_text(canvas, f"OVERTIME  -{r['rules']['overtime']:g}/s", (x + 340, y + 62),
                         scale=0.48, anchor="midright", shadow=not th.light,
                         color=ui.mix(th.bad, th.ink if th.light else "#FFFFFF", 0.4 * pulse),
                         thickness=2)
            ui.draw_progress_bar(canvas, (x + 24, y + 72, 316, 12), 1.0,
                                 ui.mix(th.bad, "#000000", 0.55 - 0.3 * pulse))
            ui.draw_text(canvas, "sign a letter to stop the bleeding!", (x + 24, y + 106), scale=0.45,
                         color=th.bad, anchor="midleft", thickness=2, shadow=not th.light)
        elif r["state"] != "ACTIVE":
            ui.draw_text(canvas, f"{r.get('word_time', 10):g}s at the start", (x + 340, y + 62),
                         scale=0.45, anchor="midright", color=th.muted, shadow=not th.light)
            ui.draw_progress_bar(canvas, (x + 24, y + 72, 316, 12), 1.0,
                                 ui.mix(th.panel, th.ink, 0.25) if th.light else th.panel_hi)
        else:
            ui.draw_text(canvas, f"{me.get('fuse', 0):.1f}s", (x + 340, y + 62), scale=0.55,
                         anchor="midright", color=col, thickness=3 if th.light else 2,
                         shadow=not th.light)
            ui.draw_progress_bar(canvas, (x + 24, y + 72, 316, 12), frac, col, t=now,
                                 effects=ui.Effects(glow_color=th.bad, glow_radius=10, pulse_speed=3)
                                 if short and playing else None)
        # who I'm targeting / who targets me
        ty = y + 128 if over else y + 106
        if me["alive"] and me["target_id"]:
            ui.draw_text(canvas, f"TARGET: {names.get(me['target_id'], '?')}", (x + 24, ty),
                         scale=0.45, color=th.bad, anchor="midleft", thickness=2 if th.light else 1,
                         shadow=not th.light, max_width=316)
            ty += 22
        if hunters:
            ui.draw_text(canvas, f"TARGETED BY {len(hunters)}: " + ", ".join(hunters[:3]),
                         (x + 24, ty), scale=0.42, shadow=not th.light, max_width=316,
                         color=ui.mix(th.warn, th.ink, 0.2) if th.light else th.warn, anchor="midleft",
                         thickness=2 if th.light else 1)
        # rank badge
        self._rank_badge(canvas, rect, f"#{me['place']}" if me["alive"] else f"#{me['ko_rank']}",
                         f"{r['alive_count']}/{r['total']} LEFT" if me["alive"] else "K.O.",
                         th.accent2 if me["alive"] else th.bad)
        # match pace + pressure (top centre)
        if r["state"] != "ACTIVE" or r["countdown"] > 0:
            return
        cx = x + 360 + (w - 80 - 360) / 2
        nxt = r.get("next_phase")
        if nxt:
            soon = nxt[0] <= 10
            chip(canvas, f"refill {r['word_time']:g}s  >  {nxt[1]:g}s in {fmt_clock(nxt[0])}",
                 (cx, y + 28), th.warn if soon else th.muted, th, now=now, pulse=soon)
        else:
            chip(canvas, f"refill {r['word_time']:g}s  (final speed)", (cx, y + 28), th.bad, th)
        pin = r.get("pressure_in")
        if pin is not None:
            last = r.get("last_place") or []
            dmg = r["rules"]["pressure"]
            if me["player_id"] in last:
                chip(canvas, f"YOU'RE LAST  -{dmg:g} in {pin:.0f}s", (cx, y + 62), th.bad, th,
                     now=now, pulse=True, scale=0.5)
            elif last:
                who = ", ".join(names.get(pid, "?") for pid in last[:2])
                chip(canvas, f"last: {who}  -{dmg:g} in {pin:.0f}s", (cx, y + 62), th.warn, th)
            else:
                chip(canvas, f"everyone level - last place hit in {pin:.0f}s", (cx, y + 62),
                     th.muted, th)

    def _draw_sprint_status(self, canvas, me, r, rect, now):
        th = self.theme
        x, y, w, h = rect
        self._card(canvas, (x + 12, y + 12, 340, 88))
        left = r.get("time_left", 0.0)
        hurry = r["state"] == "ACTIVE" and r["countdown"] <= 0 and left <= 10
        col = ui.mix(th.bad, th.ink if th.light else "#FFFFFF",
                     0.35 * (0.5 + 0.5 * math.sin(now * 8))) if hurry else th.text
        sh = not th.light
        ui.draw_text(canvas, "TIME LEFT", (x + 24, y + 26), scale=0.42, color=th.muted, anchor="midleft",
                     shadow=sh, thickness=1 if sh else 2)
        ui.draw_text(canvas, fmt_clock(left), (x + 24, y + 62), scale=1.3, color=col, anchor="midleft",
                     thickness=3, font=ui.FONT_BOLD, shadow=sh)
        ui.draw_text(canvas, "WORDS", (x + 340, y + 26), scale=0.42, color=th.muted, anchor="midright",
                     shadow=sh, thickness=1 if sh else 2)
        ui.draw_text(canvas, str(me["words_done"]), (x + 340, y + 62), scale=1.3, color=th.accent,
                     anchor="midright", thickness=3, font=ui.FONT_BOLD, shadow=sh)
        dur = r.get("duration") or 1
        ui.draw_progress_bar(canvas, (x + 24, y + 86, 316, 5), left / dur, th.bad if hurry else th.accent)
        self._rank_badge(canvas, rect, f"#{me['place']}", f"of {r['total']}", th.accent2)
        if r["state"] != "ACTIVE" or r["countdown"] > 0:
            return
        ranked = sorted(r["players"], key=lambda p: p["place"])
        cx = x + 360 + (w - 80 - 360) / 2
        if ranked:
            lead = ranked[0]
            if lead["player_id"] == me["player_id"]:
                ahead = lead["words_done"] - (ranked[1]["words_done"] if len(ranked) > 1 else 0)
                chip(canvas, f"YOU LEAD  (+{ahead})" if ahead else "YOU LEAD  (tied)", (cx, y + 28),
                     th.good, th)
            else:
                gap = lead["words_done"] - me["words_done"]
                if gap:
                    text = f"leader: {lead['name']}  {lead['words_done']} words  (you -{gap})"
                elif me["place"] == 1:
                    text = f"tied for the lead at {lead['words_done']} words"
                else:
                    text = f"leader: {lead['name']}  (same words, more letters)"
                chip(canvas, text, (cx, y + 28), th.good if me["place"] == 1 else th.warn, th)
        if hurry:
            chip(canvas, f"FINAL {left:.0f} SECONDS", (cx, y + 62), th.bad, th, now=now, pulse=True,
                 scale=0.5)

    def _rank_badge(self, canvas, rect, big, small, color):
        th = self.theme
        x, y, w, h = rect
        if th.light:
            ui.draw_shape(canvas, "polygon", (x + w - 72, y + 12, 62, 62), color, sides=6,
                          outline=th.ink, outline_width=2.5, effects=ui.sticker_fx(th, 4))
            ui.draw_text(canvas, big, (x + w - 41, y + 43), scale=0.7, anchor="center",
                         font=ui.FONT_BOLD, color="#FFFFFF", shadow=False)
            tw, tth = ui.text_size(small, 0.38, 2)
            ui.draw_shape(canvas, "pill", (x + w - 41 - tw / 2 - 8, y + 80, tw + 16, tth + 6), th.ink,
                          effects=ui.Effects(alpha=0.85))
            ui.draw_text(canvas, small, (x + w - 41, y + 83), scale=0.38, anchor="midtop",
                         color=th.on_ink, thickness=2, shadow=False)
            return
        ui.draw_shape(canvas, "polygon", (x + w - 70, y + 12, 58, 58), color, sides=6,
                      effects=ui.Effects(shadow_alpha=0.5, shadow_blur=8, shadow_offset=(0, 4)))
        ui.draw_text(canvas, big, (x + w - 41, y + 41), scale=0.7, anchor="center", thickness=2,
                     font=ui.FONT_BOLD)
        ui.draw_text(canvas, small, (x + w - 41, y + 76), scale=0.4, anchor="midtop", color=th.muted)

    def _draw_rules_card(self, canvas, r, rect):
        th = self.theme
        x, y, w, h = rect
        lines = RULES_TEXT.get(r.get("mode", "survival"), [])
        ch = 110 + 30 * len(lines)
        cx, cy = x + w / 2, y + h / 2 - (32 if getattr(self, "host_code", None) else 20)
        lt = th.light
        self._card(canvas, (cx - 330, cy - ch / 2, 660, ch), radius=22, alpha=0.88, depth=7)
        ui.draw_text(canvas, (r.get("label") or "").upper() if not lt else (r.get("label") or "").title(),
                     (cx, cy - ch / 2 + 36), scale=1.1 if lt else 1.0,
                     anchor="center", color=th.accent, thickness=2, font=ui.FONT_BOLD, shadow=not lt)
        for i, line in enumerate(lines):
            ui.draw_text(canvas, line, (cx, cy - ch / 2 + 80 + i * 30), scale=0.5, anchor="center",
                         color=th.text if i == 0 or lt else th.muted, max_width=620, shadow=False,
                         thickness=2 if lt and i == 0 else 1)
        ui.draw_text(canvas, "press Start Match (S) when everyone is in", (cx, cy + ch / 2 - 22),
                     scale=0.5, anchor="center", color=th.good, thickness=2 if lt else 1,
                     shadow=not lt)
        code = getattr(self, "host_code", None)
        if code:                                     # big, so friends can read it off the screen
            box = (cx - 230, cy + ch / 2 + 16, 460, 64)
            if lt:
                ui.draw_sticker(canvas, box, "#FFFFFF", th, border_radius=16, depth=5, outline_width=2.5)
            else:
                ui.draw_shape(canvas, "rounded_rect", box, "#000000",
                              outline=th.accent, outline_width=2, border_radius=16,
                              effects=ui.Effects(alpha=0.8))
            ui.draw_text(canvas, "ROOM CODE", (cx - 210, cy + ch / 2 + 48), scale=0.45,
                         anchor="midleft", color=th.text if lt else th.muted, shadow=False,
                         thickness=2 if lt else 1)
            ui.draw_text(canvas, code, (cx + 210, cy + ch / 2 + 48), scale=1.05, anchor="midright",
                         color=th.accent, thickness=3, font=ui.FONT_BOLD, shadow=not lt)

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
            attacks = self.room.get("mode", "survival") == "survival"
            self._draw_tile(canvas, p, idx, rect, attacks and p["player_id"] == my_target,
                            attacks and me is not None and p["target_id"] == me["player_id"]
                            and p["alive"], now)

    def _draw_target_glow(self, canvas, now):
        """Pulsing red neon ring around the tile I'm attacking (drawn every frame)."""
        me = self.me()
        if not me or not me["target_id"] or (self.room or {}).get("mode") == "sprint":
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
                              th.accent2 if p["is_bot"] else th.accent,
                              joint="#FFFFFF", joint_outline=th.ink if th.light else None)
        small = h < 110
        # name badge + slot number
        name = f"{idx}  {p['name']}" + (" (bot)" if p["is_bot"] and not small else "")
        nw = ui.text_size(name, 0.42)[0] + 20
        ink = th.ink if th.light else "#000000"
        ui.draw_shape(canvas, "pill", (x + 6, y + 6, min(w - 40, nw), 20),
                      ink, effects=ui.Effects(alpha=0.85 if th.light else 0.6))
        ui.draw_text(canvas, name, (x + 14, y + 16), scale=0.42, anchor="midleft", max_width=w - 56,
                     color=th.on_ink if th.light else "#FFFFFF", shadow=not th.light)
        if p.get("detected_sign"):
            ui.draw_text(canvas, p["detected_sign"], (x + w - 10, y + 16), scale=0.5,
                         anchor="midright", color=th.accent, thickness=2, font=ui.FONT_BOLD,
                         shadow=not th.light)
        # mini HP bar (survival) or word count (sprint) + word
        r = self.room or {}
        if r.get("mode") == "sprint":
            stat = f"#{p['place']}   {p['words_done']} words"
            ui.draw_shape(canvas, "pill", (x + 6, y + 30, ui.text_size(stat, 0.42, 2)[0] + 18, 20),
                          th.accent if th.light else "#000000",
                          effects=ui.Effects(alpha=1.0 if th.light else 0.6))
            ui.draw_text(canvas, stat, (x + 15, y + 40), scale=0.42, anchor="midleft",
                         color="#FFFFFF" if th.light else th.accent, thickness=2, shadow=False)
        else:
            hp = p["hp"] / (r["rules"]["hp_start"] if r else 100)
            ui.draw_progress_bar(canvas, (x + 8, y + h - 14, w - 16, 7), min(1.0, hp), th.bad,
                                 color_end=th.good)
            if p["alive"] and p["player_id"] in (r.get("last_place") or []):
                ui.draw_shape(canvas, "pill", (x + 6, y + 30, 46, 18), th.bad)
                ui.draw_text(canvas, "LAST", (x + 29, y + 39), scale=0.36, anchor="center",
                             color="#FFFFFF", thickness=2, shadow=False)
            elif p["alive"] and p.get("fuse", 1) <= 0 and r.get("state") == "ACTIVE":
                ui.draw_shape(canvas, "pill", (x + 6, y + 30, 74, 18), th.bad)
                ui.draw_text(canvas, "OVERTIME", (x + 43, y + 39), scale=0.34, color="#FFFFFF",
                             anchor="center", thickness=2, shadow=False)
        if p["sequence"] and p["alive"]:
            draw_word(canvas, p["sequence"], p["step_index"], (x + w / 2, y + h - 30),
                      0.55 if not small else 0.4, th, max_width=w - 16)
        if targets_me:
            if th.light:
                ui.draw_shape(canvas, "pill", (x + w - 58, y + 32, 52, 18), th.warn)
                ui.draw_text(canvas, "> YOU", (x + w - 32, y + 41), scale=0.36, color="#FFFFFF",
                             anchor="center", thickness=2, shadow=False)
            else:
                ui.draw_text(canvas, "> YOU", (x + w - 8, y + 36), scale=0.4, color=th.warn,
                             anchor="topright")
        f = self.tile_flash.get(p["player_id"])
        if f is not None and f.alpha(now) > 0:
            ui.flash_screen(canvas, f.color, f.alpha(now), rect=rect, border=max(8, w // 8))
        if not p["alive"]:
            ui.draw_shape(canvas, "rounded_rect", rect, th.ink if th.light else "#000000",
                          border_radius=12, effects=ui.Effects(alpha=0.7 if th.light else 0.65))
            ui.draw_text(canvas, "K.O.", (x + w / 2, y + h / 2 - 8), scale=min(1.4, w / 90),
                         color=th.bad, thickness=2, anchor="center", font=ui.FONT_BOLD)
            if p.get("ko_rank"):
                ui.draw_text(canvas, f"#{p['ko_rank']}", (x + w / 2, y + h / 2 + 22), scale=0.55,
                             anchor="center", color=th.on_ink if th.light else th.muted)

    # -- keys
    def handle_key(self, key) -> None:
        if key == -1:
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
def run(client, *, camera_index=config.CAMERA_INDEX, layout_path=str(config.LAYOUT_PATH),
        theme=ui.DEFAULT_THEME, mode="battle", window=WINDOW, host_info=None, host_code=None,
        close_window=True):
    """Play until ESC. ``window`` may be an existing window (the menu's); ``host_info``
    is shown in the header when this machine hosts the server."""
    from asl.classifier import SignClassifier
    from game.learn import VisionWorker

    conn = db.connect()
    signs = db.load_signs(conn)
    conn.close()
    classifier = SignClassifier()
    worker = VisionWorker(camera_index, classifier, {k: s.min_confidence for k, s in signs.items()})
    from game.learn import sign_refs
    worker.sign_refs = sign_refs(signs)
    worker.start()
    client.start()
    hud = BattleHUD(client, signs, layout_path=layout_path, theme=theme, mode=mode)
    hud.host_info = host_info
    hud.host_code = host_code
    W, H = hud.layout.canvas_size
    open_window(window, W, H)
    hud.ui.attach(window)
    canvas = ui.new_canvas(W, H)
    popup = startasl.VideoPopup() if hud.video_ok else None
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
            if popup is not None:
                hud.video_state = hover_video(popup, hud.video_sign, hud.video_tile, window,
                                              (W, H), now)
            hud.handle_key(cv2.waitKeyEx(1))
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                hud.closed = True
                break
    finally:
        if popup is not None:
            popup.close()
        worker.stop()
        client.stop()
        worker.join(timeout=2)
        if close_window:
            cv2.destroyAllWindows()
    return not getattr(hud, "closed", False)          # False = window was closed


def hover_video(popup, sign_id, tile, window, layout_size, now) -> str:
    """Drive the Start ASL pop-up from the HUD tile (logical rect) in an OpenCV window."""
    hwnd, screen = None, None
    if sign_id and tile is not None:
        try:
            hwnd = startasl.find_window(window)
            screen = startasl.to_screen(tile, cv2.getWindowImageRect(window), layout_size)
        except cv2.error:
            pass
    return popup.update(sign_id if screen else None, screen, hwnd, now)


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
