"""Sign Off - main menu (OpenCV window rendered with ui_toolkit).

    python main.py            (or python menu.py)

Screens
  MAIN         Learn | Play Multiplayer | Chat with your Digital Friend | Settings | Quit, your name
  MULTIPLAYER  Host a game | Join a game | Just me + bots (offline)
  HOST         room name, match type, bots -> starts a server on this PC, shows its ROOM CODE
               (offline: match type, bots + difficulty -> a match against bots, no network)
  JOIN         type the host's room code (e.g. R2M0-256A) - no network scanning
  SETTINGS     Edit Layout (the in-game screen), word style, record your own signs, Credits
  CREDITS      who made the game and whose work it uses (Start ASL's videos, MediaPipe, ...)

Everything runs in this one window. ESC goes back a screen (quits from MAIN).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import config
from ui import toolkit as ui
from asl import startasl

WINDOW = "Sign Off"
W, H = 1280, 720
SPELL = "SIGNOFF"                      # the hand on the main screen spells this
DIFFICULTY = (("Easy", 0.45), ("Medium", 0.7), ("Hard", 1.0))   # bot speed (see server.BOT_SPEEDS)
STARTASL_URL = "https://www.startasl.com/asl-dictionary/"
# (heading, line) pairs on the Credits screen; Start ASL first - every sign video is theirs
CREDITS = (
    ("ASL sign videos", "Start ASL - the free ASL dictionary at startasl.com and the Start ASL YouTube channel. "
                        "Every word-sign video in the game is theirs, played from YouTube."),
    ("Hand + face tracking", "Google MediaPipe: Hand Landmarker and BlazeFace"),
    ("Digital Friend", "Google Gemini (chat + natural voice); Microsoft Mark (Windows voice)"),
    ("Font", "Boogaloo by John Vargas Beltran, SIL Open Font License"),
    ("Built with", "OpenCV, NumPy, scikit-learn, pygame-ce, websockets, Pillow"),
)


class Menu:
    def __init__(self, camera_index=config.CAMERA_INDEX, layout_path=None, theme=None):
        self.camera_index = camera_index
        self.layout_path = layout_path or str(config.LAYOUT_PATH)
        self.theme = ui.use_theme(theme or config.THEME)
        self.ui = ui.UIManager(self.theme)
        self.screen = "main"
        self.pending = None               # action to run after the event callback returns
        self.running = True
        self.message = ("", self.theme.muted, 0.0)
        self.bots = {"host": 0, "solo": 3, "minutes": 2}   # stepper values
        self.match_mode = "survival"
        self.difficulty = 1
        self.offline = False              # Host screen: True = just me + bots, no server
        self._bg = None
        self.poses = {}
        try:
            from network import server
            self.poses = server.load_canonical_poses()
        except Exception as exc:  # noqa: BLE001 - the menu works without the animation
            config.log_error("menu animation", exc)
        self.show("main")

    # ------------------------------------------------------------------ helpers
    @property
    def name(self) -> str:
        box = self.ui.get("name")
        if box is not None and box.text.strip():
            config.PLAYER_NAME = box.text.strip()[:16]
        return config.PLAYER_NAME

    def say(self, text, color=None, seconds=4.0):
        self.message = (text, color or self.theme.warn, time.perf_counter() + seconds)

    def _button(self, wid, text, rect, action, *, primary=False, color=None, icon=None,
                scale=0.62, tooltip=None, shape="pill"):
        th = self.theme
        col = color or (th.accent if primary else None)
        if th.light:                         # flat sticker buttons (outline + hard shadow)
            colors = {}
            if col:
                colors.update(normal=col, hover=ui.mix(col, "#FFFFFF", 0.14),
                              pressed=ui.mix(col, th.ink, 0.18))
            return self.ui.add(ui.UIButton(
                wid, text, rect, shape=shape, icon=icon, colors=colors, font_scale=scale,
                tooltip=tooltip, border_radius=16, on_click=lambda b: self._queue(action)))
        colors = {"outline": col or th.accent}
        if col:
            colors.update(normal=col, hover=ui.mix(col, "#FFFFFF", 0.22), pressed=ui.mix(col, "#000000", 0.2),
                          text=th.bg)
        return self.ui.add(ui.UIButton(
            wid, text, rect, shape=shape, icon=icon, colors=colors, font_scale=scale, tooltip=tooltip,
            effects=ui.Effects(shadow_alpha=0.5, shadow_blur=12, shadow_offset=(0, 6)),
            hover_effects=ui.Effects(glow_color=col or th.accent, glow_radius=18, glow_intensity=0.9),
            on_click=lambda b: self._queue(action)))

    WORD_LABELS = {"spell": "Spell A-Z", "sign": "ASL signs", "both": "Spell or sign"}
    WORD_HELP = {"spell": "Words are fingerspelled letter by letter",
                 "sign": "Make each word's own ASL sign (50 signs)",
                 "both": "Fingerspell each word - or just make its sign to finish it"}

    def _words_button(self, rect, scale=0.6):
        """Cycles how words are played: spell / sign / both (saved)."""
        style = config.WORD_STYLE
        return self._button("words", f"Words: {self.WORD_LABELS.get(style, style)}", rect,
                            ("words",), scale=scale, shape="rounded_rect", color=self.theme.accent2,
                            tooltip="Click to switch: Spell A-Z / ASL signs / Spell or sign")

    def set_theme(self, name):
        """Switch every screen to theme ``name`` now and remember it."""
        config.THEME = name
        config.save_user_settings()
        self.theme = ui.use_theme(name)
        self.ui.theme = self.theme
        self._bg = None
        self.show(self.screen)

    def _queue(self, action):
        self.pending = action

    def _stepper(self, key, x, y, lo, hi):
        self._button(f"{key}_minus", "-", (x, y, 56, 56), ("step", key, -1, lo, hi), scale=0.9,
                     shape="circle")
        self._button(f"{key}_plus", "+", (x + 176, y, 56, 56), ("step", key, +1, lo, hi), scale=0.9,
                     shape="circle")

    # ------------------------------------------------------------------ screens
    def show(self, screen):
        room_text = self.ui.get("room").text if self.ui.get("room") is not None else None
        self.screen = screen
        self.ui.widgets.clear()
        th = self.theme
        if screen == "main":
            x, w = 110, 420
            self._button("learn", "Learn", (x, 300, w, 70), ("learn",), primary=True, scale=0.8,
                         tooltip="Practise letters, words and word signs with hints")
            self._button("multi", "Play Multiplayer", (x, 390, w, 70), ("screen", "multi"),
                         color=th.accent2, scale=0.8, tooltip="Host or join a game on your Wi-Fi")
            self._button("friend", "Chat with your Digital Friend", (x, 480, w, 70), ("friend",),
                         color=th.good, scale=0.8,
                         tooltip="One-on-one: your friend signs words to you, you sign them back")
            self.ui.add(ui.UITextInput("name", config.PLAYER_NAME, (x, 588, w, 46),
                                       placeholder="your name", max_len=16, label="YOUR NAME",
                                       on_submit=lambda b: self._save_name()))
            self._button("settings", "Settings", (x, 650, 200, 44), ("screen", "settings"), scale=0.58,
                         tooltip="Screen layout, word style, your own signs, credits")
            self._button("quit", "Quit", (x + 220, 650, 200, 44), ("quit",), scale=0.58)
        elif screen == "multi":
            self._button("host", "Host a game", (180, 280, 420, 90), ("setup", False),
                         primary=True, scale=0.85)
            self._button("join", "Join a game", (680, 280, 420, 90), ("screen", "join"),
                         color=th.accent2, scale=0.85)
            self._button("offline", "Just me + bots (offline)", (430, 480, 420, 80), ("setup", True),
                         color=th.good, scale=0.78,
                         tooltip="Practise against 1-9 bots on this computer - no Wi-Fi needed")
            self._button("back", "Back", (60, 640, 160, 50), ("screen", "main"), scale=0.6)
        elif screen == "host":
            if not self.offline:
                self.ui.add(ui.UITextInput("room", room_text or f"{self.name}'s room",
                                           (380, 212, 520, 50), max_len=28,
                                           label="ROOM NAME (shown to friends)"))
            self._match_controls(300)
            lo = 1 if self.offline else 0                # a match needs someone to play against
            self._steppers(self.bot_key, lo, 9, 448)
            self._difficulty_buttons(548)
            self._button("go", "Start match" if self.offline else "Start hosting", (440, 610, 400, 56),
                         ("host",), primary=True, scale=0.78, icon=">")
            self._words_button((870, 610, 290, 56))
            self._button("back", "Back", (60, 640, 160, 50), ("screen", "multi"), scale=0.6)
        elif screen == "join":
            box = self.ui.add(ui.UITextInput("code", "", (440, 280, 400, 72), max_len=24,
                                             placeholder="ABCD-EFGH", label="ROOM CODE",
                                             font_scale=1.0,
                                             on_change=_upper_code,
                                             on_submit=lambda b: self._queue(("join_code",))))
            box.focus = True                            # ready to type straight away
            self._button("joincode", "Join", (540, 380, 200, 60), ("join_code",), primary=True,
                         scale=0.75, icon=">")
            self._button("back", "Back", (60, 640, 160, 50), ("screen", "multi"), scale=0.6)
        elif screen == "settings":
            self._button("layout", "Edit Layout", (440, 200, 400, 60), ("layout",), primary=True,
                         scale=0.8)
            self._words_button((440, 310, 236, 56), scale=0.55)
            self._button("theme", f"Theme: {self.theme.label or self.theme.name.title()}", (688, 310, 152, 56),
                         ("theme",), scale=0.5, shape="rounded_rect", color=th.accent,
                         tooltip="Switch the look: Festival / Winter Blue / Autumn (saved)")
            # J / Z direction (config.REVERSE_STROKES) still works and is saved; it just has no button
            y = 420
            if config.DEV_TOOLS_AVAILABLE:
                self._button("calibrate", "Record my own signs", (440, y, 400, 56), ("calibrate",),
                             scale=0.62, shape="rounded_rect", color=th.good,
                             tooltip="Learn in developer mode: record letters and word signs")
                y += 110
            self._button("credits", "Credits", (440, y, 400, 56), ("screen", "credits"),
                         scale=0.62, shape="rounded_rect", color=th.accent2,
                         tooltip="Who made Sign Off, and the videos and tools it uses")
            self._button("back", "Back", (60, 640, 160, 50), ("screen", "main"), scale=0.6)
        elif screen == "credits":
            self._button("startasl", "Visit Start ASL", (440, 610, 400, 56), ("open_url", STARTASL_URL),
                         primary=True, scale=0.66, icon=">",
                         tooltip="startasl.com - free ASL lessons and the sign dictionary")
            self._button("back", "Back", (60, 640, 160, 50), ("screen", "settings"), scale=0.6)

    def _match_controls(self, y):
        """Survival / Sprint toggle row (the description is drawn in draw_match_info)."""
        for i, (mode, label) in enumerate((("survival", "Survival"), ("sprint", "Sprint"))):
            b = self._button(f"match_{mode}", label, (430 + i * 220, y, 200, 48), ("match", mode),
                             scale=0.62, shape="rounded_rect")
            b.toggle = True
            b.on = self.match_mode == mode

    def _difficulty_buttons(self, y):
        for i, (label, _) in enumerate(DIFFICULTY):
            b = self._button(f"diff{i}", label, (370 + i * 186, y, 170, 44), ("diff", i),
                             scale=0.58, shape="rounded_rect")
            b.toggle = True

    def _steppers(self, key, lo, hi, y):
        """Bot count, plus minutes for a sprint."""
        if self.match_mode == "sprint":
            self._stepper(key, 330, y, lo, hi)
            self._stepper("minutes", 718, y, 1, 10)
        else:
            self._stepper(key, 520, y, lo, hi)

    def match_settings(self) -> dict:
        return {"mode": self.match_mode, "duration": 60.0 * self.bots["minutes"]}

    def draw_match_info(self, c, y, key, label):
        th = self.theme
        ui.draw_text(c, "MATCH TYPE", (W / 2, y - 18), scale=0.45, anchor="center",
                     color=th.text if th.light else th.muted, shadow=False, thickness=2)
        if self.match_mode == "sprint":
            desc = f"Most words in {self.bots['minutes']} min wins - nobody gets knocked out"
        else:
            desc = "Last one standing - word timer shrinks 10s > 7s > 5s, last place takes damage"
        ui.draw_text(c, desc, (W / 2, y + 72), scale=0.5, anchor="center", color=th.text, shadow=False)
        sy = y + 148
        if self.match_mode == "sprint":
            self.draw_stepper(c, key, 330, sy, label)
            self.draw_stepper(c, "minutes", 718, sy, "MINUTES")
        else:
            self.draw_stepper(c, key, 520, sy, label)

    def _save_name(self):
        _ = self.name
        config.save_user_settings()

    # ------------------------------------------------------------------ actions
    def run_action(self, action):
        kind = action[0]
        if kind == "screen":
            self._save_name()
            self.show(action[1])
        elif kind == "quit":
            self._save_name()
            self.running = False
        elif kind == "step":
            _, key, d, lo, hi = action
            self.bots[key] = max(lo, min(hi, self.bots[key] + d))
        elif kind == "diff":
            self.difficulty = action[1]
        elif kind == "match":
            self.match_mode = action[1]
            self.show(self.screen)              # rebuild: sprint adds a minutes stepper
        elif kind == "toggle_cfg":
            setattr(config, action[1], not getattr(config, action[1]))
            config.save_user_settings()
            self.show(self.screen)
        elif kind == "layout":
            self.edit_layout()
        elif kind == "open_url":
            import webbrowser
            webbrowser.open(action[1])
        elif kind == "learn":
            self._save_name()
            self.launch_learn()
        elif kind == "calibrate":
            self.launch_learn(dev=True)
        elif kind == "theme":
            names = config.THEME_CHOICES
            cur = self.theme.name if self.theme.name in names else names[-1]
            self.set_theme(names[(names.index(cur) + 1) % len(names)])
        elif kind == "words":
            styles = config.WORD_STYLES
            cur = config.WORD_STYLE if config.WORD_STYLE in styles else styles[0]
            config.WORD_STYLE = styles[(styles.index(cur) + 1) % len(styles)]
            config.save_user_settings()
            self.show(self.screen)
        elif kind == "setup":                    # Host screen: online (False) or offline (True)
            self._save_name()
            self.offline = bool(action[1])
            self.show("host")
        elif kind == "host":
            self.play_offline() if self.offline else self.host_game()
        elif kind == "friend":
            self._save_name()
            self.launch_friend()
        elif kind == "join":
            self.join(action[1], action[2])
        elif kind == "join_code":
            self.join_code(self.ui.get("code").text if self.ui.get("code") else "")

    def launch_learn(self, dev=False):
        """Run Learn mode (game.LearnSession) inside the menu window, then come back.
        dev=True opens it in developer mode (record your own letters and word signs)."""
        from game import learn as game
        self.draw_busy("Opening Learn mode...")
        game.S = ui.render_scale()                 # same pixel density as the menu
        cv2.setMouseCallback(WINDOW, lambda *a: None)
        session = None
        try:
            session = game.LearnSession(self.camera_index, dev=dev, theme=self.theme.name)

            def on_mouse(event, x, y, flags, param):  # canvas pixels -> Learn's layout pixels
                kind = {cv2.EVENT_LBUTTONDOWN: "down", cv2.EVENT_MOUSEMOVE: "move"}.get(event)
                if kind:
                    session.mouse(kind, x / game.S, y / game.S)
            cv2.setMouseCallback(WINDOW, on_mouse)
            session.locate = lambda: (startasl.find_window(WINDOW), cv2.getWindowImageRect(WINDOW))
            while session.running:
                frame = game.surface_to_bgr(session.frame(time.perf_counter()))
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKeyEx(1)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False             # window closed: quit the app
                    break
                mapped = game.cv_key_to_pygame(key)
                if mapped is None:
                    continue
                k, shift = mapped
                if k == game.pygame.K_F11:
                    full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
                else:
                    session.key(k, shift)
        except Exception as exc:  # noqa: BLE001 - show it and stay in the menu
            config.log_error("Learn mode", exc, trace=True)
            self.say(f"Learn mode error: {exc}", self.theme.bad, 8)
        finally:
            if session is not None:
                session.close()
            if self.running:
                self.open()                          # re-attach the menu's mouse handler

    def play_offline(self):
        """Host screen, offline: a match against bots in this process (no server, no network)."""
        from game.multiplayer import LocalClient
        ms = self.match_settings()
        client = LocalClient(self.name, bots=max(1, self.bots["solo"]), bot_speed=self.bot_speed,
                             match_mode=ms["mode"], duration=ms["duration"],
                             word_style=config.WORD_STYLE)
        self.play(client, mode="solo")

    def launch_friend(self):
        """Chat with your Digital Friend (friend.py), inside the menu window, then come back."""
        self.draw_busy("Waking up your Digital Friend...")
        try:
            from friend import chat as friend
            friend.run(name=self.name, camera_index=self.camera_index, theme=self.theme.name,
                     window=WINDOW, close_window=False)
        except Exception as exc:  # noqa: BLE001 - show it and stay in the menu
            config.log_error("Digital Friend", exc, trace=True)
            self.say(f"Digital Friend error: {exc}", self.theme.bad, 8)
        self.open()
        self.show(self.screen)

    def host_game(self):
        from network import server
        from network.client import NetworkClient
        room_name = (self.ui.get("room").text.strip() if self.ui.get("room") else "") or \
            f"{self.name}'s room"
        self.draw_busy("Starting server...")
        ms = self.match_settings()
        srv = server.BackgroundServer(bots=self.bots["host"], bot_speed=self.bot_speed,
                                      name=room_name, mode=ms["mode"], duration=ms["duration"],
                                      word_style=config.WORD_STYLE).start()
        if srv.error:
            srv.stop()
            msg = "Port 8765 is already in use - is another game being hosted on this PC?" \
                if "10048" in srv.error or "in use" in srv.error else srv.error
            self.say(f"Could not host: {msg}", self.theme.bad, 8)
            return
        code = server.room_code()
        try:
            self.play(NetworkClient(srv.url, name=self.name), mode="battle",
                      host_info=f"HOSTING \"{room_name}\"  |  CODE {code}", host_code=code)
        finally:
            srv.stop()
        self.say("Server closed - everyone was disconnected.", self.theme.muted)

    def join_code(self, text):
        """Room code (or, as a fallback, an IP address) -> check the room exists -> join."""
        from network.client import join_url, probe_server
        text = text.strip()
        url = join_url(text)
        if url is None:
            self.say("That code doesn't look right - it's 8 letters/numbers like R2M0-256A. "
                     "Check it with the host." if text else "Type the room code from the host's screen")
            return
        self.draw_busy(f"Looking for room {text.upper()}...")
        info = probe_server(url)
        if info is None:
            self.say(f"No game found for {text.upper()} - is the host still hosting, "
                     "and are you on the same Wi-Fi?", self.theme.bad, 7)
            return
        if info.get("total", 0) >= info.get("max", 10):
            self.say(f"{info.get('name', 'That room')} is full.", self.theme.bad, 6)
            return
        self.join(url, info.get("name") or text.upper())

    def join(self, url, label):
        from network.client import NetworkClient
        self.play(NetworkClient(url, name=self.name), mode="battle")
        self.say(f"Left {label}.", self.theme.muted)

    def play(self, client, mode, host_info=None, host_code=None):
        from game import multiplayer as multiplayer_ui
        self.draw_busy("Starting camera + hand tracker...")
        try:
            multiplayer_ui.run(client, camera_index=self.camera_index, layout_path=self.layout_path,
                               theme=self.theme.name, mode=mode, window=WINDOW,
                               host_info=host_info, host_code=host_code, close_window=False)
        except Exception as exc:  # noqa: BLE001 - show it and stay in the menu
            config.log_error("multiplayer", exc, trace=True)
            self.say(f"Game error: {exc}", self.theme.bad, 8)
        self.open()
        self.show(self.screen)

    @property
    def bot_speed(self) -> float:
        return DIFFICULTY[self.difficulty][1]

    @property
    def bot_key(self) -> str:
        """Which bot-count stepper the Host screen uses (offline keeps its own count)."""
        return "solo" if self.offline else "host"

    def edit_layout(self):
        """Settings > Edit Layout: the in-game screen with 9 sample opponents and the
        layout editor open. Save / Reset / Exit are on the editor's toolbar."""
        from game import multiplayer as multiplayer_ui
        from asl import db
        conn = db.connect()
        try:
            signs = db.load_signs(conn)
        finally:
            conn.close()
        client = multiplayer_ui.LocalClient(self.name, bots=9)
        hud = multiplayer_ui.BattleHUD(client, signs, layout_path=self.layout_path,
                                       theme=self.theme.name)
        hud.preview_text = "Your camera appears here"
        hud.editor.toggle()
        hud.ui.attach(WINDOW)
        canvas = ui.new_canvas(W, H)
        try:
            while hud.editor.active:
                now = time.perf_counter()
                hud.update(None, [], None, now)
                hud.draw(canvas, None, None, now)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKeyEx(15)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False
                    return
                hud.handle_key(key)                  # ESC leaves the editor
        finally:
            if self.running:
                self.open()

    # ------------------------------------------------------------------ window + loop
    def open(self):
        from game.multiplayer import open_window
        open_window(WINDOW, W, H)
        self.ui.attach(WINDOW)
        self.canvas = ui.new_canvas(W, H)

    def draw_busy(self, text):
        c = self.background().copy()
        big_title(c, "Sign Off", (W / 2, H / 2 - 40), 2.4, self.theme, anchor="center")
        ui.draw_text(c, text, (W / 2, H / 2 + 40), scale=0.7, anchor="center", color=self.theme.muted)
        cv2.imshow(WINDOW, c)
        cv2.waitKey(1)

    def background(self):
        size = (ui.px(W), ui.px(H), self.theme.name)
        if self._bg is None or self._bg[0] != size:
            th = self.theme
            if th.light:
                img = ui.festival_background(size[0], size[1], th.name)
            else:
                img = ui.create_radial_gradient(size[0], size[1], th.bg2, th.bg,
                                                center=(size[0] * .25, size[1] * .2))
            self._bg = (size, img)
        return self._bg[1]

    def run(self):
        self.open()
        while self.running:
            now = time.perf_counter()
            c = self.canvas
            c[:] = self.background()
            self.draw_screen(c, now)
            self.ui.draw(c, now)
            text, col, until = self.message
            if now < until:
                ui.draw_text(c, text, (W / 2, 690), scale=0.55, color=col, anchor="center",
                             max_width=W - 80)
            cv2.imshow(WINDOW, c)
            key = cv2.waitKeyEx(15)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if self.ui.handle_key(key):
                pass
            elif key != -1 and (key & 0xFF) == 27 and key <= 0xFF:
                if self.screen == "main":
                    self.running = False
                else:
                    self.show({"host": "multi", "join": "multi", "credits": "settings"}.get(self.screen, "main"))
            action, self.pending = self.pending, None
            if action:
                self.run_action(action)
        self._save_name()
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------ per-screen drawing
    def title(self, c, text, sub=None):
        th = self.theme
        big_title(c, text, (W / 2, 104), 1.65, th, anchor="center")
        if sub:
            ui.draw_text(c, sub, (W / 2, 160), scale=0.6, anchor="center",
                         color=th.text if th.light else th.muted, shadow=False)

    def draw_screen(self, c, now):
        th = self.theme
        if self.screen == "main":
            col = 110 + 420 / 2                     # centre of the button column
            big_title(c, "Sign Off", (col, 172), 3.2, th, anchor="center")
            ui.draw_text(c, "Learn and battle with ASL fingerspelling", (col, 248), scale=0.66,
                         anchor="center", color=th.text if th.light else th.muted, shadow=False,
                         thickness=2, max_width=420)
            self.draw_hand_panel(c, (W - 110 - 480, 90, 480, 540), now)   # same 110 px margins
        elif self.screen == "multi":
            self.title(c, "Play Multiplayer", "Up to 10 players on the same Wi-Fi network")
            ui.draw_text(c, "Run the match on this computer.", (390, 395), scale=0.5,
                         anchor="center", color=th.muted, shadow=False)
            ui.draw_text(c, "Friends join with your room code.", (390, 422), scale=0.5,
                         anchor="center", color=th.muted, shadow=False)
            ui.draw_text(c, "Type the room code from", (890, 395), scale=0.5,
                         anchor="center", color=th.muted, shadow=False)
            ui.draw_text(c, "the host's screen.", (890, 422), scale=0.5,
                         anchor="center", color=th.muted, shadow=False)
            ui.draw_text(c, "Practise against bots on this computer - no Wi-Fi needed.", (W / 2, 584),
                         scale=0.5, anchor="center", color=th.muted, shadow=False)
        elif self.screen == "host":
            if self.offline:
                self.title(c, "Play with bots", "Offline battle against bots - no network needed")
            else:
                self.title(c, "Host a game", "Your computer runs the match - keep this window open")
            self.draw_match_info(c, 300, self.bot_key,
                                 "NUMBER OF BOTS" if self.offline else "BOTS TO FILL EMPTY SEATS")
            ui.draw_text(c, "BOT DIFFICULTY", (W / 2, 530), scale=0.45, anchor="center",
                         color=th.text if th.light else th.muted, shadow=False, thickness=2)
            for i in range(len(DIFFICULTY)):
                self.ui.get(f"diff{i}").on = i == self.difficulty
            if not self.offline:
                from network import server
                ui.draw_text(c, f"Your room code will be  {server.room_code()}  - friends type it to join",
                             (W / 2, 690), scale=0.5, anchor="center", color=th.muted, shadow=False)
            else:
                ui.draw_text(c, self.WORD_HELP.get(config.WORD_STYLE, ""), (1015, 676), scale=0.4,
                             anchor="center", color=th.muted, shadow=False, max_width=300)
        elif self.screen == "join":
            self.title(c, "Join a game", "Type the room code shown on the host's screen")
            for i, line in enumerate((
                    "Room codes are 8 letters and numbers, like  R2M0-256A.",
                    "You need to be on the same Wi-Fi (or hotspot) as the host.")):
                ui.draw_text(c, line, (W / 2, 490 + i * 32), scale=0.5, anchor="center",
                             color=th.muted, shadow=False)
        elif self.screen == "settings":
            self.title(c, "Settings")
            ui.draw_text(c, "Move and resize the game screen: camera, opponents, buttons.",
                         (W / 2, 284), scale=0.48, anchor="center", color=th.muted, shadow=False)
            ui.draw_text(c, self.WORD_HELP.get(config.WORD_STYLE, "") + ".   Theme: the look of every screen.",
                         (W / 2, 390), scale=0.45, anchor="center", color=th.muted, shadow=False)
            y = 500
            if config.DEV_TOOLS_AVAILABLE:
                ui.draw_text(c, "Record your own version of any letter or word sign (opens Learn, F12 leaves).",
                             (W / 2, y), scale=0.45, anchor="center", color=th.muted, shadow=False)
                y += 110
            ui.draw_text(c, "Sign videos by Start ASL, and the other tools Sign Off is built on.",
                         (W / 2, y), scale=0.45, anchor="center", color=th.muted, shadow=False)
        elif self.screen == "credits":
            self.title(c, "Credits", "Sign Off - made for HackRift by Team Vibemakers")
            y = 206
            for i, (head, line) in enumerate(CREDITS):
                star = i == 0                               # Start ASL gets the big card
                h = 112 if star else 66
                if th.light:
                    ui.draw_sticker(c, (220, y, 840, h - 14), "#FFFFFF" if star else th.panel, th,
                                    border_radius=16, depth=4 if star else 2)
                else:
                    ui.draw_shape(c, "rounded_rect", (220, y, 840, h - 14), th.panel, outline=th.panel_hi,
                                  border_radius=14)
                label = th.accent if star else (th.text if th.light else th.muted)
                if star:                                    # heading above a two-line thank-you
                    ui.draw_text(c, head.upper(), (248, y + 12), scale=0.46, thickness=2, color=label,
                                 shadow=False)
                    first, _, rest = line.partition(". ")
                    for k, part in enumerate((first + ".", rest) if rest else (line,)):
                        ui.draw_text(c, part, (248, y + 36 + k * 28), scale=0.6, color=th.text,
                                     shadow=False, max_width=790)
                else:                                       # heading | line, side by side
                    ui.draw_text(c, head.upper(), (248, y + 15), scale=0.42, thickness=2, color=label,
                                 shadow=False)
                    ui.draw_text(c, line, (460, y + 13), scale=0.52, color=th.text, shadow=False,
                                 max_width=580)
                y += h

    def draw_stepper(self, c, key, x, y, label):
        th = self.theme
        ui.draw_text(c, label, (x + 116, y - 22), scale=0.45, anchor="center",
                     color=th.text if th.light else th.muted, shadow=False, thickness=2)
        if th.light:
            ui.draw_sticker(c, (x + 66, y, 100, 56), "#FFFFFF", th, border_radius=14, depth=4)
        else:
            ui.draw_shape(c, "rounded_rect", (x + 66, y, 100, 56), th.panel, outline=th.panel_hi,
                          border_radius=12)
        ui.draw_text(c, str(self.bots[key]), (x + 116, y + 28), scale=1.1, thickness=3,
                     font=ui.FONT_BOLD, anchor="center", color=th.text, shadow=False)

    def draw_hand_panel(self, c, rect, now):
        """Glass card with a hand fingerspelling S-I-G-N-O-F-F on a loop."""
        th = self.theme
        x, y, w, h = rect
        if th.light:
            sky = th.soft_color
            ui.draw_sticker(c, rect, ui._gradient_cached(ui.px(w), ui.px(h), ui.mix(sky, "#FFFFFF", .25),
                                                         sky, "vertical"),
                            th, border_radius=28, depth=8, outline_width=3)
        else:
            ui.draw_shape(c, "rounded_rect", rect, ui._gradient_cached(w, h, th.panel_hi, th.panel,
                                                                       "vertical"),
                          outline=th.panel_hi, border_radius=26,
                          effects=ui.Effects(shadow_alpha=0.55, shadow_blur=18, shadow_offset=(0, 10)))
        per = 1.1
        i = int(now / per) % len(SPELL)
        k = min(1.0, (now % per) / 0.35)
        k = k * k * (3 - 2 * k)
        a, b = SPELL[i - 1], SPELL[i]
        pa, pb = self.poses.get(a), self.poses.get(b)
        if pa and pb:
            from game.multiplayer import draw_bot_skeleton
            pts = [[(1 - k) * p[0] + k * q[0], (1 - k) * p[1] + k * q[1]] for p, q in zip(pa, pb)]
            if th.light:
                draw_bot_skeleton(c, (x + 40, y + 40, w - 80, h - 190), pts, "#FFFFFF",
                                  joint=th.accent2, joint_outline=th.ink)
            else:
                draw_bot_skeleton(c, (x + 40, y + 40, w - 80, h - 190), pts, th.accent)
        # the word with the current letter highlighted
        from game.multiplayer import draw_word
        if th.light:
            ui.draw_sticker(c, (x + 40, y + h - 120, w - 80, 80), th.panel, th, border_radius=20,
                            depth=4)
        draw_word(c, list(SPELL), i, (x + w / 2, y + h - 80), 1.05, th, max_width=w - 100)


def big_title(c, text, pos, scale, th, anchor="midleft"):
    """Chunky display heading; on light themes it gets a hard pink offset shadow."""
    if th.light:
        o = 1.5 + scale * 1.2
        ui.draw_text(c, text, (pos[0] + o, pos[1] + o), scale=scale, font=ui.FONT_BOLD,
                     anchor=anchor, color=th.accent2, shadow=False)
        ui.draw_text(c, text, pos, scale=scale, font=ui.FONT_BOLD, anchor=anchor, color=th.accent,
                     shadow=False)
    else:
        ui.draw_text(c, text, pos, scale=scale, thickness=3, font=ui.FONT_BOLD, anchor=anchor,
                     color=th.accent)


def _upper_code(box):
    """Room codes are shown upper-case as they're typed (addresses are left alone)."""
    if "/" not in box.text:
        box.text = box.text.upper()


def main():
    from game.learn import ensure_assets
    ensure_assets()
    Menu().run()


if __name__ == "__main__":
    main()
