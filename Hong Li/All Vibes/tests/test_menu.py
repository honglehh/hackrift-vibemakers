"""Main menu (menu.py), room codes, text input, HiDPI render scale and the
Learn-mode (game.py) scaling helpers. No camera or window needed."""
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from game import menu  # noqa: E402
from network import client as network_client  # noqa: E402
from network import server  # noqa: E402
from ui import toolkit as ui  # noqa: E402


class RoomCodes(unittest.TestCase):
    def test_round_trip_and_format(self):
        for ip in ("192.168.1.20", "172.20.10.12", "10.0.0.1", "127.0.0.1"):
            code = network_client.room_code(ip)
            self.assertRegex(code, r"^[0-9A-Z]{4}-[0-9A-Z]{4}$")
            self.assertEqual(network_client.parse_code(code), ip)
            # forgiving input: lower case, no dash, spaces, O/I/L look-alikes
            loose = code.lower().replace("-", " ").replace("0", "o").replace("1", "l")
            self.assertEqual(network_client.parse_code(loose), ip)

    def test_every_single_typo_is_rejected(self):
        code = network_client.room_code("192.168.1.20").replace("-", "")
        for i in range(len(code)):
            for ch in network_client.CODE_ALPHABET:
                typo = code[:i] + ch + code[i + 1:]
                if typo != code:
                    self.assertIsNone(network_client.parse_code(typo), typo)

    def test_join_url(self):
        code = network_client.room_code("192.168.1.20")
        self.assertEqual(network_client.join_url(code), "ws://192.168.1.20:8765")
        self.assertEqual(network_client.join_url("192.168.1.20"), "ws://192.168.1.20:8765")
        self.assertEqual(network_client.join_url(" 10.0.0.5:9000 "), "ws://10.0.0.5:9000")
        self.assertEqual(network_client.join_url("ws://host:1"), "ws://host:1")
        for bad in ("", "   ", "hello", "ABCD-EFG", "999.1.1.1"):
            self.assertIsNone(network_client.join_url(bad), bad)


class Hosting(unittest.TestCase):
    def test_probe_describes_a_running_server(self):
        srv = server.BackgroundServer(bots=2, name="Test room", port=0, verbose=False).start(timeout=5)
        try:
            self.assertIsNone(srv.error)
            info = network_client.probe_server(f"ws://127.0.0.1:{srv.port}")
            self.assertEqual(info["name"], "Test room")
            self.assertEqual(info["bots"], 2)
            self.assertEqual(info["state"], "WAITING")
        finally:
            srv.stop()
        self.assertIsNone(network_client.probe_server(f"ws://127.0.0.1:{srv.port}", timeout=0.5))

    def test_port_in_use_reports_error(self):
        a = server.BackgroundServer(bots=0, port=0, verbose=False).start(timeout=5)
        try:
            b = server.BackgroundServer(bots=0, port=a.port, verbose=False)
            b.start(timeout=5)
            self.assertIsNotNone(b.error)
            b.stop()
        finally:
            a.stop()

    def test_room_code_is_this_machines_address(self):
        self.assertEqual(network_client.parse_code(server.room_code()), server.lan_ip())


class TextInput(unittest.TestCase):
    def test_typing_backspace_submit(self):
        submitted = []
        box = ui.UITextInput("t", "", (0, 0, 200, 40), max_len=4, allowed="0123456789.",
                             on_submit=lambda b: submitted.append(b.text))
        mgr = ui.UIManager()
        mgr.add(box)
        self.assertFalse(mgr.handle_key(ord("1")))           # not focused yet
        box.click()
        self.assertIs(mgr.focused, box)
        for ch in "1x2.34":
            mgr.handle_key(ord(ch))
        self.assertEqual(box.text, "12.3")                   # 'x' filtered, max_len 4
        mgr.handle_key(8)
        self.assertEqual(box.text, "12.")
        mgr.handle_key(13)
        self.assertEqual(submitted, ["12."])
        self.assertIsNone(mgr.focused)


class RenderScale(unittest.TestCase):
    def tearDown(self):
        ui.set_render_scale(1.0)

    def test_canvas_and_mouse_are_scaled(self):
        ui.set_render_scale(1.5)
        c = ui.new_canvas(1280, 720)
        self.assertEqual(c.shape[:2], (1080, 1920))
        self.assertEqual(ui.logical_size(c), (1280, 720))
        clicked = []
        mgr = ui.UIManager()
        mgr.add(ui.UIButton("b", "OK", (100, 100, 100, 40), on_click=lambda b: clicked.append(1)))
        mgr.draw(c, 0.0)
        # a pixel-space click at (225, 180) is logical (150, 120): inside the button
        import cv2
        with mock.patch.object(cv2, "setMouseCallback") as smc:
            mgr.attach("w")
            cb = smc.call_args[0][1]
        cb(cv2.EVENT_LBUTTONDOWN, 225, 180, 0, None)
        cb(cv2.EVENT_LBUTTONUP, 225, 180, 0, None)
        self.assertEqual(clicked, [1])

    def test_shapes_land_on_scaled_pixels(self):
        ui.set_render_scale(2.0)
        c = ui.new_canvas(100, 100)
        ui.draw_shape(c, "rect", (10, 10, 20, 20), (255, 255, 255))
        self.assertTrue((c[25, 25] == 255).all())             # logical (12, 12)
        self.assertTrue((c[59, 59] == 255).all())             # logical (29.5, 29.5)
        self.assertTrue((c[61, 61] == 0).all())

    def test_text_is_sharper_not_bigger(self):
        w1, h1 = ui.text_size("Sign Off", 1.0, 2)
        ui.set_render_scale(1.5)
        w2, h2 = ui.text_size("Sign Off", 1.0, 2)
        self.assertAlmostEqual(w1, w2, delta=3)              # same logical size
        self.assertAlmostEqual(h1, h2, delta=3)


@mock.patch.object(config, "save_user_settings", lambda: None)
class MenuScreens(unittest.TestCase):
    def setUp(self):
        self.m = menu.Menu()

    def tearDown(self):
        self.m.show("main")

    def test_main_screen_buttons_in_order(self):
        ids = [w.id for w in self.m.ui.widgets]
        for wid in ("learn", "multi", "friend", "settings", "quit", "name"):
            self.assertIn(wid, ids)
        self.assertNotIn("solo", ids)                            # Solo is part of Multiplayer now
        y = {w.id: w.rect[1] for w in self.m.ui.widgets}
        self.assertLess(y["learn"], y["multi"])
        self.assertLess(y["multi"], y["friend"])

    def test_navigation_and_steppers(self):
        self.m.run_action(("screen", "multi"))
        self.assertEqual(self.m.screen, "multi")
        self.assertIsNotNone(self.m.ui.get("host"))
        self.assertIsNotNone(self.m.ui.get("join"))
        self.assertIsNotNone(self.m.ui.get("offline"))           # Solo lives here now
        self.m.run_action(("setup", True))
        self.assertEqual(self.m.screen, "host")
        self.m.bots["solo"] = 9
        self.m.run_action(("step", "solo", +1, 1, 9))
        self.assertEqual(self.m.bots["solo"], 9)
        self.m.run_action(("step", "solo", -1, 1, 9))
        self.assertEqual(self.m.bots["solo"], 8)
        self.m.run_action(("diff", 2))
        self.assertEqual(self.m.difficulty, 2)

    def test_match_type_choice(self):
        self.m.run_action(("setup", True))
        self.assertIsNone(self.m.ui.get("minutes_plus"))          # survival: no minutes
        self.m.run_action(("match", "sprint"))
        self.assertEqual(self.m.screen, "host")
        self.assertIsNotNone(self.m.ui.get("minutes_plus"))
        self.m.run_action(("step", "minutes", +1, 1, 10))
        self.assertEqual(self.m.match_settings(), {"mode": "sprint", "duration": 180.0})
        with mock.patch("game.multiplayer.LocalClient") as lc, mock.patch.object(self.m, "play"):
            self.m.run_action(("host",))                          # offline: starts a local match
            self.assertEqual(lc.call_args.kwargs["match_mode"], "sprint")
            self.assertEqual(lc.call_args.kwargs["duration"], 180.0)
        self.m.run_action(("match", "survival"))

    def test_join_by_code(self):
        self.m.run_action(("screen", "join"))
        box = self.m.ui.get("code")
        self.assertTrue(box.focus)                               # type straight away
        code = network_client.room_code("192.168.1.20")
        with mock.patch.object(self.m, "join") as join, \
                mock.patch("network.client.probe_server") as probe:
            self.m.run_action(("join_code",))
            join.assert_not_called()                             # empty box -> hint only
            box.text = "R2M0-256B"                               # one typo
            self.m.run_action(("join_code",))
            join.assert_not_called()
            probe.assert_not_called()                            # bad codes never touch the network
            self.assertIn("doesn't look right", self.m.message[0])
            probe.return_value = None                            # valid code, nobody there
            box.text = code
            self.m.run_action(("join_code",))
            join.assert_not_called()
            self.assertIn("No game found", self.m.message[0])
            probe.return_value = {"name": "Ana's room", "total": 3, "max": 10}
            self.m.run_action(("join_code",))
            join.assert_called_once_with("ws://192.168.1.20:8765", "Ana's room")

    def test_typed_code_is_upper_cased(self):
        self.m.run_action(("screen", "join"))
        box = self.m.ui.get("code")
        for ch in "r2m0":
            box.key(ord(ch))
        self.assertEqual(box.text, "R2M0")

    def test_theme_button_cycles_and_saves(self):
        """Settings > Theme steps Festival > Winter Blue > Autumn, restyles the menu and is saved."""
        before = config.THEME
        try:
            with mock.patch.object(config, "save_user_settings") as save:
                self.m.set_theme("FESTIVAL")
                self.m.run_action(("screen", "settings"))
                self.assertIn("Festival", self.m.ui.get("theme").text)
                self.m.run_action(("theme",))
                self.assertEqual((config.THEME, self.m.theme.name, self.m.ui.theme.name), ("WINTER",) * 3)
                self.assertIn("Winter Blue", self.m.ui.get("theme").text)
                self.m.run_action(("theme",))
                self.assertEqual(config.THEME, "AUTUMN")
                self.m.run_action(("theme",))
                self.assertEqual(config.THEME, "FESTIVAL")
                self.assertTrue(save.called)
            for name in config.THEME_CHOICES:          # each theme draws a full background
                bg = ui.festival_background(320, 180, name)
                self.assertEqual(bg.shape, (180, 320, 3))
        finally:
            config.THEME = before
            ui.use_theme(before)

    def test_learn_follows_the_theme(self):
        from game import learn as g
        try:
            self.assertEqual(g.set_theme("AUTUMN"), "AUTUMN")
            self.assertEqual(g.BG, tuple(int(v) for v in ui.parse_color(ui.AUTUMN.bg)[::-1]))
            self.assertEqual(g.set_theme("CYBER_DARK"), "FESTIVAL")     # Learn only draws light themes
        finally:
            g.set_theme("FESTIVAL")

    def test_settings_order_and_credits(self):
        """Settings: Edit Layout, Words, Record my own signs, then Credits last; Credits thanks Start ASL."""
        with mock.patch.object(config, "DEV_TOOLS_AVAILABLE", True):
            self.m.run_action(("screen", "settings"))
            ys = [self.m.ui.get(w).rect[1] for w in ("layout", "words", "calibrate", "credits")]
            self.assertEqual(ys, sorted(ys))
        with mock.patch.object(config, "DEV_TOOLS_AVAILABLE", False):
            self.m.run_action(("screen", "settings"))
            self.assertIsNone(self.m.ui.get("calibrate"))
            self.assertEqual(self.m.ui.get("credits").rect[1], 420)         # moves up, no gap
        self.m.run_action(("screen", "credits"))
        self.assertIn("Start ASL", menu.CREDITS[0][1])
        self.assertIn("YouTube", menu.CREDITS[0][1])
        self.m.draw_screen(ui.new_canvas(menu.W, menu.H), 0.0)
        with mock.patch("webbrowser.open") as web:
            self.m.run_action(("open_url", menu.STARTASL_URL))
            web.assert_called_once_with(menu.STARTASL_URL)

    def test_settings_screen(self):
        self.m.run_action(("screen", "settings"))
        self.assertIsNotNone(self.m.ui.get("layout"))
        before = config.REVERSE_STROKES
        try:
            self.m.run_action(("toggle_cfg", "REVERSE_STROKES"))
            self.assertEqual(config.REVERSE_STROKES, not before)
            self.assertIsNone(self.m.ui.get("cfg_REVERSE_STROKES"))       # the setting stays, the button went
        finally:
            config.REVERSE_STROKES = before
        with mock.patch.object(self.m, "edit_layout") as edit:
            self.m.run_action(("layout",))
            edit.assert_called_once()

    def test_words_button_cycles_style(self):
        before = config.WORD_STYLE
        try:
            with mock.patch.object(config, "save_user_settings"):
                for scr in ("host", "settings"):
                    self.m.run_action(("screen", scr))
                    self.assertIsNotNone(self.m.ui.get("words"))
                config.WORD_STYLE = "spell"
                seen = []
                for _ in range(3):
                    self.m.run_action(("words",))
                    seen.append(config.WORD_STYLE)
                self.assertEqual(seen, ["sign", "both", "spell"])
                self.assertIn("Spell A-Z", self.m.ui.get("words").text)
        finally:
            config.WORD_STYLE = before
        with mock.patch.object(self.m, "launch_learn") as learn:
            self.m.run_action(("calibrate",))
            learn.assert_called_once_with(dev=True)

    def test_difficulty_presets(self):
        self.assertEqual([d[0] for d in menu.DIFFICULTY], ["Easy", "Medium", "Hard"])
        self.assertEqual([d[1] for d in menu.DIFFICULTY],
                         [server.BOT_SPEEDS[k] for k in ("easy", "medium", "hard")])
        self.m.run_action(("screen", "host"))
        self.assertIsNotNone(self.m.ui.get("diff0"))             # host picks bot skill too
        self.m.run_action(("diff", 0))
        with mock.patch("network.server.BackgroundServer") as bs:
            bs.return_value.start.return_value.error = "stop here"
            self.m.run_action(("host",))
            self.assertEqual(bs.call_args.kwargs["bot_speed"], server.BOT_SPEEDS["easy"])

    def test_screens_render(self):
        c = ui.new_canvas(1280, 720)
        for offline in (False, True):
            self.m.offline = offline
            for scr in ("main", "multi", "host", "join", "settings"):
                self.m.show(scr)
                c[:] = 0
                self.m.draw_screen(c, time.perf_counter())
                self.m.ui.draw(c, time.perf_counter())
                self.assertGreater(int(c.max()), 0, (scr, offline))
        self.m.offline = False

    def test_multiplayer_screen_offers_host_join_and_offline(self):
        self.m.run_action(("screen", "multi"))
        for wid in ("host", "join", "offline", "back"):
            self.assertIsNotNone(self.m.ui.get(wid), wid)
        self.m.run_action(("setup", False))
        self.assertFalse(self.m.offline)
        self.assertIsNotNone(self.m.ui.get("room"))               # online: name the room
        self.assertEqual(self.m.ui.get("go").text, "Start hosting")

    def test_offline_host_screen_has_solo_options_but_no_server(self):
        self.m.run_action(("setup", True))
        self.assertTrue(self.m.offline)
        self.assertIsNone(self.m.ui.get("room"))                  # nothing to name: no server
        self.assertEqual(self.m.ui.get("go").text, "Start match")
        for wid in ("match_survival", "match_sprint", "diff0", "diff1", "diff2", "words",
                    "solo_minus", "solo_plus"):                   # everything Solo used to offer
            self.assertIsNotNone(self.m.ui.get(wid), wid)
        self.assertIsNone(self.m.ui.get("host_minus"))
        # a match needs at least one bot
        self.m.bots["solo"] = 1
        self.m.ui.get("solo_minus").on_click(self.m.ui.get("solo_minus"))
        self.m.run_action(self.m.pending)
        self.assertEqual(self.m.bots["solo"], 1)

    def test_offline_start_uses_a_local_client_not_a_server(self):
        self.m.run_action(("setup", True))
        self.m.bots["solo"] = 4
        self.m.run_action(("diff", 2))
        with mock.patch("game.multiplayer.LocalClient") as lc, mock.patch.object(self.m, "play") as play, \
                mock.patch("network.server.BackgroundServer") as bs:
            self.m.run_action(("host",))
            bs.assert_not_called()
            self.assertEqual(lc.call_args.kwargs["bots"], 4)
            self.assertEqual(lc.call_args.kwargs["bot_speed"], server.BOT_SPEEDS["hard"])
            self.assertEqual(play.call_args.kwargs["mode"], "solo")

    def test_online_host_does_not_use_the_offline_path(self):
        self.m.run_action(("setup", False))
        with mock.patch.object(self.m, "host_game") as hg, mock.patch.object(self.m, "play_offline") as po:
            self.m.run_action(("host",))
            hg.assert_called_once()
            po.assert_not_called()

    def test_ai_friend_button_launches_the_friend(self):
        from friend import chat as friend
        with mock.patch.object(friend, "run") as run:
            self.m.run_action(("friend",))
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["window"], menu.WINDOW)
            self.assertFalse(run.call_args.kwargs["close_window"])


class LearnModeScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        from game import learn as game
        cls.pygame, cls.game = pygame, game
        pygame.font.init()

    def tearDown(self):
        self.game.S = 1.0

    def test_rects_scale(self):
        g = self.game
        g.S = 1.5
        self.assertEqual(g.srect((20, 96, 854, 480)), self.pygame.Rect(30, 144, 1281, 720))

    def test_fonts_report_logical_size(self):
        g = self.game
        g.S = 1.0
        w1 = g.SFont("segoeui,arial", 24).size("Fingerspelling")[0]
        g.S = 2.0
        f2 = g.SFont("segoeui,arial", 24)
        self.assertAlmostEqual(f2.size("Fingerspelling")[0], w1, delta=w1 * 0.08)
        surf = self.pygame.Surface((400, 200))
        r = g.text(surf, f2, "Hi", (100, 50), anchor="center")
        self.assertAlmostEqual(r.centerx, 100, delta=1)
        self.assertAlmostEqual(r.centery, 50, delta=1)


class _StubWorker:
    """Stands in for game.VisionWorker: no camera, ready at once."""

    def __init__(self, *a, **kw):
        import queue
        import threading
        self.events = queue.Queue()
        self.dev_events = queue.Queue()
        self.ready = threading.Event()
        self.error = None
        self.trail_letter = None
        self._rec_label = None
        self.stopped = False

        class _Dyn:
            def reset(self):
                pass
        self.dynamic = _Dyn()

    def start(self):
        self.ready.set()

    def latest(self):
        return None

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        pass

    def cancel_recording(self):
        self._rec_label = None


class LearnInMenuWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        from game import learn as game
        cls.game = game

    def test_cv_keys_map_to_pygame(self):
        g, pg = self.game, self.game.pygame
        self.assertEqual(g.cv_key_to_pygame(27), (pg.K_ESCAPE, False))
        self.assertEqual(g.cv_key_to_pygame(ord("f")), (pg.K_f, False))
        self.assertEqual(g.cv_key_to_pygame(ord("F")), (pg.K_f, True))      # Shift+F
        self.assertEqual(g.cv_key_to_pygame(0x250000), (pg.K_LEFT, False))
        self.assertEqual(g.cv_key_to_pygame(0x7B0000), (pg.K_F12, False))
        self.assertEqual(g.cv_key_to_pygame(ord("2")), (pg.K_2, False))
        self.assertIsNone(g.cv_key_to_pygame(-1))

    def test_session_draws_and_esc_returns(self):
        g, pg = self.game, self.game.pygame
        with mock.patch.object(g, "VisionWorker", _StubWorker),                 mock.patch.object(config, "save_user_settings", lambda: None):
            sess = g.LearnSession(camera_index=0, theme="FESTIVAL")
            img = g.surface_to_bgr(sess.frame(time.perf_counter()))
            self.assertEqual(img.shape, (g.sc(g.H), g.sc(g.W), 3))
            self.assertTrue(img.flags["C_CONTIGUOUS"])
            # festival background: warm yellow in the corner (BGR), close to the theme colour
            self.assertLess(max(abs(int(a) - b) for a, b in zip(img[2, 2], reversed(g.BG))), 40)
            before = sess.game.target
            sess.key(pg.K_h)                       # H (hints) and D (debug) are gone: nothing happens
            sess.key(pg.K_d)
            self.assertTrue(sess.running)
            sess.key(pg.K_ESCAPE)
            self.assertFalse(sess.running)
            sess.close()
            self.assertTrue(sess.worker.stopped)
            self.assertIsNotNone(before)


if __name__ == "__main__":
    unittest.main()
