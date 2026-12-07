"""Main menu (menu.py), LAN discovery, text input, HiDPI render scale and the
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
import menu  # noqa: E402
import network_client  # noqa: E402
import server  # noqa: E402
import ui_toolkit as ui  # noqa: E402


class Addresses(unittest.TestCase):
    def test_normalize_address(self):
        self.assertEqual(menu.normalize_address("192.168.1.20"), "ws://192.168.1.20:8765")
        self.assertEqual(menu.normalize_address(" 10.0.0.5:9000 "), "ws://10.0.0.5:9000")
        self.assertEqual(menu.normalize_address("ws://host:1"), "ws://host:1")
        self.assertIsNone(menu.normalize_address("   "))


class Discovery(unittest.TestCase):
    def test_background_server_is_discovered_as_local(self):
        srv = server.BackgroundServer(bots=2, name="Test room", port=0, discovery_port=0,
                                      verbose=False)
        # port=0 / discovery_port=0 -> ephemeral ports, read back after start
        srv.start(timeout=5)
        try:
            self.assertIsNone(srv.error)
            dport = srv.gs.discovery_port
            found = network_client.discover_servers(timeout=0.6, port=dport, targets=["127.0.0.1"])
            mine = [s for s in found if s["id"] == srv.gs.server_id]
            self.assertEqual(len(mine), 1)
            s = mine[0]
            self.assertEqual(s["name"], "Test room")
            self.assertEqual(s["bots"], 2)
            self.assertTrue(s["local"])
            self.assertEqual(s["url"], f"ws://127.0.0.1:{srv.port}")
        finally:
            srv.stop()

    def test_port_in_use_reports_error(self):
        a = server.BackgroundServer(bots=0, port=0, discovery_port=0, verbose=False).start(timeout=5)
        try:
            b = server.BackgroundServer(bots=0, port=a.port, discovery_port=0, verbose=False)
            b.start(timeout=5)
            self.assertIsNotNone(b.error)
            b.stop()
        finally:
            a.stop()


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
        self.m.show("main")                                   # stops any LAN scanner

    def test_main_screen_buttons_in_order(self):
        ids = [w.id for w in self.m.ui.widgets]
        for wid in ("learn", "multi", "solo", "quit", "name"):
            self.assertIn(wid, ids)
        y = {w.id: w.rect[1] for w in self.m.ui.widgets}
        self.assertLess(y["learn"], y["multi"])
        self.assertLess(y["multi"], y["solo"])

    def test_navigation_and_steppers(self):
        self.m.run_action(("screen", "multi"))
        self.assertEqual(self.m.screen, "multi")
        self.assertIsNotNone(self.m.ui.get("host"))
        self.assertIsNotNone(self.m.ui.get("join"))
        self.m.run_action(("screen", "solo"))
        self.m.bots["solo"] = 9
        self.m.run_action(("step", "solo", +1, 1, 9))
        self.assertEqual(self.m.bots["solo"], 9)
        self.m.run_action(("step", "solo", -1, 1, 9))
        self.assertEqual(self.m.bots["solo"], 8)
        self.m.run_action(("diff", 2))
        self.assertEqual(self.m.difficulty, 2)

    def test_match_type_choice(self):
        self.m.run_action(("screen", "solo"))
        self.assertIsNone(self.m.ui.get("minutes_plus"))          # survival: no minutes
        self.m.run_action(("match", "sprint"))
        self.assertEqual(self.m.screen, "solo")
        self.assertIsNotNone(self.m.ui.get("minutes_plus"))
        self.m.run_action(("step", "minutes", +1, 1, 10))
        self.assertEqual(self.m.match_settings(), {"mode": "sprint", "duration": 180.0})
        with mock.patch("multiplayer_ui.LocalClient") as lc, mock.patch.object(self.m, "play"):
            self.m.run_action(("solo",))
            self.assertEqual(lc.call_args.kwargs["match_mode"], "sprint")
            self.assertEqual(lc.call_args.kwargs["duration"], 180.0)
        self.m.run_action(("match", "survival"))

    def test_join_screen_scans_and_requires_address(self):
        self.m.run_action(("screen", "join"))
        self.assertIsNotNone(self.m.scanner)
        with mock.patch.object(self.m, "join") as join:
            self.m.run_action(("join_addr",))
            join.assert_not_called()                          # empty box -> hint only
            self.assertIn("IP", self.m.message[0])
            self.m.ui.get("addr").text = "192.168.1.20"
            self.m.run_action(("join_addr",))
            join.assert_called_once_with("ws://192.168.1.20:8765", "192.168.1.20")
        self.m.run_action(("screen", "multi"))
        self.assertIsNone(self.m.scanner)

    def test_screens_render(self):
        c = ui.new_canvas(1280, 720)
        for scr in ("main", "multi", "host", "solo", "join"):
            self.m.show(scr)
            c[:] = 0
            self.m.draw_screen(c, time.perf_counter())
            self.m.ui.draw(c, time.perf_counter())
            self.assertGreater(int(c.max()), 0, scr)


class LearnModeScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        import game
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
        import game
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
            sess = g.LearnSession(camera_index=0)
            img = g.surface_to_bgr(sess.frame(time.perf_counter()))
            self.assertEqual(img.shape, (g.sc(g.H), g.sc(g.W), 3))
            self.assertTrue(img.flags["C_CONTIGUOUS"])
            self.assertEqual(tuple(int(v) for v in img[2, 2]), tuple(reversed(g.BG)))   # BGR
            before = sess.game.target
            sess.key(pg.K_h)
            self.assertTrue(sess.game.show_tip_always)
            sess.key(pg.K_ESCAPE)
            self.assertFalse(sess.running)
            sess.close()
            self.assertTrue(sess.worker.stopped)
            self.assertIsNotNone(before)


if __name__ == "__main__":
    unittest.main()
