"""Start ASL hover pop-up: the clip table, the local player page, the hover / hide
logic (with Edge, the window and the cursor faked) and the tiles in Learn and the HUD."""
import argparse
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asl import db  # noqa: E402
from asl import startasl as S  # noqa: E402
from asl import wordsigns as W  # noqa: E402


class Catalogue(unittest.TestCase):
    def test_every_word_sign_has_a_clip_but_two(self):
        ids = {s.sign_id for s in W.WORD_SIGNS}
        self.assertEqual(ids - set(S.VIDEOS), {"I-LOVE-YOU", "ME"})
        self.assertLessEqual(set(S.VIDEOS), ids)
        for sid, vid in S.VIDEOS.items():
            self.assertRegex(vid, r"^[\w-]{11}$", sid)
        self.assertEqual(len(set(S.VIDEOS.values())), len(S.VIDEOS))      # no copy-paste slips

    def test_which_clip(self):
        self.assertEqual(S.sign_for_word("thank you"), "THANK-YOU")
        self.assertIsNone(S.sign_for_word("zebra"))
        self.assertEqual(S.video_sign("FATHER"), "FATHER")                  # making the sign
        self.assertEqual(S.video_sign("G", "GOOD", "GOOD"), "GOOD")          # spell or sign
        self.assertEqual(S.video_sign("E", None, "eat"), "EAT")              # just spelling it
        self.assertIsNone(S.video_sign("A", None, "ABC"))
        self.assertIsNone(S.video_sign("I-LOVE-YOU"))                       # no clip

    def test_to_screen(self):
        self.assertEqual(S.to_screen((640, 360, 100, 50), (10, 20, 2560, 1440), (1280, 720)),
                         (1290, 740, 200, 100))
        self.assertIsNone(S.to_screen((0, 0, 1, 1), None, (1280, 720)))


class PlayerPage(unittest.TestCase):
    def test_page_and_state(self):
        tok = S.open_channel()
        self.addCleanup(S.close_channel, tok)
        S.set_clip(tok, "FATHER")
        url = S.player_url(tok)
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        html = urllib.request.urlopen(url, timeout=5).read().decode()
        self.assertIn("youtube.com/iframe_api", html)
        self.assertIn(tok, html)
        state_url = url.replace("/player?", "/state?")
        st = json.loads(urllib.request.urlopen(state_url, timeout=5).read())
        self.assertEqual(st, {"vid": "s9oGrlC7fTQ", "label": "FATHER"})
        self.assertFalse(S.is_ready(tok))
        urllib.request.urlopen(state_url + "&ready=s9oGrlC7fTQ", timeout=5).read()
        self.assertTrue(S.is_ready(tok))                     # the page shows the clip
        S.set_clip(tok, "THANK-YOU")                         # new word: not ready until shown
        self.assertFalse(S.is_ready(tok))
        st = json.loads(urllib.request.urlopen(state_url, timeout=5).read())
        self.assertEqual(st["label"], "THANK YOU")
        with self.assertRaises(urllib.error.HTTPError):      # unknown token
            urllib.request.urlopen(url.split("?")[0] + "?p=nope", timeout=5)


class FakeProc:
    pid = 4242

    def __init__(self, *a, **k):
        self.args = a[0]
        self.alive = True

    def poll(self):
        return None if self.alive else 0


@unittest.skipUnless(sys.platform == "win32", "the pop-up is Windows-only")
class Hover(unittest.TestCase):
    """VideoPopup.update with Popen, the Edge window and the cursor faked."""

    def setUp(self):
        self.cur = (0, 0)
        self.calls = []
        u = S._user32
        patches = [
            mock.patch.object(S, "cursor_pos", lambda: self.cur),
            mock.patch.object(S, "root_window_at", lambda x, y: 77),
            mock.patch.object(S, "_windows_of", lambda pid: [555]),
            mock.patch.object(S, "_window_rect", lambda h: (0, 0, 10, 10)),
            mock.patch.object(S.subprocess, "Popen", side_effect=self._popen),
            mock.patch.object(S.subprocess, "run"),
            mock.patch.object(u, "SetWindowPos", lambda *a: self.calls.append(("pos",) + a[2:6])),
            mock.patch.object(u, "ShowWindow", lambda h, c: self.calls.append(("show", c))),
            mock.patch.object(u, "GetForegroundWindow", lambda: 77),
            mock.patch.object(u, "GetDpiForWindow", lambda h: 96),
            mock.patch.object(u, "IsIconic", lambda h: False),
            mock.patch.object(u, "GetWindowLongW", lambda h, i: 0),
            mock.patch.object(u, "SetWindowLongW", lambda h, i, v: self.calls.append(("style", v))),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.popups = []
        self.pop = S.VideoPopup(edge="msedge.exe")
        self.addCleanup(self.pop.close)

    def _popen(self, *a, **k):
        p = FakeProc(*a, **k)
        self.popups.append(p)
        return p

    TILE = (900, 800, 200, 40)

    def run_for(self, sign, seconds, t0, tile=TILE):
        t, state = t0, None
        while t < t0 + seconds:
            state = self.pop.update(sign, tile, 77, t)
            t += 0.05
        return state, t

    def last_pos(self):
        return [c for c in self.calls if c[0] == "pos"][-1][1:]

    def test_warm_offscreen_then_hover_shows_it_above_the_tile(self):
        state, t = self.run_for("FATHER", 1.0, 0.0)
        self.assertEqual(state, "idle")
        self.assertEqual(len(self.popups), 1)                 # started before any hover...
        args = self.popups[0].args
        self.assertTrue(any(a.startswith("--app=http://127.0.0.1:") for a in args))
        self.assertTrue(any(a.startswith("--user-data-dir=") for a in args))
        self.assertEqual(self.last_pos()[:2], (S.OFFSCREEN, S.OFFSCREEN))   # ...parked off-screen
        style = [c for c in self.calls if c[0] == "style"][-1][1]
        self.assertTrue(style & S._WS_EX_TOOLWINDOW and style & S._WS_EX_NOACTIVATE)
        self.cur = (950, 810)                                 # onto the tile
        state, t = self.run_for("FATHER", 0.5, t)
        self.assertEqual(state, "loading")                    # page hasn't reported the clip yet
        S._channels[self.pop.token]["ready"] = S.VIDEOS["FATHER"]
        state, t = self.run_for("FATHER", 0.1, t)
        self.assertEqual(state, "playing")
        w, h = S.POPUP_W, int(S.POPUP_W * 9 / 16 + S.TITLE_H)
        self.assertEqual(self.last_pos(), (900 + 200 - w, 800 - h - 8, w, h))   # right above the tile
        self.cur = (5, 500)                                   # away: parked again, still running
        state, t = self.run_for("FATHER", S.CLOSE_DELAY + 0.2, t)
        self.assertEqual(state, "idle")
        self.assertEqual(self.last_pos()[:2], (S.OFFSCREEN, S.OFFSCREEN))
        self.assertEqual(len(self.popups), 1)

    def test_an_area_keeps_the_video_inside_it(self):
        """Learn mode: the video opens over the side panels (an area), never over the camera."""
        area = (1000, 100, 300, 400)
        self.cur = (950, 810)
        t = 0.0
        S._channels.setdefault(self.pop.token or "", {})
        while t < 1.5:
            self.pop.update("FATHER", self.TILE, 77, t, area=area)
            t += 0.05
        x, y, w, h = self.last_pos()
        self.assertEqual((x, y), (1000, 100))                  # top of the area, full width
        self.assertEqual(w, 300)
        self.assertLessEqual(h, 400)

    BOX = (1100, 300, 330, 280)

    def run_pinned(self, sign, seconds, t0):
        t, state = t0, None
        while t < t0 + seconds:
            state = self.pop.update(sign, self.BOX, 77, t, pinned=True)
            t += 0.05
        return state, t

    def test_pinned_plays_in_its_box_without_hovering(self):
        """Learn word signs: the video sits where the hand diagram was and stays there."""
        self.cur = (5, 5)                                      # the mouse is nowhere near
        state, t = self.run_pinned("FATHER", 0.5, 0.0)
        self.assertEqual(state, "loading")
        self.assertEqual(self.last_pos(), self.BOX)           # exactly the box
        S._channels[self.pop.token]["ready"] = S.VIDEOS["FATHER"]
        state, t = self.run_pinned("FATHER", 5.0, t)          # ...and still there seconds later
        self.assertEqual(state, "playing")
        self.assertEqual(self.last_pos(), self.BOX)
        self.assertTrue(self.pop.shown)

    def test_pinned_hides_while_another_app_is_in_front(self):
        _, t = self.run_pinned("FATHER", 0.5, 0.0)
        with mock.patch.object(S._user32, "GetForegroundWindow", lambda: 999):
            state, t = self.run_pinned("FATHER", 0.2, t)
        self.assertEqual(state, "idle")
        self.assertEqual(self.last_pos()[:2], (S.OFFSCREEN, S.OFFSCREEN))
        _, t = self.run_pinned("FATHER", 0.2, t)              # back in the game: shown again
        self.assertEqual(self.last_pos(), self.BOX)

    def test_spelling_again_goes_back_to_the_hover_tile(self):
        _, t = self.run_pinned("FATHER", 0.5, 0.0)
        self.cur = (5, 500)
        state, t = self.run_for("FATHER", 0.2, t)
        self.assertEqual(state, "idle")
        self.assertIsNone(self.pop.fixed)
        self.assertEqual(self.last_pos()[:2], (S.OFFSCREEN, S.OFFSCREEN))

    def test_the_page_restarts_a_stalled_clip(self):
        page = S.PLAYER_HTML
        self.assertIn("now - prepFrom > 5000", page)           # a pre-roll that never started
        self.assertIn("now - heldAt > PREP + 6000", page)      # the relay stuck at the end
        self.assertIn("now - stuckAt > 800", page)             # paused mid-clip

    def test_new_word_swaps_the_clip_in_the_same_window(self):
        _, t = self.run_for("FATHER", 0.5, 0.0)
        tok = self.pop.token
        _, t = self.run_for("MOTHER", 0.5, t)
        self.assertEqual(len(self.popups), 1)                 # no relaunch
        self.assertEqual(S._channels[tok]["vid"], S.VIDEOS["MOTHER"])
        S.subprocess.run.assert_not_called()

    def test_idle_closes_after_a_while(self):
        _, t = self.run_for("FATHER", 0.5, 0.0)
        _, t = self.run_for(None, S.IDLE_CLOSE - 5, t)
        self.assertIsNotNone(self.pop.proc)                   # a pause between words: kept warm
        _, t = self.run_for(None, 6, t)
        self.assertIsNone(self.pop.proc)
        S.subprocess.run.assert_called()                      # Edge closed

    def test_window_closed_by_hand_is_restarted(self):
        _, t = self.run_for("FATHER", 0.5, 0.0)
        self.popups[0].alive = False
        _, t = self.run_for("FATHER", 0.5, t)
        self.assertEqual(len(self.popups), 2)

    def test_signs_without_a_clip_never_start_edge(self):
        self.cur = (950, 810)
        state, _ = self.run_for("ME", 1.0, 0.0)
        self.assertEqual((state, self.popups), ("idle", []))


class Tiles(unittest.TestCase):
    def test_learn_tile_follows_the_word(self):
        import pygame
        from game import learn as game
        pygame.init()
        g = game.Game(argparse.Namespace(difficulty=None, mode="word", camera=0, style="both"))
        g.video_ok = True
        g.prompt = db.Prompt(1, "GOOD", "word", 2, list("GOOD"), "both", "GOOD")
        g.step = 1
        self.assertEqual(g.video_sign(), "GOOD")
        g.prompt = db.Prompt(2, "CAT", "word", 1, list("CAT"), "spell", None)
        self.assertIsNone(g.video_sign())
        g.prompt = db.Prompt(3, "MILK", "word", 1, list("MILK"), "spell", None)
        self.assertEqual(g.video_sign(), "MILK")              # spelling it: still shows the sign
        surf = pygame.Surface((game.sc(game.W), game.sc(game.H)))
        r = game.srect(game.CAM_RECT)
        snap = {"t": 1.0, "hand": None, "pred": None, "fps": 30.0, "rec": None, "dyn": {},
                "dyn_state": {}, "sign_score": 0.0, "sign_all": {}, "guide": None,
                "frame": np.zeros((r.h, r.w, 3), np.uint8)}
        g.draw(surf, game.Fonts(), snap, 2.0)
        self.assertIsNotNone(g.video_tile)
        self.assertFalse(game.CAM_RECT.colliderect(g.video_tile))      # never on the camera
        self.assertTrue(game.TIP_RECT.contains(g.video_tile))
        g.video_ok = False
        g.draw(surf, game.Fonts(), snap, 2.0)
        self.assertIsNone(g.video_tile)

    def test_learn_word_sign_video_replaces_the_hand_diagram(self):
        import pygame
        from game import learn as game
        pygame.init()
        g = game.Game(argparse.Namespace(difficulty=None, mode="word", camera=0, style="both"))
        g.video_ok = True
        g.prompt = db.Prompt(4, "FATHER", "word", 1, ["FATHER"], "sign", None)
        g.step = 0
        self.assertEqual(g.target, "FATHER")
        self.assertEqual(g.pinned_sign(), "FATHER")
        self.assertIsNone(g.video_sign())                      # no hover tile for it
        surf = pygame.Surface((game.sc(game.W), game.sc(game.H)))
        r = game.srect(game.CAM_RECT)
        snap = {"t": 1.0, "hand": None, "pred": None, "fps": 30.0, "rec": None, "dyn": {},
                "dyn_state": {}, "sign_score": 0.0, "sign_all": {}, "guide": None,
                "frame": np.zeros((r.h, r.w, 3), np.uint8)}
        g.draw(surf, game.Fonts(), snap, 2.0)
        box = g.video_box
        self.assertIsNotNone(box)
        self.assertIsNone(g.video_tile)
        self.assertFalse(game.CAM_RECT.colliderect(box))       # never on the camera
        self.assertFalse(game.TIP_RECT.colliderect(box))       # the tip stays readable
        self.assertGreaterEqual(box.w, 200)
        g.prompt = db.Prompt(5, "CAT", "word", 1, list("CAT"), "spell", None)
        g.draw(surf, game.Fonts(), snap, 2.0)
        self.assertIsNone(g.video_box)                         # spelling: the hand diagram is back

    def test_hud_tile(self):
        from game import multiplayer as mui
        from ui import toolkit as ui
        conn = db.connect()
        signs = db.load_signs(conn)
        conn.close()
        client = mui.LocalClient("Me", bots=1, match_mode="survival", word_style="both")
        hud = mui.BattleHUD(client, signs)
        hud.video_ok = True
        client.request_start()
        cam = np.zeros((480, 854, 3), np.uint8)
        s = {"t": 0.0, "frame": cam, "pred": None, "hand": None, "dyn_state": {}, "sign_score": 0.0}
        canvas = ui.new_canvas(1280, 720)
        hud.update(s, [], None, 0.0)
        hud.draw(canvas, s, None, 0.0)
        self.assertEqual(hud.video_sign, hud.speller.alt)     # the word's own sign
        self.assertIsNotNone(hud.video_tile)
        x, y, w, h = hud.layout.get("local_player_area").rect
        tx, ty, tw, th = hud.video_tile
        self.assertTrue(x <= tx and tx + tw <= x + w and y <= ty and ty + th <= y + h)


if __name__ == "__main__":
    unittest.main()
