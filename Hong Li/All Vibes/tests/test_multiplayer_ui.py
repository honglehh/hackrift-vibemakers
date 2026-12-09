"""Battle HUD logic without a camera: spelling hold logic, offline LocalClient,
headless rendering for 0-9 opponents, tile click / keyboard targeting."""
import sys
import tempfile
import unittest
from unittest import mock
from collections import namedtuple
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from game import multiplayer as mui  # noqa: E402
from network import server  # noqa: E402
from asl import db  # noqa: E402

Pred = namedtuple("Pred", "label")
Sign = namedtuple("Sign", "sign_id motion_type min_confidence canonical_landmarks coaching_tip")
SIGNS = {c: Sign(c, "dynamic" if c in "JZ" else "static", 0.7, [], f"tip {c}")
         for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
DynEvent = namedtuple("DynEvent", "letter score")


def snap(t, label):
    return {"t": t, "pred": Pred(label), "frame": np.zeros((480, 854, 3), np.uint8),
            "dyn_state": {"J": ("idle", 0.0), "Z": ("idle", 0.0)}}


class SpellerLogic(unittest.TestCase):
    def test_hold_confirms_static_letter(self):
        sp = mui.Speller(SIGNS)
        sp.set_word(0, ["A", "B"], 0, 0.0)
        t, done = 0.0, False
        while t < config.HOLD_SECONDS + 0.2 and not done:
            t += 1 / 30
            done = sp.update(snap(t, "A"), [], t)
        self.assertTrue(done)
        self.assertGreaterEqual(sp.hold, config.HOLD_SECONDS - 1e-6)

    def test_break_resets_hold(self):
        sp = mui.Speller(SIGNS)
        sp.set_word(0, ["A"], 0, 0.0)
        for i in range(1, 10):
            sp.update(snap(i / 30, "A"), [], i / 30)
        self.assertGreater(sp.hold, 0)
        sp.update(snap(10 / 30, "S"), [], 10 / 30)
        self.assertEqual(sp.hold, 0.0)
        sp.update(snap(11 / 30, None), [], 11 / 30)
        self.assertEqual(sp.hold, 0.0)

    def test_cooldown_after_advance(self):
        sp = mui.Speller(SIGNS)
        sp.set_word(0, ["A", "A"], 0, 0.0)
        sp.advance(1.0)
        self.assertEqual(sp.target, "A")
        self.assertFalse(sp.update(snap(1.01, "A"), [], 1.01))
        self.assertEqual(sp.hold, 0.0)

    def test_dynamic_letter_needs_motion_event(self):
        sp = mui.Speller(SIGNS)
        sp.set_word(0, ["J"], 0, 0.0)
        self.assertFalse(sp.update(snap(1.0, "I"), [], 1.0))
        self.assertFalse(sp.update(snap(1.1, "J"), [DynEvent("Z", 0.9)], 1.1))
        self.assertTrue(sp.update(snap(1.2, "J"), [DynEvent("J", 0.9)], 1.2))


class FakeWorker:
    trail_letter = None


@unittest.skipUnless(config.DB_PATH.exists(), "database not initialised")
class HudOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        conn = db.connect()
        self.signs = db.load_signs(conn)
        conn.close()

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, bots):
        client = mui.LocalClient("Tester", bots=bots)
        client.room_obj.countdown = 0
        hud = mui.BattleHUD(client, self.signs, layout_path=Path(self.tmp.name) / "layout.json")
        return client, hud

    def test_renders_for_every_opponent_count(self):
        canvas = np.zeros((720, 1280, 3), np.uint8)
        for k in range(0, 10):
            client, hud = self.make(k)
            client.request_start()
            hud.update(snap(1.0, "A"), [], FakeWorker(), 1.0)
            hud.draw(canvas, snap(1.0, "A"), None, 1.0)
            self.assertEqual(len(hud.tiles), k)
            self.assertGreater(int(canvas.sum()), 0)

    def test_podium_at_the_end(self):
        canvas = np.zeros((720, 1280, 3), np.uint8)
        for mode, bots in (("survival", 4), ("sprint", 1)):
            client = mui.LocalClient("Tester", bots=bots, match_mode=mode, duration=30)
            hud = mui.BattleHUD(client, self.signs, layout_path=Path(self.tmp.name) / "layout.json")
            client.request_start()
            r = client.room_obj
            r.countdown_until = 0
            t, n = 10.0, 0
            while r.state != "FINISHED" and n < 30000:
                t += 0.1
                r.tick(t, 0.1)
                n += 1
            self.assertEqual(r.state, "FINISHED", mode)
            hud.update(snap(1.0, "A"), [], FakeWorker(), 1.0)
            hud.draw(canvas, snap(1.0, "A"), None, 1.0)
            ranked = hud.final_ranking(hud.room)
            if hud.room["winner_id"]:                   # None if the last two fell together
                self.assertEqual(ranked[0]["player_id"], hud.room["winner_id"])
            places = [p.get("ko_rank") or p["place"] for p in ranked]
            self.assertEqual(places, sorted(places))
            # your own camera is your podium picture (others use their thumbnails)
            self.assertIsNotNone(hud.my_frame)
            hud.my_frame = np.full((10, 12, 3), 7, np.uint8)       # recognisable "camera"
            with mock.patch.object(mui.ui, "fit_image", wraps=mui.ui.fit_image) as fit:
                hud.draw(canvas, snap(1.1, "A"), None, 1.1)
            used = any(c.args and getattr(c.args[0], "shape", None) == (10, 12, 3)
                       for c in fit.call_args_list)
            me_on_podium = any(p["player_id"] == client.player_id for p in ranked[:3])
            self.assertEqual(used, me_on_podium, mode)
            if mode == "sprint":                                # 2 players: you're always on it
                self.assertTrue(used)

    def test_spelling_sends_letters_and_attacks(self):
        client, hud = self.make(1)
        client.request_start()
        room = client.room_obj
        me = room.players[client.player_id]
        bot = next(p for p in room.players.values() if p.is_bot)
        bot.next_action_at = 1e9                              # keep the bot idle
        hud.update(None, [], FakeWorker(), 0.0)
        word = list(hud.speller.seq)
        self.assertEqual(word, room.word_for(me)["seq"])
        t = 0.0
        for letter in word:
            done_before = me.letters_done
            for _ in range(60):
                t += 1 / 30
                motion = [DynEvent(letter, 0.9)] if letter in "JZ" else []   # J/Z are drawn
                hud.update(snap(t, letter), motion, FakeWorker(), t)
                if me.letters_done > done_before:
                    break
            self.assertEqual(me.letters_done, done_before + 1, f"letter {letter} not accepted")
            t += config.COOLDOWN_SECONDS + 0.05
        self.assertEqual(me.words_done, 1)
        self.assertLess(bot.hp, server.HP_START - server.ATTACK_DAMAGE + 0.5)

    def test_click_tile_and_keys_set_target(self):
        client, hud = self.make(3)
        client.request_start()
        canvas = np.zeros((720, 1280, 3), np.uint8)
        hud.update(None, [], FakeWorker(), 0.0)
        hud.draw(canvas, None, None, 0.0)
        p, (x, y, w, h) = hud.tiles[2]
        hud.ui.click_at(x + w // 2, y + h // 2)
        me = client.room_obj.players[client.player_id]
        self.assertEqual(me.target_id, p["player_id"])
        self.assertEqual(me.target_mode, "player")
        hud.update(None, [], FakeWorker(), 0.1)
        hud.handle_key(ord("1"))
        self.assertEqual(me.target_id, hud.tiles[0][0]["player_id"])
        hud.update(None, [], FakeWorker(), 0.2)
        hud.handle_key(9)                                     # TAB -> next opponent
        self.assertEqual(me.target_id, hud.tiles[1][0]["player_id"])
        hud.handle_key(ord("l"))
        self.assertEqual(me.target_mode, "lowest")
        # target-mode buttons
        btn = hud.ui.get("tm_attackers")
        bx, by, bw, bh = btn.rect
        hud.ui.click_at(bx + 5, by + 5)
        self.assertEqual(me.target_mode, "attackers")

    def test_layout_editor_and_right_click_detaches(self):
        client, hud = self.make(4)
        canvas = np.zeros((720, 1280, 3), np.uint8)
        hud.update(None, [], FakeWorker(), 0.0)
        hud.draw(canvas, None, None, 0.0)
        hud.handle_key(0x710000)                              # F2 no longer opens it in game
        self.assertFalse(hud.editor.active)
        self.assertIsNone(hud.ui.get("edit"))                 # it lives in Settings now
        hud.editor.toggle()                                   # what Settings > Edit Layout does
        self.assertTrue(hud.editor.active)
        _, (x, y, w, h) = hud.tiles[1]
        import cv2
        hud.ui.handle_mouse(cv2.EVENT_RBUTTONDOWN, x + 5, y + 5)
        self.assertTrue(hud.layout.get("opponent_slot_2").enabled)
        hud.draw(canvas, None, None, 0.1)
        hud.handle_key(27)                                    # ESC leaves the editor first
        self.assertFalse(hud.editor.active)
        self.assertFalse(hud.quit)


if __name__ == "__main__":
    unittest.main()
