"""Match rules (server.Room, deterministic time) and a real WebSocket round trip
(server.GameServer on an ephemeral port + two network_client.NetworkClient)."""
import asyncio
import random
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import server  # noqa: E402
from network_client import NetworkClient, decode_thumb, encode_thumb  # noqa: E402

WORDS = [{"text": "AB", "seq": ["A", "B"]}, {"text": "CAT", "seq": ["C", "A", "T"]}]


def make_room(n=2, **kw):
    room = server.Room(words_provider=lambda: list(WORDS), rng=random.Random(7), countdown=0, **kw)
    ps = [room.add_player(f"P{i}") for i in range(n)]
    return room, ps


class RoomRules(unittest.TestCase):
    def test_hp_drains_one_per_second(self):
        room, (a, b) = make_room()
        room.start(0.0)
        room.tick(5.0, 5.0)
        self.assertAlmostEqual(a.hp, server.HP_START - 5.0)
        self.assertEqual(room.state, server.ACTIVE)

    def test_letter_bonus_and_validation(self):
        room, (a, b) = make_room()
        room.start(0.0)
        self.assertFalse(room.submit_letter(a.id, 0, 1, 0.1))      # wrong step
        self.assertFalse(room.submit_letter(a.id, 1, 0, 0.1))      # wrong word
        self.assertTrue(room.submit_letter(a.id, 0, 0, 0.1))
        self.assertAlmostEqual(a.hp, server.HP_START + server.LETTER_BONUS)
        self.assertEqual(a.step_index, 1)
        self.assertFalse(room.submit_letter(a.id, 0, 0, 0.2))      # replay rejected

    def test_word_bonus_and_attack(self):
        room, (a, b) = make_room()
        room.start(0.0)
        room.submit_letter(a.id, 0, 0, 0.1)
        room.submit_letter(a.id, 0, 1, 0.2)
        self.assertAlmostEqual(a.hp, server.HP_START + 2 * server.LETTER_BONUS + server.WORD_BONUS)
        self.assertAlmostEqual(b.hp, server.HP_START - server.ATTACK_DAMAGE)
        self.assertEqual((a.word_index, a.step_index, a.words_done), (1, 0, 1))
        self.assertIn(a.id, b.attackers)
        ev = [e for e in room.events if e["type"] == "attack"][-1]
        self.assertEqual((ev["from"], ev["to"]), (a.id, b.id))

    def test_no_letters_during_countdown_or_before_start(self):
        room, (a, b) = make_room()
        self.assertFalse(room.submit_letter(a.id, 0, 0, 0.0))      # WAITING
        room.countdown = 3.0
        room.start(10.0)
        self.assertTrue(room.in_countdown(11.0))
        self.assertFalse(room.submit_letter(a.id, 0, 0, 11.0))
        room.tick(12.0, 2.0)
        self.assertEqual(a.hp, server.HP_START)                    # no drain in countdown
        self.assertTrue(room.submit_letter(a.id, 0, 0, 13.5))

    def test_ko_ranks_and_finish(self):
        room, (a, b, c) = make_room(3)
        room.start(0.0)
        room.set_target(a.id, target_id=c.id)
        c.hp = 1.0
        room.submit_letter(a.id, 0, 0, 0.1)
        room.submit_letter(a.id, 0, 1, 0.2)                        # attack KOs c
        self.assertFalse(c.alive)
        self.assertEqual(c.ko_rank, 3)
        self.assertEqual(a.kos, 1)
        b.hp = 0.5
        room.tick(1.0, 1.0)                                        # b drains out
        self.assertEqual(b.ko_rank, 2)
        self.assertEqual(room.state, server.FINISHED)
        self.assertEqual(room.winner_id, a.id)
        self.assertEqual(a.ko_rank, 1)
        # rematch resets everyone
        room.start(5.0)
        self.assertTrue(all(p.alive and p.hp == server.HP_START for p in (a, b, c)))

    def test_target_modes(self):
        room, (a, b, c) = make_room(3)
        room.start(0.0)
        b.hp, c.hp = 3.0, 9.0
        room.set_target(a.id, mode="lowest", now=0.1)
        self.assertEqual(room.resolve_target(a, 0.1), b.id)
        room.set_target(a.id, mode="player", target_id=c.id, now=0.1)
        self.assertEqual(a.target_id, c.id)
        a.attackers[c.id] = 0.5
        a.attackers[b.id] = 1.0
        room.set_target(a.id, mode="attackers", now=1.2)
        self.assertEqual(room.resolve_target(a, 1.2), b.id)        # most recent attacker
        self.assertEqual(room.resolve_target(a, 20.0) in (b.id, c.id), True)   # memory expired
        room.set_target(a.id, mode="random", now=1.2)
        self.assertIn(a.target_id, (b.id, c.id))
        self.assertNotEqual(room.resolve_target(a, 1.2), a.id)

    def test_disconnect_counts_as_ko(self):
        room, (a, b, c) = make_room(3)
        room.start(0.0)
        room.remove_player(c.id, 1.0)
        self.assertFalse(c.alive)
        self.assertEqual(c.ko_rank, 3)

    def test_bots_play_and_animate(self):
        poses = {s: [[i * 0.01, -i * 0.02] for i in range(21)] for s in "ABCT"}
        room = server.Room(words_provider=lambda: list(WORDS), rng=random.Random(1), countdown=0,
                           bots=3, poses=poses, bot_speed=4.0)
        me = room.add_player("me")
        room.start(0.0)
        t = 0.0
        for _ in range(40):
            t += 0.1
            room.tick(t, 0.1)
            me.hp = server.HP_START                                # keep the human alive
        bots = [p for p in room.players.values() if p.is_bot]
        self.assertEqual(len(bots), 3)
        self.assertTrue(any(p.letters_done > 0 for p in bots))
        self.assertTrue(all(p.skeleton and len(p.skeleton) == 21 for p in bots if p.alive))
        snap = room.snapshot(t)
        self.assertEqual(snap["total"], 4)
        for key in ("player_id", "name", "hp", "score", "current_word", "step_index",
                    "detected_sign", "alive", "target_id"):
            self.assertIn(key, snap["players"][0])

    def test_bot_count_capped(self):
        room = server.Room(words_provider=lambda: list(WORDS), bots=20)
        self.assertEqual(len(room.players), 9)

    @unittest.skipUnless(config.DB_PATH.exists(), "database not initialised")
    def test_db_words_and_poses(self):
        words = server.load_match_words(limit=5)
        self.assertTrue(words)
        for w in words:
            self.assertEqual("".join(w["seq"]), w["text"].upper().replace(" ", ""))
        poses = server.load_canonical_poses()
        self.assertEqual(len(poses["A"]), 21)


class Thumbnails(unittest.TestCase):
    def test_jpeg_roundtrip(self):
        frame = np.random.randint(0, 255, (480, 640, 3), np.uint8)
        b64 = encode_thumb(frame)
        self.assertIsInstance(b64, str)
        self.assertLess(len(b64), 30_000)
        img = decode_thumb(b64)
        self.assertEqual(img.shape, (120, 160, 3))
        self.assertIsNone(decode_thumb("not base64!!"))


class WebSocketMatch(unittest.TestCase):
    """Full stack: real server, two real clients, attack lands on the other player."""

    @classmethod
    def setUpClass(cls):
        cls.room = server.Room(words_provider=lambda: list(WORDS), rng=random.Random(3), countdown=0)
        cls.gs = server.GameServer(cls.room, host="127.0.0.1", port=0, verbose=False)
        cls.loop = asyncio.new_event_loop()
        started = threading.Event()

        async def runner():
            ready = asyncio.Event()
            cls.task = asyncio.create_task(cls.gs.serve(ready))
            await ready.wait()
            started.set()
            try:
                await cls.task
            except asyncio.CancelledError:
                pass

        cls.thread = threading.Thread(target=lambda: cls.loop.run_until_complete(runner()), daemon=True)
        cls.thread.start()
        if not started.wait(10):
            raise RuntimeError("server did not start")
        cls.url = f"ws://127.0.0.1:{cls.gs.port}"

    @classmethod
    def tearDownClass(cls):
        cls.loop.call_soon_threadsafe(cls.task.cancel)
        cls.thread.join(5)

    @staticmethod
    def wait_for(pred, timeout=8.0):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(0.02)
        return False

    def test_match_flow(self):
        a = NetworkClient(self.url, name="Ana", reconnect_seconds=0.2).start()
        b = NetworkClient(self.url, name="Ben", reconnect_seconds=0.2).start()
        try:
            self.assertTrue(self.wait_for(lambda: a.player_id and b.player_id), "no welcome")
            self.assertTrue(self.wait_for(lambda: (a.room() or {}).get("total") == 2))
            # telemetry + thumbnail reach the other client, decoded
            frame = np.full((480, 640, 3), (0, 128, 255), np.uint8)
            a.update_telemetry(frame=frame, detected_sign="A")

            def ana_seen_by_ben():
                r = b.room() or {"players": []}
                p = next((p for p in r["players"] if p["player_id"] == a.player_id), None)
                return p is not None and p["thumb_img"] is not None and p["detected_sign"] == "A"
            self.assertTrue(self.wait_for(ana_seen_by_ben), "thumbnail/telemetry not relayed")
            self.assertGreater(a.sent_packets, 0)

            a.request_start()
            self.assertTrue(self.wait_for(lambda: (b.room() or {}).get("state") == server.ACTIVE))
            a.set_target(target_id=b.player_id)
            self.assertTrue(self.wait_for(
                lambda: self.room.players[a.player_id].target_id == b.player_id))
            a.send_letter(0, 0)
            a.send_letter(0, 1)

            def ben_hit():
                return any(e["type"] == "attack" and e["to"] == b.player_id for e in b.pop_events())
            self.assertTrue(self.wait_for(ben_hit), "attack event not delivered")
            pa, pb = self.room.players[a.player_id], self.room.players[b.player_id]
            self.assertEqual(pa.words_done, 1)
            self.assertGreater(pa.hp - pb.hp, server.ATTACK_DAMAGE + 1.0)
        finally:
            a.stop()
            b.stop()
        self.assertTrue(self.wait_for(lambda: not self.gs.clients), "clients not cleaned up")


class ClientBuffers(unittest.TestCase):
    def test_overwrite_slots_and_bounded_queues(self):
        c = NetworkClient("ws://127.0.0.1:1")          # never started
        for i in range(500):
            c.update_telemetry(frame=np.zeros((4, 4, 3), np.uint8), hp=i)
            c.send_letter(0, i)
        self.assertEqual(c._telemetry["hp"], 499)       # overwritten, not queued
        self.assertEqual(len(c._commands), c._commands.maxlen)
        self.assertEqual(c._commands[-1]["step_index"], 499)


if __name__ == "__main__":
    unittest.main()
