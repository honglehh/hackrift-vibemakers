"""Word signs (asl.wordsigns): the 50 signs, their recogniser, recordings, and
the spell / sign / both word styles in the database, server and game."""
import argparse
import os
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from asl import db, wordsigns as W  # noqa: E402
from asl.features import normalize_landmarks  # noqa: E402


def perform(sign, rng, speed=1.0, fps=30, noise=0.025):
    """Synthetic camera frames of someone making ``sign``: (t, raw, features)."""
    tm = W.builtin_template(sign)
    n = int(tm.duration * speed * fps)
    p0, p1 = W.pose_points(*sign.start), W.pose_points(*(sign.end or sign.start))
    path = W._resample_path(sign.path, n) * rng.uniform(0.8, 1.3)
    cy = W.PLACE_Y.get(sign.place, 0.6)
    out = []
    for i in range(n):
        u = np.clip((i / max(n - 1, 1) - 0.25) / 0.5, 0, 1)
        pts = p0 * (1 - u) + p1 * u + rng.normal(0, noise, (21, 3))
        raw = pts * 0.22 / np.max(np.linalg.norm(pts - pts[0], axis=1))
        raw[:, :2] += (0.7 + path[i, 0] * 0.22, cy + path[i, 1] * 0.22)
        out.append((i / fps, raw, normalize_landmarks(raw, "Right")))
    return out


class _NoMirror(unittest.TestCase):
    """Synthetic frames are already in the signer's view: switch off mirroring."""

    def setUp(self):
        self._cfg = (config.FLIP_CAMERA, config.REVERSE_STROKES)
        config.FLIP_CAMERA, config.REVERSE_STROKES = True, False

    def tearDown(self):
        config.FLIP_CAMERA, config.REVERSE_STROKES = self._cfg


class Catalogue(unittest.TestCase):
    def test_fifty_signs_with_descriptions(self):
        self.assertEqual(len(W.WORD_SIGNS), 50)
        ids = [s.sign_id for s in W.WORD_SIGNS]
        self.assertEqual(len(set(ids)), 50)
        for s in W.WORD_SIGNS:
            self.assertRegex(s.sign_id, r"^[A-Z][A-Z-]+$")
            self.assertTrue(W.is_word_sign(s.sign_id))
            self.assertGreater(len(s.how), 20, s.sign_id)
            self.assertIn(s.place, ("forehead", "face", "chin", "chest", "space"))
            f = W.handshape_features(*s.start)
            self.assertEqual(f.shape, (63,))
            self.assertTrue(np.isfinite(f).all())
        self.assertFalse(W.is_word_sign("A"))
        self.assertFalse(W.is_word_sign(config.NONE_LABEL))
        self.assertEqual(W.spelling("THANK YOU"), list("THANKYOU"))

    def test_word_sequence_styles(self):
        self.assertEqual(db.word_sequence(list("HI"), "HELLO", "spell"), ["H", "I"])
        self.assertEqual(db.word_sequence(list("HI"), "HELLO", "sign"), ["HELLO"])
        self.assertEqual(db.word_sequence(list("HI"), "HELLO", "both"), ["H", "I"])
        self.assertEqual(db.alt_sign("HELLO", "both"), "HELLO")     # ... or just sign it
        self.assertIsNone(db.alt_sign("HELLO", "spell"))
        self.assertIsNone(db.alt_sign("HELLO", "sign"))
        self.assertEqual(db.word_sequence(list("CAT"), None, "sign"), list("CAT"))   # no sign


class Recogniser(_NoMirror):
    def test_each_sign_is_recognised(self):
        rng = np.random.default_rng(5)
        rec = W.WordSignRecognizer()
        hits, missed = 0, []
        for s in W.WORD_SIGNS:
            rec.reset()
            for t, raw, f in perform(s, rng, speed=rng.uniform(0.85, 1.2)):
                rec.update(raw, f, "Right", t=10 + t)
            sc = rec.scores([s.sign_id])[s.sign_id]
            if sc >= W.MATCH_THRESHOLD:
                hits += 1
            else:
                missed.append((s.sign_id, round(sc, 2)))
        self.assertGreaterEqual(hits, 46, missed)

    def test_detect_fires_once_then_clears(self):
        rng = np.random.default_rng(2)
        rec = W.WordSignRecognizer()
        hello = W.BY_ID["HELLO"]
        fired = []
        for t, raw, f in perform(hello, rng):
            rec.update(raw, f, "Right", t=t)
            ev = rec.detect("HELLO")
            if ev:
                fired.append(ev)
                self.assertEqual(rec.frames, [])     # history cleared: no double count
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].letter, "HELLO")

    def test_wrong_motion_or_shape_is_not_accepted(self):
        rng = np.random.default_rng(3)
        rec = W.WordSignRecognizer()
        # holding a fist still is not PLEASE (flat hand circling on the chest)
        for t, raw, f in perform(W.BY_ID["LOVE"], rng):
            rec.update(raw, f, "Right", t=t)
        self.assertLess(rec.scores(["PLEASE"])["PLEASE"], W.MATCH_THRESHOLD)
        # waving an index finger is not THANK YOU
        rec.reset()
        for t, raw, f in perform(W.BY_ID["WHERE"], rng):
            rec.update(raw, f, "Right", t=t)
        self.assertLess(rec.scores(["THANK-YOU"])["THANK-YOU"], W.MATCH_THRESHOLD)

    def test_hand_gone_clears_history(self):
        rng = np.random.default_rng(4)
        rec = W.WordSignRecognizer()
        for t, raw, f in perform(W.BY_ID["YES"], rng)[:10]:
            rec.update(raw, f, "Right", t=t)
        rec.mark_gap(t + 1.0)
        self.assertEqual(rec.frames, [])

    def test_your_recording_is_used(self):
        """A clip recorded in dev mode becomes a template that matches you."""
        rng = np.random.default_rng(6)
        frames = []
        for t, raw, f in [(-0.6, *perform(W.BY_ID["SORRY"], rng)[0][1:])] + perform(
                W.BY_ID["SORRY"], rng):
            frames.append(W.WordSignRecognizer.measure(raw, f, "Right", t))
        clip = [{**fr, "f": list(fr["f"])} for fr in frames]
        rec = W.WordSignRecognizer({"SORRY": [clip]})
        self.assertEqual([t.source for t in rec.templates["SORRY"] if t.source != "trained"], ["built-in", "yours"])
        for t, raw, f in perform(W.BY_ID["SORRY"], rng):
            rec.update(raw, f, "Right", t=t)
        yours = rec.templates["SORRY"][1]
        self.assertGreater(max(W.compare(d, p, cy, yours) for _, d, p, cy, _ in rec._windows()),
                           W.MATCH_THRESHOLD)


class Database(unittest.TestCase):
    def test_live_database_has_word_signs(self):
        conn = db.connect()
        signs = db.load_signs(conn)
        words = [s for s in signs.values() if s.kind == "word"]
        self.assertEqual(len(words), 50)
        self.assertEqual(signs["THANK-YOU"].label, "THANK YOU")
        self.assertEqual(signs["THANK-YOU"].motion_type, "sign")
        for style, check in (("sign", lambda q: len(q) == 1 and W.is_word_sign(q[0])),
                             ("both", lambda q: all(len(c) == 1 for c in q)),
                             ("spell", lambda q: all(len(c) == 1 for c in q))):
            for _ in range(5):
                p = db.random_prompt(conn, None, "word", style=style)
                self.assertTrue(check(p.sequence), (style, p))
                self.assertEqual(bool(p.alt_sign), style == "both", p)
        letter = db.random_prompt(conn, None, "alphabet", style="sign")
        self.assertEqual(len(letter.sequence), 1)          # letters are never word signs
        conn.close()

    def test_old_database_is_upgraded(self):
        """A letters-only database gains the word signs and keeps your recordings."""
        from asl import init_db
        tmp = Path(tempfile.mkdtemp()) / "old.db"
        conn = sqlite3.connect(tmp)
        conn.executescript("""
            CREATE TABLE signs (sign_id TEXT PRIMARY KEY CHECK (length(sign_id) = 1),
                motion_type TEXT NOT NULL, min_confidence REAL NOT NULL,
                canonical_landmarks TEXT NOT NULL, coaching_tip TEXT NOT NULL);
            CREATE TABLE prompts (prompt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt_text TEXT NOT NULL UNIQUE, prompt_type TEXT NOT NULL, difficulty INTEGER NOT NULL);
            CREATE TABLE prompt_sequence (prompt_id INTEGER, step_index INTEGER, sign_id TEXT,
                PRIMARY KEY (prompt_id, step_index));
            """ + db.SAMPLES_SCHEMA)
        conn.execute("INSERT INTO signs VALUES ('A', 'static', 0.9, ?, 'tip')", (str([0.5] * 63),))
        conn.execute("INSERT INTO calibration_samples (sign_id, features) VALUES ('A', '[1]')")
        conn.commit()
        conn.close()
        real = db.connect
        with mock.patch.object(db, "connect", lambda path=tmp: real(path)):
            init_db.create(quiet=True)
            c = db.connect()
            self.assertTrue(init_db.is_current(c))
            self.assertEqual(c.execute("SELECT COUNT(*) FROM calibration_samples").fetchone()[0], 1)
            ref = c.execute("SELECT canonical_landmarks FROM signs WHERE sign_id='A'").fetchone()[0]
            self.assertEqual(ref, str([0.5] * 63))          # your reference hand is kept
            self.assertEqual(c.execute("SELECT COUNT(*) FROM signs").fetchone()[0], 76)
            c.close()

    def test_clips_round_trip(self):
        tmp = Path(tempfile.mkdtemp()) / "clips.db"
        conn = db.connect(tmp)
        n = db.add_clip(conn, "HELLO", [{"t": 0.0, "f": [0.0] * 63, "x": 0.1, "y": 0.2, "s": 0.3,
                                          "cy": 0.4}, {"t": 0.1, "f": None}])
        self.assertEqual(n, 1)
        self.assertEqual(db.clip_counts(conn), {"HELLO": 1})
        self.assertEqual(len(db.load_clips(conn)["HELLO"][0]), 1)
        self.assertEqual(db.delete_clips(conn, "HELLO"), 1)
        conn.close()


class Matches(unittest.TestCase):
    def test_server_words_follow_the_style(self):
        from network import server
        for style in ("spell", "sign", "both"):
            words = server.load_match_words(style=style, limit=10)
            self.assertTrue(words)
            for w in words:
                if style == "sign":
                    self.assertEqual(len(w["seq"]), 1)
                    self.assertTrue(W.is_word_sign(w["seq"][0]))
                elif style == "both":
                    self.assertTrue(all(len(c) == 1 for c in w["seq"]))
                    self.assertTrue(W.is_word_sign(w["sign"]))
                else:
                    self.assertTrue(all(len(c) == 1 for c in w["seq"]))
        room = server.Room(words_provider=server.load_match_words, countdown=0, word_style="sign",
                           rng=random.Random(1))
        room.add_player("me")
        room.start(0.0)
        self.assertTrue(all(len(w["seq"]) == 1 for w in room.words))
        self.assertIn("ASL signs", room.settings_label())

    def test_speller_takes_a_sign_event(self):
        from game import multiplayer as mui
        conn = db.connect()
        signs = db.load_signs(conn)
        conn.close()
        sp = mui.Speller(signs)
        sp.set_word(0, ["HELLO"], 0, 0.0)
        snap = {"t": 1.0, "pred": None}
        self.assertFalse(sp.update(snap, [], 1.0))
        self.assertTrue(sp.update(snap, [W.WordSignResult("HELLO", 0.8)], 1.1))
        # spell-or-sign: on any letter, the word's sign finishes the word
        sp.set_word(0, list("GOOD"), 1, 0.0, alt="GOOD")
        self.assertTrue(sp.update(snap, [W.WordSignResult("GOOD", 0.8)], 2.0))
        self.assertTrue(sp.signed)

    def test_hud_sign_shortcut_sends_the_rest_of_the_word(self):
        from game import multiplayer as mui
        conn = db.connect()
        signs = db.load_signs(conn)
        conn.close()
        client = mui.LocalClient("Me", bots=0, word_style="both")
        hud = mui.BattleHUD(client, signs, layout_path=Path(tempfile.mkdtemp()) / "l.json")
        client.request_start()
        room = client.room_obj
        room.countdown_until = 0
        me = room.players[client.player_id]
        word = room.word_for(me)
        self.assertTrue(word["sign"])

        class Worker:
            trail_letter = sign_target = None
            sign_quiet = False
        wk = Worker()
        frame = {"t": 1.0, "pred": None, "frame": np.zeros((48, 85, 3), np.uint8), "dyn_state": {}}
        hud.update(frame, [], wk, 1.0)
        self.assertEqual(wk.sign_target, word["sign"])      # watching for the sign while spelling
        self.assertTrue(wk.sign_quiet)
        hud.update(dict(frame, t=1.1), [W.WordSignResult(word["sign"], 1.0)], wk, 1.1)
        self.assertEqual(me.words_done, 1)                   # whole word done by the sign
        self.assertEqual(me.letters_done, len(word["seq"]))
        self.assertIn("Signed it", hud.banner[0])


class LearnMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from game import learn as game
        cls.game = game

    def make(self, style="sign"):
        return self.game.Game(argparse.Namespace(difficulty=None, mode="word", camera=0, style=style))

    def test_sign_step_completes_on_event(self):
        g = self.make()
        g.prompt = db.Prompt(1, "HELLO", "word", 1, ["HELLO"], "sign")
        g.step, g.cooldown_until, g.word_done_at = 0, 0.0, None
        snap = {"t": 1.0, "hand": None, "pred": None, "frame": np.zeros((4, 4, 3), np.uint8)}
        g.update(snap, [], 1.0)
        self.assertEqual(g.step, 0)
        g.update(snap, [W.WordSignResult("HELLO", 0.7)], 1.1)
        self.assertEqual(g.step, 1)

    def test_spell_or_sign_shortcut(self):
        g = self.make("both")
        g.prompt = db.Prompt(1, "GOOD", "word", 2, list("GOOD"), "both", "GOOD")
        g.step, g.cooldown_until, g.word_done_at, g.score = 1, 0.0, None, 0
        snap = {"t": 1.0, "hand": None, "pred": None, "frame": np.zeros((4, 4, 3), np.uint8)}
        g.update(snap, [W.WordSignResult("HELLO", 1.0)], 1.0)   # some other sign: nothing
        self.assertEqual(g.step, 1)
        g.update(snap, [W.WordSignResult("GOOD", 1.0)], 1.1)
        self.assertEqual(g.step, 4)                             # the whole word is done
        self.assertIsNotNone(g.word_done_at)
        self.assertIn("Signed it", g.flash[0])
        self.assertGreater(g.score, 0)

    def test_panel_switches_to_the_sign_once_you_start_it(self):
        g = self.make("both")
        g.prompt = db.Prompt(1, "GOOD", "word", 2, list("GOOD"), "both", "GOOD")
        self.assertFalse(g.signing_alt({"guide": {}, "sign_score": 0.0}))
        self.assertTrue(g.signing_alt({"guide": {"shape_ok": True}, "sign_score": 0.0}))
        self.assertTrue(g.signing_alt({"guide": {"stage": "move"}}))
        self.assertTrue(g.signing_alt({"sign_score": 0.5}))
        g.prompt = db.Prompt(1, "CAT", "word", 1, list("CAT"), "spell")
        self.assertFalse(g.signing_alt({"sign_score": 0.9}))   # no sign to make: always spelling

    def test_whole_movement_counts_the_sign(self):
        from unittest import mock
        w = self.game.VisionWorker.__new__(self.game.VisionWorker)
        w.words = mock.Mock()
        w.words.has_yours.return_value = False
        w.words.detect.return_value = W.WordSignResult("GOOD", 0.8)
        self.assertEqual(w._match_whole("GOOD").letter, "GOOD")
        need = self.game.VisionWorker.whole_need("GOOD")
        self.assertGreaterEqual(need, self.game.VisionWorker.WHOLE_MATCH)
        w.words.detect.assert_called_once_with("GOOD", need)
        w.words.reset_mock()
        w.words.has_yours.return_value = True                  # your recordings are tried first
        w.words.detect.side_effect = [W.WordSignResult("GOOD", 0.9), None]
        self.assertEqual(w._match_whole("GOOD").score, 0.9)
        w.words.detect.assert_called_once_with("GOOD", source="yours")

    def test_style_picks_prompts_and_draws(self):
        import pygame
        pygame.init()
        g = self.make("both")
        for _ in range(4):
            g.next_prompt()
            self.assertTrue(g.prompt.alt_sign)
            self.assertTrue(all(len(c) == 1 for c in g.prompt.sequence))
        surf = pygame.Surface((self.game.sc(self.game.W), self.game.sc(self.game.H)))
        g.step = 1
        snap = {"t": 1.0, "hand": None, "pred": None, "fps": 30.0, "rec": None, "dyn": {},
                "dyn_state": {}, "sign_score": 0.3, "sign_all": {},
                "frame": np.zeros((self.game.srect(self.game.CAM_RECT).h,
                                   self.game.srect(self.game.CAM_RECT).w, 3), np.uint8)}
        g.draw(surf, self.game.Fonts(), snap, 2.0)

    def test_dev_mode_lists_word_signs(self):
        self.assertIn("THANK-YOU", self.game.DEV_ITEMS)
        g = self.make()
        g.dev = True
        g.dev_letter = "A"
        g.dev_jump()
        self.assertEqual(g.dev_letter, W.WORD_SIGNS[0].sign_id)
        self.assertEqual(g.prompt.sequence, [W.WORD_SIGNS[0].sign_id])
        g.dev_save_clip("HELLO", [])              # too short: refused, nothing written
        self.assertIn("not saved", g.dev_status[0])


if __name__ == "__main__":
    unittest.main()


# ---- guided tracking (shape + place, then movement) ------------------------------
from asl import signguide as G  # noqa: E402
from asl.face import Face  # noqa: E402

FH = 720
FACE = Face(np.array([640.0, 260.0]), 190.0, (545, 160, 190, 190))


class _Hand:
    handedness = "Right"

    def __init__(self, pts, contact, at):
        p = pts * (0.21 * FH) / np.max(np.linalg.norm(pts - pts[0], axis=1))
        p[:, :2] += np.asarray(at, float) - p[contact, :2]
        self.pixels, self.raw = p[:, :2], p / FH
        self.features = normalize_landmarks(self.raw, "Right")
        self.score = 1.0


def guided_frames(sign, rng, place=None, path=None, fps=30):
    """Hold the start shape at the place for 0.5 s, then do the movement."""
    aim = np.array(FACE.at(*G.PLACES[place or sign.place]["aim"])) \
        if (place or sign.place) in G.PLACES else np.array([700.0, 520.0])
    n = int(W.builtin_template(sign).duration * fps)
    pth = W._resample_path(sign.path if path is None else path, n)
    pth = (pth - pth[0]) * 0.21 * FH
    contact = G.contact_point(sign.sign_id)
    out = [_Hand(W.pose_points(*sign.start), contact, aim + rng.normal(0, 2, 2))
           for _ in range(int(0.5 * fps))]
    for i in range(n):
        u = i / max(n - 1, 1)
        shape = sign.end if (sign.end and u > 0.5) else sign.start
        out.append(_Hand(W.pose_points(*shape), contact, aim + pth[i] + rng.normal(0, 2, 2)))
    return out + [out[-1]] * 10


def run_guide(sign_id, rng, **kw):
    g = G.SignGuide(sign_id)
    best = 0.0
    for k, hand in enumerate(guided_frames(W.BY_ID[sign_id], rng, **kw)):
        st = g.update(hand, FACE, k / 30, mirror=False)
        best = max(best, st.progress)
        if st.stage == "done":
            return 1.0
    return best


class Guided(unittest.TestCase):
    def test_every_sign_can_be_completed(self):
        rng = np.random.default_rng(1)
        missed = [s.sign_id for s in W.WORD_SIGNS if run_guide(s.sign_id, rng) < 1.0]
        self.assertEqual(missed, [])

    def test_place_matters(self):
        rng = np.random.default_rng(2)
        self.assertEqual(run_guide("FATHER", rng), 1.0)
        self.assertLess(run_guide("FATHER", rng, place="chest"), 0.3)   # never starts
        self.assertEqual(run_guide("MOTHER", rng), 1.0)
        self.assertLess(run_guide("MOTHER", rng, place="chest"), 0.3)
        self.assertLess(run_guide("PLEASE", rng, place="forehead"), 0.3)

    def test_wrong_movement_does_not_finish(self):
        rng = np.random.default_rng(3)
        self.assertLess(run_guide("HELLO", rng, path=[(0, 0), (-0.9, 0.15)]), 1.0)
        self.assertLess(run_guide("THANK-YOU", rng, path=[(0, 0), (0, -0.9)]), 1.0)
        self.assertLess(run_guide("YES", rng, path=[(0, 0)]), 1.0)
        self.assertLess(run_guide("PLEASE", rng, path=[(0, 0), (0.8, 0)]), 1.0)

    def test_progress_and_hints(self):
        g = G.SignGuide("HELLO")
        frames = guided_frames(W.BY_ID["HELLO"], np.random.default_rng(4))
        st = g.update(frames[0], FACE, 0.0, False)
        self.assertEqual(st.stage, "shape")
        self.assertTrue(st.shape_ok and st.place_ok)
        self.assertIsNotNone(st.aim)                       # where to put the hand
        for k, h in enumerate(frames[1:20], 1):
            st = g.update(h, FACE, k / 30, False)
        self.assertEqual(st.stage, "move")
        self.assertIn("right", st.hint)
        self.assertGreaterEqual(st.progress, G.ARM_SHARE)
        # without a face the place isn't checked, but the sign still works
        self.assertEqual(G.SignGuide("FATHER").update(frames[0], None, 0, False).place_ok, None)

    def test_salute_at_the_side_of_the_head_counts(self):
        g = G.SignGuide("HELLO")
        for u, v in ((1.0, -0.2), (-1.2, 0.1), (0.6, -1.3)):          # temple, beside the eye, above
            self.assertTrue(g._place_ok(FACE.at(u, v), FACE), (u, v))
        for u, v in ((0.0, 1.5), (2.2, -0.5)):                         # at the chin, far off to the side
            self.assertFalse(g._place_ok(FACE.at(u, v), FACE), (u, v))
        ring = g.update(guided_frames(W.BY_ID["HELLO"], np.random.default_rng(1))[0], FACE, 0, False)
        self.assertGreaterEqual(ring.aim_radius, 0.9 * FACE.height)   # the ring covers the head

    def test_loose_shape_check(self):
        self.assertTrue(G.shape_ok(W.handshape_features("5", "side"), W.handshape_features("5", "out")))
        self.assertFalse(G.shape_ok(W.handshape_features("S", "out"), W.handshape_features("5", "out")))
        self.assertFalse(G.shape_ok(W.handshape_features("1", "out"), W.handshape_features("Y", "out")))

    def test_camera_worker_end_to_end(self):
        """The real VisionWorker frame step, with fake hand and face trackers."""
        from game import learn as game
        from asl.classifier import SignClassifier
        frames = guided_frames(W.BY_ID["FATHER"], np.random.default_rng(5))

        class Tracker:
            i = 0

            def process(self, rgb, ts):
                h = frames[min(Tracker.i, len(frames) - 1)]
                Tracker.i += 1
                h.handedness = "Right"
                return [h]

        class FaceT:
            def process(self, rgb, ts, now):
                return FACE

            def close(self):
                pass

        w = game.VisionWorker(0, SignClassifier(), {})
        w.face_tracker = FaceT()
        w.sign_target = "FATHER"
        img = np.zeros((FH, 1280, 3), np.uint8)
        events = []
        with mock.patch.object(config, "FLIP_CAMERA", True), \
                mock.patch.object(config, "REVERSE_STROKES", False):
            for k in range(len(frames)):
                w._process(Tracker(), img, 100 + k / 30, 100.0, 30.0)
                while not w.events.empty():
                    events.append(w.events.get_nowait())
        self.assertTrue(any(getattr(e, "letter", None) == "FATHER" for e in events), events)
        self.assertIn("guide", w.latest())
