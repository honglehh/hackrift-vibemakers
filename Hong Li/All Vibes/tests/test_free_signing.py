"""Free signing in the Digital Friend chat: the camera listens for every word sign at once
(asl.signguide.FreeListener), thumbs down erases (UndoGesture), and the session builds a transcript
that the chat AI interprets."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import config  # noqa: E402
from friend import chat as fr  # noqa: E402
import test_wordsigns as T  # noqa: E402
from asl import signguide as G, wordsigns as W  # noqa: E402

config.FRIEND_BRAIN = "auto"
config.FRIEND_FREE = True
_conn = fr.db.connect()
SIGNS = fr.db.load_signs(_conn)
_conn.close()
IDS = [s.sign_id for s in W.WORD_SIGNS]


def thumbs_down(rng=None, at=(700.0, 520.0)):
    """A THUMB-UP fist turned upside down in the picture."""
    pts = W.pose_points("THUMB-UP", "side").copy()
    pts[:, 1] *= -1                                     # flip it over: the thumb points at the floor
    if rng is not None:
        pts = pts + rng.normal(0, 0.01, pts.shape)
    return T._Hand(pts, 9, at)


def spell_frames(word, rng, at=(760.0, 470.0), hold=0.8, morph=0.25, fps=30, shake=4.0):
    """Fingerspelling: each letter held in one spot (a shaky, drifting hand), gliding between letters.
    Yields (hand, letter or None while changing)."""
    out, prev, drift = [], None, np.zeros(2)
    for ch in word:
        pts = W.pose_points(ch, "out")
        if prev is not None:
            for i in range(int(morph * fps)):
                u = (i + 1) / (morph * fps)
                drift += rng.normal(0, 1.5, 2)
                out.append((T._Hand(prev * (1 - u) + pts * u, 0, np.array(at) + drift + rng.normal(0, shake, 2)),
                            None))
        for _ in range(int(hold * fps)):
            drift += rng.normal(0, 1.0, 2)
            out.append((T._Hand(pts + rng.normal(0, 0.01, pts.shape), 0,
                                np.array(at) + drift + rng.normal(0, shake, 2)), ch))
        prev = pts
    return out


def listen(listener, frames, rec=None):
    got = []
    for k, h in enumerate(frames):
        t = k / 30
        if rec is not None:
            if h is not None:
                rec.update(h.raw, h.features, "Right", t=t, frame_h=T.FH, pixels=h.pixels)
            else:
                rec.mark_gap(t)
        got += listener.update(h, T.FACE, t, False)
    return got


class UndoGestureTest(unittest.TestCase):
    def test_thumbs_down_is_seen(self):
        self.assertTrue(G.UndoGesture.is_thumbs_down(thumbs_down()))

    def test_no_word_sign_looks_like_thumbs_down(self):
        rng = np.random.default_rng(3)
        for sign in W.WORD_SIGNS:
            for h in T.guided_frames(sign, rng)[::4]:
                self.assertFalse(G.UndoGesture.is_thumbs_down(h), sign.sign_id)

    def test_hold_erases_then_repeats(self):
        g, h = G.UndoGesture(), thumbs_down()
        fired = [t for t in np.arange(0, 2.6, 1 / 30) if g.update(h, float(t))]
        self.assertEqual(len(fired), 3)                   # 0.6 s, then every 0.9 s while held
        self.assertAlmostEqual(fired[0], G.UndoGesture.HOLD, delta=0.05)
        self.assertFalse(g.update(None, 3.0))
        self.assertFalse(g.active)


class FreeListenerTest(unittest.TestCase):
    def test_most_signs_are_read_right(self):
        rng = np.random.default_rng(7)
        right = 0
        for sid in IDS:
            rec = W.WordSignRecognizer({})
            got = listen(G.FreeListener(IDS, scorer=rec.scores),
                         T.guided_frames(W.BY_ID[sid], rng) + [None] * 60, rec)
            right += [e.letter for e in got] == [sid]
        self.assertGreaterEqual(right, 47)

    def test_thumbs_down_sends_undo_not_a_sign(self):
        got = listen(G.FreeListener(IDS), [thumbs_down()] * 30 + [None] * 30)
        self.assertEqual([e.letter for e in got], [G.UNDO])

    def test_spelling_is_not_read_as_words(self):
        """The camera is told you're mid-word (as the chat does once a letter is in): letter changes
        that look like NO / YES / FRIEND don't become words."""
        rng = np.random.default_rng(1)
        false = []
        for word in ("CAT", "DOG", "NOAH", "HONG", "TIRED", "SMILE", "BREAD", "MUSIC", "WATER", "HOUSE",
                     "GAMES", "BLUE", "COFFEE", "PARK", "HELLO", "TOKYO"):
            rec = W.WordSignRecognizer({})
            lis = G.FreeListener(IDS, scorer=rec.scores)
            letter_at, since = -9.0, None
            for k, (h, ch) in enumerate(spell_frames(word, rng) + [(None, None)] * 40):
                t = k / 30
                if h is not None:
                    rec.update(h.raw, h.features, "Right", t=t, frame_h=T.FH, pixels=h.pixels)
                else:
                    rec.mark_gap(t)
                since = (since if since and since[0] == ch else (ch, t)) if ch else None
                if since and t - since[1] >= 0.7:                # the chat adds the letter
                    letter_at, since = t, (ch, 1e9)
                lis.spelling = t - letter_at < fr.FREE_SPELLING
                false += [e.letter for e in lis.update(h, T.FACE, t, False, letter=ch)]
        self.assertLessEqual(len(false), 3, false)

    def test_a_big_movement_still_counts_while_spelling(self):
        rec = W.WordSignRecognizer({})
        lis = G.FreeListener(IDS, scorer=rec.scores)
        lis.spelling = True
        got = listen(lis, T.guided_frames(W.BY_ID["PLEASE"], np.random.default_rng(7)) + [None] * 60, rec)
        self.assertEqual([e.letter for e in got], ["PLEASE"])

    def test_a_small_sign_waits_until_spelling_ends(self):
        frames = T.guided_frames(W.BY_ID["NO"], np.random.default_rng(7)) + [None] * 60
        lis = G.FreeListener(IDS)
        lis.spelling = True
        self.assertEqual(listen(lis, frames), [])
        self.assertEqual([e.letter for e in listen(G.FreeListener(IDS), frames)], ["NO"])

    def test_held_sign_at_its_place_still_counts(self):
        sign = W.BY_ID["LOVE"]                              # S hands on the chest: not the letter S
        lis = G.FreeListener(IDS)
        got = []
        for k, h in enumerate(T.guided_frames(sign, np.random.default_rng(1)) + [None] * 40):
            got += lis.update(h, T.FACE, k / 30, False, letter="S" if h is not None else None)
        self.assertIn("LOVE", [e.letter for e in got])

    def test_held_letter_is_not_a_word(self):
        still = [s for s in W.WORD_SIGNS if G.SignGuide(s.sign_id).motion.kind == "still"
                 and not s.end and s.place not in G.PLACES and s.sign_id not in G.FreeListener.NOT_LETTERS]
        if not still:
            self.skipTest("every held sign is checked by its place or listed in NOT_LETTERS")
        sign = still[0]
        lis = G.FreeListener(IDS)
        got = []
        for k, h in enumerate(T.guided_frames(sign, np.random.default_rng(1)) + [None] * 40):
            got += lis.update(h, T.FACE, k / 30, False, letter="A" if h is not None else None)
        self.assertNotIn(sign.sign_id, [e.letter for e in got])


class _Brain:
    is_llm = True
    label = "Gemini"
    last_error = None
    free = False

    def __init__(self):
        self.events = []

    def turn(self, event, convo=None):
        self.events.append(event)
        return fr.OfflineBrain().turn(event, convo)


def _snap(label=None, hand=True, **free):
    return {"hand": object() if hand else None,
            "pred": SimpleNamespace(label=label) if label else None,
            "free": dict({"best": None, "progress": 0.0, "moving": False, "pending": False, "undo": 0.0}, **free)}


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.brain = _Brain()
        self.s = fr.FriendSession(self.brain, SIGNS, threaded=False)
        self.s.free = True
        self.s.start(0.0)
        self.s.update(None, [], 1.0)                      # the greeting arrives
        self.s.phase, self.s.turn_at = "turn", 1.0         # skip watching the friend sign
        self.now = 2.0

    def step(self, snap, events=(), dt=1 / 30):
        self.now += dt
        self.s.update(snap, list(events), self.now)

    def test_listening_needs_an_ai_brain(self):
        self.assertTrue(self.s.listening_free())
        self.assertEqual(self.s.vision_targets(), (None, ()))
        self.s.brain = fr.OfflineBrain()
        self.assertFalse(self.s.listening_free())

    def test_signs_letters_and_undo(self):
        self.step(_snap(), [G.FreeSign("HELLO", ("HI",))])
        self.step(_snap(), [G.FreeSign("NAME")])
        for letter in "NOA":
            for _ in range(int(fr.FREE_LETTER_HOLD * 30) + 3):
                self.step(_snap(letter))
            self.step(_snap(hand=True))                    # hand changes shape between letters
        self.assertEqual(self.s.free_text(), "HELLO NAME N-O-A")
        self.step(_snap(), [G.FreeSign(G.UNDO)])
        self.assertEqual(self.s.free_text(), "HELLO NAME N-O")
        self.s.undo()
        self.s.undo()
        self.assertEqual(self.s.free_text(), "HELLO NAME")

    def test_letter_waits_while_a_sign_moves(self):
        for _ in range(60):
            self.step(_snap("A", moving=True))
        self.assertEqual(self.s.transcript, [])

    def test_spelling_flag_and_word_breaks(self):
        for _ in range(int(fr.FREE_LETTER_HOLD * 30) + 3):
            self.step(_snap("H"))
        self.assertTrue(self.s.spelling(self.now))
        self.assertFalse(self.s.spelling(self.now + fr.FREE_SPELLING + 0.1))
        self.step(_snap("I", pending=True, moving=True))   # a sign half-seen doesn't stop the letter
        for _ in range(int(fr.FREE_LETTER_HOLD * 30) + 3):
            self.step(_snap("I", pending=True, moving=True))
        self.assertEqual(self.s.free_text(), "H-I")
        self.step(_snap(), dt=fr.FREE_WORD_GAP + 0.2)       # a pause: the next letter starts a new word
        for _ in range(int(fr.FREE_LETTER_HOLD * 30) + 3):
            self.step(_snap("Y"))
        self.assertEqual(self.s.free_text(), "H-I Y")

    def test_same_letter_twice_needs_a_change(self):
        for _ in range(80):
            self.step(_snap("L"))
        self.assertEqual(self.s.free_text(), "L")

    def test_hands_down_sends_to_the_ai(self):
        self.step(_snap(), [G.FreeSign("HELLO", ("HI",))])
        self.step(_snap(hand=False, pending=True))
        for _ in range(int(fr.FREE_SEND_AFTER * 30) + 5):
            self.step(_snap(hand=False))
        ev = self.brain.events[-1]
        self.assertEqual(ev["type"], "signed_free")
        self.assertEqual(ev["glosses"], "HELLO")
        self.assertEqual(ev["alts"], {"HELLO": ["HI"]})
        self.assertEqual(self.s.transcript, [])
        self.assertTrue(self.brain.free)
        self.assertIn("signed HELLO", self.s.log[-1].text if self.s.log[-1].who == "you"
                      else [m.text for m in self.s.log if m.who == "you"][-1])

    def test_nothing_signed_nothing_sent(self):
        n = len(self.brain.events)
        for _ in range(120):
            self.step(_snap(hand=False))
        self.assertEqual(len(self.brain.events), n)


class PromptTest(unittest.TestCase):
    def test_free_rules_and_event_text(self):
        b = fr.GeminiBrain("k", signs={})
        self.assertNotIn("FREE SIGNING", b.system_prompt())
        b.free = True
        self.assertIn("FREE SIGNING", b.system_prompt())
        text = fr.LLMBrain.event_text({"type": "signed_free", "glosses": "HELLO N-O-A-H",
                                       "alts": {"HELLO": ["HI"]}})
        self.assertIn("HELLO N-O-A-H", text)
        self.assertIn("HI", text)

    def test_offline_brain_treats_it_as_text(self):
        t = fr.OfflineBrain().turn({"type": "signed_free", "text": "hello", "glosses": "HELLO"})
        self.assertTrue(t.say or t.options)


if __name__ == "__main__":
    unittest.main()
