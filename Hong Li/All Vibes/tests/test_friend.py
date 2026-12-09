"""Digital Friend (friend.py): vocabulary, offline + Claude brains, the friend's hand animation, the
conversation state machine and the screen. No camera, window or network needed."""
import io
import json
import random
import sys
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from friend import chat as friend  # noqa: E402
config.FRIEND_BRAIN = "auto"
config.FRIEND_FREE = False                   # pick-an-answer signing unless a test says so                 # tests never follow your saved Brain choice
from ui import toolkit as ui  # noqa: E402
from asl import db  # noqa: E402

_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


def with_style(style):
    """Run a test body with Settings > Words set to ``style``."""
    return mock.patch.object(config, "WORD_STYLE", style)


class Vocabulary(unittest.TestCase):
    def test_allowed_modes_follow_the_words_setting(self):
        self.assertEqual(friend.allowed_modes("spell"), ("spell",))
        self.assertEqual(friend.allowed_modes("sign"), ("sign",))
        self.assertEqual(friend.allowed_modes("both"), ("spell", "sign"))
        with with_style("sign"):
            self.assertEqual(friend.allowed_modes(), ("sign",))

    def test_usable_sign_words_exist_in_the_database_easiest_first(self):
        words = friend.usable_sign_words(SIGNS)
        self.assertGreaterEqual(len(words), 40)
        for w in words:
            self.assertIn(friend.SIGN_WORDS[w].sign_id, SIGNS)
        diff = [friend.SIGN_WORDS[w].difficulty for w in words]
        self.assertEqual(diff, sorted(diff))
        self.assertEqual(friend.usable_sign_words({}), [])

    def test_good_spelling(self):
        for ok in ("CAT", "ME", "HELLO", "WATER"):
            self.assertTrue(friend.good_spelling(ok), ok)
        for bad in ("JAM", "ZOO", "A", "ABCDEF", "cat", "C4T", "", None, "THANK YOU"):
            self.assertFalse(friend.good_spelling(bad), bad)

    def test_spell_words_are_simple(self):
        words = friend.spell_words()
        self.assertGreater(len(words), 10)
        self.assertTrue(all(friend.good_spelling(w) for w in words))

    def test_turn_steps(self):
        self.assertEqual(friend.Turn("", "spell", "CAT").steps(), ["C", "A", "T"])
        self.assertEqual(friend.Turn("", "sign", "THANK YOU").steps(), ["THANK-YOU"])
        self.assertEqual(friend.Turn("hi").steps(), [])
        self.assertFalse(friend.Turn("hi").signs)
        self.assertEqual(json.loads(friend.Turn("yo", "spell", "CAT").to_json()),
                         {"say": "yo", "signs": [], "expect": [{"mode": "spell", "word": "CAT"}]})
        self.assertIsNone(json.loads(friend.Turn("yo").to_json())["expect"])
        t = friend.Turn("How are you?", "sign", "GOOD", ("HOW", "YOU"))
        self.assertEqual(json.loads(t.to_json())["signs"], ["HOW", "YOU"])

    def test_phrase_is_what_the_friends_hands_do(self):
        self.assertEqual(friend.Turn("", "spell", "CAT").phrase(), [("spell", "CAT")])         # echo: signs the word
        self.assertEqual(friend.Turn("", "sign", "GOOD", ("HOW", "YOU")).phrase(),
                         [("sign", "HOW"), ("sign", "YOU")])
        self.assertEqual(friend.Turn("", "sign", "GOOD", ["HOW", "OK"]).phrase(),
                         [("sign", "HOW"), ("spell", "OK")])                                 # no such sign: spelled
        self.assertEqual(friend.Turn("hi").phrase(), [])
        self.assertEqual(friend.Turn("", "sign", "GOOD", ("HOW", "YOU")).steps(), [friend.SIGN_WORDS["GOOD"].sign_id])


def valid(turn: friend.Turn) -> bool:
    """A turn the player can actually sign back with the recogniser."""
    if turn.mode == "sign":
        return turn.word in friend.SIGN_WORDS and friend.SIGN_WORDS[turn.word].sign_id in SIGNS
    if turn.mode == "spell":
        return friend.good_spelling(turn.word) and all(c in SIGNS for c in turn.word)
    return False


class OfflineBrainTests(unittest.TestCase):
    def brain(self, style="both", seed=1):
        return friend.OfflineBrain(SIGNS, random.Random(seed), style=style)

    def test_start_greets_by_name_and_signs_something_easy(self):
        for style, mode in (("spell", "spell"), ("sign", "sign")):
            t = self.brain(style).turn({"type": "start", "name": "Tze"})
            self.assertEqual((t.mode, t.word, t.prompt), (mode, "HELLO", ("HELLO",)), style)
            self.assertIn("Tze", t.say)
        t = self.brain("both").turn({"type": "start", "name": "Tze"})
        self.assertIn(t.mode, ("spell", "sign"))
        self.assertEqual((t.word, t.prompt), ("HELLO", ("HELLO",)))

    def test_every_pick_is_playable_and_respects_the_words_setting(self):
        for style, allowed in (("spell", {"spell"}), ("sign", {"sign"}), ("both", {"spell", "sign"})):
            b = self.brain(style)
            seen = set()
            for i in range(150):
                t = b.pick(count=i % 12)
                self.assertTrue(valid(t), (style, t))
                self.assertIn(t.mode, allowed)
                self.assertTrue(t.steps())
                seen.add(t.mode)
            self.assertEqual(seen, allowed, style)

    def test_follows_config_when_no_style_is_forced(self):
        b = friend.OfflineBrain(SIGNS, random.Random(2))
        with with_style("spell"):
            self.assertTrue(all(b.pick().mode == "spell" for _ in range(30)))
        with with_style("sign"):
            self.assertTrue(all(b.pick().mode == "sign" for _ in range(30)))

    def test_starts_easy_then_gets_harder(self):
        b = self.brain("sign", seed=4)
        early = {friend.SIGN_WORDS[b.pick(count=0).word].difficulty for _ in range(60)}
        self.assertEqual(early, {1})
        late = {friend.SIGN_WORDS[b.pick(count=9).word].difficulty for _ in range(150)}
        self.assertTrue(late <= {1, 2} and 2 in late)
        spelled = self.brain("spell", seed=5)
        self.assertTrue(all(len(spelled.pick(count=0).word) <= 3 for _ in range(60)))

    def test_never_repeats_the_same_word_twice_in_a_row(self):
        b = self.brain("both", seed=6)
        prev = None
        for _ in range(100):
            t = b.pick()
            self.assertNotEqual(t.word, prev)
            prev = t.word

    def test_reacts_to_what_you_typed(self):
        b = self.brain("sign")
        t = b.turn({"type": "chat", "text": "I'm so hungry"})
        self.assertIn("EAT", t.prompt)                               # the friend asks about food
        self.assertTrue(t.say.startswith("Food sounds good!"))
        t = b.turn({"type": "chat", "text": "thanks a lot!"})
        self.assertIn("Anytime", t.say)
        self.assertTrue(valid(t))
        t = self.brain("both").turn({"type": "chat", "text": "how are you?"})
        self.assertIn("great", t.say)
        self.assertEqual(t.prompt, ("HOW", "YOU"))
        self.assertTrue(valid(t))

    def test_unknown_chat_still_gets_a_playable_reply(self):
        for text in ("", "asdfgh qwerty", "😀😀", "x" * 300):
            t = self.brain("both").turn({"type": "chat", "text": text})
            self.assertTrue(valid(t), text)
            self.assertTrue(t.say)

    def test_praise_and_retry_lines(self):
        b = self.brain("both")
        b.turn({"type": "start", "name": "Tze"})
        t = b.turn({"type": "signed_back", "name": "Tze", "count": 1, "streak": 1, "word": "HELLO",
                    "reaction": "Hello, {name}! It's really nice to meet you.", "next": "how"})
        self.assertTrue(valid(t) and t.say.startswith("Hello, Tze! It's really nice to meet you."))
        self.assertEqual(t.prompt, ("HOW", "YOU"))                               # ...then "How are you?"
        self.assertTrue(2 <= len(t.words()) <= 3, t.words())                      # a real choice of answers
        self.assertTrue(t.say.endswith("How are you?"))
        t = b.turn({"type": "signed_back", "name": "Tze", "count": 5, "streak": 5})
        self.assertIn("5 in a row", t.say)
        self.assertTrue(valid(t))
        t = b.turn({"type": "skipped", "word": "CAT"})
        self.assertTrue(valid(t) and t.say)


class CleanTurn(unittest.TestCase):
    def fb(self, style="both"):
        return friend.OfflineBrain(SIGNS, random.Random(3), style=style)

    def test_valid_answers_pass_through(self):
        t = friend.clean_turn({"say": "Hi", "sign": {"mode": "sign", "word": "thank you"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.mode, t.word), ("Hi", "sign", "THANK YOU"))
        t = friend.clean_turn({"say": "ok", "sign": {"mode": "spell", "word": "cat"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.mode, t.word), ("spell", "CAT"))
        t = friend.clean_turn({"say": "ok", "sign": {"mode": "sign", "word": "THANK-YOU"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual(t.word, "THANK YOU")

    def test_unplayable_words_are_swapped_for_playable_ones(self):
        for raw in ({"sign": {"mode": "sign", "word": "PHOTOSYNTHESIS"}},
                    {"sign": {"mode": "spell", "word": "JAZZ"}},
                    {"sign": {"mode": "spell", "word": "ELEPHANT"}},
                    {"sign": {"mode": "dance", "word": "CAT"}},
                    {"sign": {"mode": "spell", "word": ""}},
                    {"sign": {}}):
            t = friend.clean_turn(raw, signs=SIGNS, fallback=self.fb())
            self.assertTrue(valid(t), raw)

    def test_the_words_setting_is_enforced(self):
        t = friend.clean_turn({"sign": {"mode": "sign", "word": "HELLO"}}, signs=SIGNS, fallback=self.fb("spell"))
        self.assertEqual((t.mode, t.word), ("spell", "HELLO"))        # spellable -> spelled
        t = friend.clean_turn({"sign": {"mode": "sign", "word": "THANK YOU"}}, signs=SIGNS, fallback=self.fb("spell"))
        self.assertEqual(t.mode, "spell")                              # swapped for a spellable word
        self.assertTrue(valid(t))
        t = friend.clean_turn({"sign": {"mode": "spell", "word": "CAT"}}, signs=SIGNS, fallback=self.fb("sign"))
        self.assertEqual(t.mode, "sign")
        self.assertTrue(valid(t))

    def test_chat_only_and_garbage(self):
        t = friend.clean_turn({"say": "  just   chatting  ", "sign": None}, signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.mode, t.word), ("just chatting", None, None))
        self.assertFalse(friend.clean_turn("nonsense", signs=SIGNS, fallback=self.fb()).signs)
        self.assertEqual(len(friend.clean_turn({"say": "x" * 999}, signs=SIGNS, fallback=self.fb()).say), 300)


class FakeResponse:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def reply(text):
    return FakeResponse({"content": [{"type": "text", "text": text}]})


class ClaudeBrainTests(unittest.TestCase):
    def brain(self, opener, style="both"):
        fb = friend.OfflineBrain(SIGNS, random.Random(7), style=style)
        return friend.ClaudeBrain("sk-test", signs=SIGNS, fallback=fb, opener=opener)

    def test_request_shape_and_parsed_answer(self):
        seen = {}

        def opener(req, timeout=None):
            seen.update(url=req.full_url, headers={k.lower(): v for k, v in req.header_items()},
                        body=json.loads(req.data.decode()), timeout=timeout)
            return reply('{"say": "Hi Tze!", "sign": {"mode": "spell", "word": "CAT"}}')

        b = self.brain(opener)
        event = {"type": "start", "name": "Tze"}
        t = b.turn(event, [{"role": "user", "content": b.event_text(event)}])
        self.assertEqual((t.say, t.mode, t.word), ("Hi Tze!", "spell", "CAT"))
        self.assertIsNone(b.last_error)
        self.assertEqual(seen["url"], friend.API_URL)
        self.assertEqual(seen["headers"]["x-api-key"], "sk-test")
        self.assertEqual(seen["headers"]["anthropic-version"], friend.API_VERSION)
        self.assertEqual(seen["body"]["model"], friend.DEFAULT_MODEL)
        self.assertEqual(seen["body"]["messages"][0]["role"], "user")
        self.assertIn("THANK YOU", seen["body"]["system"])
        self.assertLessEqual(seen["timeout"], 20)

    def test_json_inside_prose_is_found(self):
        b = self.brain(lambda req, timeout=None: reply('Sure! {"say": "Yes", "sign": {"mode": "sign", "word": "YES"}} Enjoy'))
        t = b.turn({"type": "chat", "text": "yes?"})
        self.assertEqual((t.mode, t.word), ("sign", "YES"))

    def test_http_errors_fall_back_to_the_offline_friend(self):
        def boom(req, timeout=None):
            raise urllib.error.HTTPError(friend.API_URL, 401, "unauthorized", {}, io.BytesIO(b""))

        b = self.brain(boom)
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertTrue(valid(t))
        self.assertIn("401", b.last_error)
        self.assertIn("key", b.last_error)

    def test_garbage_and_network_failures_never_break_the_game(self):
        calls = iter([lambda: reply("no json here"), lambda: reply("{not json}"),
                      lambda: (_ for _ in ()).throw(TimeoutError("slow")),
                      lambda: reply('{"say": "back!", "sign": null}')])
        b = self.brain(lambda req, timeout=None: next(calls)())
        for _ in range(3):
            t = b.turn({"type": "chat", "text": "hello"})
            self.assertTrue(valid(t))
            self.assertTrue(b.last_error)
        t = b.turn({"type": "chat", "text": "hello"})                 # healthy again
        self.assertEqual(t.say, "back!")
        self.assertIsNone(b.last_error)

    def test_messages_alternate_start_with_user_and_are_trimmed(self):
        convo = [{"role": "assistant", "content": "orphan"}, {"role": "user", "content": "a"},
                 {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"},
                 {"role": "user", "content": "d"}]
        msgs = friend.ClaudeBrain.messages(convo)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertEqual(msgs[0]["content"], "a\nb")
        long = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(40)]
        self.assertLessEqual(len(friend.ClaudeBrain.messages(long)), 14)

    def test_event_text_describes_each_event(self):
        et = friend.ClaudeBrain.event_text
        self.assertIn("Tze", et({"type": "start", "name": "Tze"}))
        self.assertIn("letter by letter", et({"type": "signed_back", "word": "CAT", "mode": "spell", "seconds": 7.2}))
        self.assertIn("answered YES", et({"type": "signed_back", "word": "YES", "mode": "sign", "seconds": 2}))
        self.assertIn("whole word sign", et({"type": "signed_back", "word": "YES", "mode": "sign", "seconds": 2}))
        self.assertIn("answer CAT", et({"type": "skipped", "word": "CAT"}))
        self.assertEqual(et({"type": "chat", "text": " hi "}), "Player says: hi")

    def test_system_prompt_lists_only_allowed_modes(self):
        b = self.brain(None, style="spell")
        self.assertIn("Modes allowed this session: spell", b.system_prompt())
        self.assertIn("Modes allowed this session: spell, sign", self.brain(None).system_prompt())

    def test_make_brain_needs_a_key_for_claude(self):
        with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}), \
                mock.patch.object(friend, "KEY_FILE", Path("/nonexistent/.friend_api_key")):
            self.assertIsNone(friend.find_api_key())
            self.assertIsInstance(friend.make_brain("Tze", SIGNS), friend.OfflineBrain)
        with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": " sk-abc "}):
            b = friend.make_brain("Tze", SIGNS)
            self.assertIsInstance(b, friend.ClaudeBrain)
            self.assertEqual(b.api_key, "sk-abc")

    def test_key_file_is_used_and_git_ignored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / ".friend_api_key"
            f.write_text("sk-from-file\n")
            with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}), mock.patch.object(friend, "KEY_FILE", f):
                self.assertEqual(friend.find_api_key(), "sk-from-file")
        self.assertIn(".friend_api_key", (config.ROOT / ".gitignore").read_text())


class Animation(unittest.TestCase):
    def at(self, turn, local, loop=True):
        """The frame ``local`` seconds after the hand has arrived at the first word."""
        return friend.animate(turn, friend.RAISE + local, SIGNS, loop=loop)

    def test_spelled_word_steps_through_the_letters(self):
        turn = friend.Turn("", "spell", "CAT")
        total = friend.animation_length(turn)
        self.assertAlmostEqual(total, friend.RAISE + 3 * friend.LETTER_SECONDS + 0.8 / friend.TEMPO)
        steps = [self.at(turn, (i + 0.8) * friend.LETTER_SECONDS).step for i in range(3)]
        self.assertEqual(steps, [0, 1, 2])
        f0 = self.at(turn, 0.0)
        np.testing.assert_allclose(f0.features, np.asarray(SIGNS["C"].canonical_landmarks), atol=1e-6)
        f1 = self.at(turn, friend.LETTER_SECONDS + 0.1)                         # gliding C -> A
        self.assertFalse(np.allclose(f1.features, f0.features))
        self.assertEqual(f0.features.shape, (63,))

    def test_letters_glide_instead_of_snapping(self):
        turn = friend.Turn("", "spell", "CAT")
        t0 = friend.RAISE + friend.LETTER_SECONDS                                 # the moment C ends and A starts
        shapes = [friend.animate(turn, t0 + k * friend.LETTER_MORPH / 6, SIGNS).features for k in range(7)]
        steps = [float(np.abs(b - a).max()) for a, b in zip(shapes, shapes[1:])]
        self.assertGreater(sum(steps), 0.1)                                   # it really moves...
        self.assertLess(max(steps), 0.6 * sum(steps))                         # ...spread over many small steps

    def test_j_and_z_show_their_motion_arrow(self):
        f = self.at(friend.Turn("", "spell", "ZAP"), 0.0)
        self.assertEqual(f.letter, "Z")
        self.assertEqual(self.at(friend.Turn("", "spell", "CAT"), 0.0).letter, "")

    def test_hand_lifts_from_rest_to_the_first_sign(self):
        turn = friend.Turn("", "sign", "HELLO")
        first = friend.animate(turn, 0.0, SIGNS)
        self.assertEqual(first.place, "rest")
        np.testing.assert_allclose(first.features, friend._rest_features(), atol=1e-6)
        mid = friend.animate(turn, friend.RAISE / 2, SIGNS)
        arrive = friend.animate(turn, friend.RAISE, SIGNS)
        self.assertNotEqual(mid.anchor, first.anchor)
        self.assertNotEqual(mid.anchor, arrive.anchor)
        self.assertEqual(arrive.place, friend.SIGN_WORDS["HELLO"].place)

    def test_word_sign_moves_along_its_path(self):
        ws = friend.SIGN_WORDS["HELLO"]
        turn = friend.Turn("", "sign", "HELLO")
        start, end = self.at(turn, 0.0), friend.animate(turn, friend.animation_length(turn), SIGNS)
        np.testing.assert_allclose(start.offset, ws.path[0], atol=1e-5)
        np.testing.assert_allclose(end.offset, ws.path[-1], atol=1e-5)
        mid = self.at(turn, friend.SIGN_LEAD + friend._sign_travel(ws) / 2)
        self.assertTrue(mid.moving)
        self.assertGreater(mid.offset[0], min(ws.path[0][0], ws.path[-1][0]))
        self.assertLess(mid.offset[0], max(ws.path[0][0], ws.path[-1][0]))

    def test_the_hand_holds_still_before_and_after_the_motion(self):
        turn = friend.Turn("", "sign", "HELLO")
        a, b = self.at(turn, 0.0), self.at(turn, friend.SIGN_LEAD * 0.9)
        self.assertFalse(a.moving or b.moving)
        np.testing.assert_allclose(a.offset, b.offset, atol=1e-6)             # a beat to read the handshape
        ws = friend.SIGN_WORDS["HELLO"]
        c = self.at(turn, friend.SIGN_LEAD + friend._sign_travel(ws) + friend.SIGN_TAIL * 0.5)
        self.assertFalse(c.moving)

    def test_motion_is_smooth_and_not_too_fast(self):
        """No frame-to-frame jumps; the palm never races (readable, fluid)."""
        for word in friend.usable_sign_words(SIGNS):
            turn = friend.Turn("", "sign", word)
            total = friend.animation_length(turn)
            dt = 1 / 30
            prev = None
            for k in range(int(total / dt)):
                f = friend.animate(turn, k * dt, SIGNS, loop=False)
                pos = np.array([f.anchor[0] + f.offset[0] * friend.PALM * friend.MOTION,
                                f.anchor[1] + f.offset[1] * friend.PALM * friend.MOTION])
                if prev is not None:                       # logical px / s; the lift from below the card
                    limit = 420 if k * dt > friend.RAISE + dt else 700        # into place may be brisker
                    self.assertLess(float(np.hypot(*(pos - prev))) / dt, limit, (word, k))
                prev = pos

    def test_moves_are_slow_enough_to_follow(self):
        ws = friend.SIGN_WORDS["THANK YOU"]
        self.assertGreaterEqual(friend._sign_travel(ws), 1.8)
        self.assertGreaterEqual(friend.item_length("sign", "THANK YOU"), 3.0)
        self.assertGreaterEqual(friend.LETTER_SECONDS, 1.5)

    def test_loops_with_a_rest_in_between(self):
        turn = friend.Turn("", "spell", "CAT")
        total = friend.animation_length(turn)
        period = total + friend.LOOP_REST
        a, b = friend.animate(turn, 0.3, SIGNS), friend.animate(turn, period + 0.3, SIGNS)
        np.testing.assert_allclose(a.features, b.features, atol=1e-6)
        settling = friend.animate(turn, total + friend.LOWER / 2, SIGNS)         # hand sinking back to rest
        self.assertEqual(settling.item, 0)
        self.assertNotEqual(settling.anchor, friend.PLACE_XY["rest"])
        rested = friend.animate(turn, total + friend.LOWER + 0.1, SIGNS)
        self.assertEqual(rested.anchor, friend.PLACE_XY["rest"])
        held = friend.animate(turn, 99.0, SIGNS, loop=False)
        self.assertEqual(held.step, 2)

    def test_motion_trail_follows_a_moving_sign(self):
        ws = friend.SIGN_WORDS["THANK YOU"]
        turn = friend.Turn("", "sign", "THANK YOU")
        f = self.at(turn, friend.SIGN_LEAD + friend._sign_travel(ws) * 0.6)
        self.assertTrue(f.moving)
        self.assertGreater(len(f.trail), 3)
        d = np.array(f.trail[0]) - np.array(f.trail[-1])
        self.assertGreater(float(np.hypot(*d)), 10)                          # it has a real length
        self.assertEqual(self.at(turn, 0.05).trail, ())                      # nothing before it moves
        self.assertEqual(self.at(turn, friend.SIGN_LEAD + friend._sign_travel(ws) + 0.3).trail, ())

    def test_chat_only_turn_has_no_hand(self):
        self.assertIsNone(friend.animate(friend.Turn("hi"), 1.0, SIGNS))
        self.assertEqual(friend.animation_length(friend.Turn("hi")), 0.0)

    def test_every_word_sign_animates_cleanly(self):
        for word in friend.usable_sign_words(SIGNS):
            turn = friend.Turn("", "sign", word)
            total = friend.animation_length(turn)
            self.assertGreater(total, 1.0, word)
            for t in np.linspace(0, total, 7):
                f = friend.animate(turn, float(t), SIGNS)
                self.assertTrue(np.isfinite(f.features).all() and np.isfinite(f.offset).all(), word)

    def test_blit_rgba_composites_and_clips(self):
        canvas = np.zeros((20, 20, 3), np.uint8)
        sprite = np.zeros((10, 10, 4), np.uint8)
        sprite[..., :3] = 200
        sprite[..., 3] = 255
        sprite[0, 0, 3] = 0                                    # one transparent pixel
        friend.blit_rgba(canvas, sprite, 15, 15)                 # partly off-canvas
        self.assertEqual(int(canvas[19, 19, 0]), 200)
        self.assertEqual(int(canvas[0, 0, 0]), 0)
        friend.blit_rgba(canvas, sprite, 100, 100)               # fully off-canvas: no crash
        friend.blit_rgba(canvas, sprite, -50, -50)
        before = canvas.copy()
        friend.blit_rgba(canvas, sprite, 15, 15)
        np.testing.assert_array_equal(canvas, before)


class ScriptedBrain:
    """Returns queued Turns and records the events it was asked about."""
    name = "scripted"
    last_error = None

    def __init__(self, turns):
        self.turns = list(turns)
        self.events = []

    def turn(self, event, convo=None):
        self.events.append(event)
        return self.turns.pop(0) if self.turns else friend.Turn("more?", "spell", "NO")


def snap_for(label, t):
    pred = SimpleNamespace(label=label) if label else None
    return {"t": t, "pred": pred, "sign_score": 0.0, "dyn_state": {}, "frame": None}


class SessionFlow(unittest.TestCase):
    def session(self, turns, **kw):
        brain = ScriptedBrain(turns)
        s = friend.FriendSession(brain, SIGNS, name="Tze", rng=random.Random(1), threaded=False)
        return s, brain

    def begin(self, s, now=100.0):
        s.start(now)
        s.update(None, [], now + friend.THINK_MIN + 0.01)
        return now + friend.THINK_MIN + 0.01

    def finish_watching(self, s, now):
        now += friend.animation_length(s.turn) + 0.01
        s.update(None, [], now)
        return now

    def sign_letters(self, s, letters, now):
        """Hold each letter until the speller moves on."""
        for letter in letters:
            end = now + config.HOLD_SECONDS + 0.6
            while now < end and s.speller.step < len(s.speller.seq) and s.target() == letter:
                now += 0.05
                s.update(snap_for(letter, now), [], now)
            now += config.COOLDOWN_SECONDS + 0.05
        return now

    def test_the_friend_answers_no_faster_than_the_think_time(self):
        s, _ = self.session([friend.Turn("hey", "spell", "CAT")])
        s.start(100.0)
        self.assertTrue(s.thinking)
        s.update(None, [], 100.1)
        self.assertEqual(s.phase, "idle")                       # still "thinking"
        s.update(None, [], 100.0 + friend.THINK_MIN + 0.01)
        self.assertFalse(s.thinking)
        self.assertEqual(s.phase, "watch")
        self.assertEqual([m.text for m in s.log], ["hey"])      # the friend's words, not a sign gloss

    def test_watch_then_your_turn_then_success_then_next_word(self):
        s, brain = self.session([friend.Turn("Hello!", "spell", "CAT"), friend.Turn("Great!", "sign", "YES")])
        now = self.begin(s)
        self.assertEqual(s.phase, "watch")
        self.assertIsNone(s.target())                           # signing doesn't count while watching
        s.update(snap_for("C", now + 0.5), [], now + 0.5)
        self.assertEqual(s.speller.step, 0)
        now = self.finish_watching(s, now)
        self.assertEqual((s.phase, s.target()), ("turn", "C"))
        now = self.sign_letters(s, "CAT", now)
        self.assertEqual((s.signed, s.streak, s.best), (1, 1, 1))
        ev = brain.events[-1]
        self.assertEqual((ev["type"], ev["word"], ev["mode"]), ("signed_back", "CAT", "spell"))
        self.assertGreater(ev["seconds"], 1.0)
        s.update(None, [], now + friend.THINK_MIN + 0.5)          # the friend reacts and signs YES
        self.assertEqual((s.phase, s.turn.word), ("watch", "YES"))
        self.assertIn("Great!", [m.text for m in s.log])
        self.assertIn("*signed CAT*", [m.text for m in s.log])

    def test_wrong_letters_do_not_advance(self):
        s, _ = self.session([friend.Turn("go", "spell", "CAT")])
        now = self.finish_watching(s, self.begin(s))
        for i in range(60):
            now += 0.05
            s.update(snap_for("B", now), [], now)
        self.assertEqual(s.speller.step, 0)
        self.assertEqual(s.signed, 0)

    def test_word_sign_is_confirmed_by_the_sign_event(self):
        s, brain = self.session([friend.Turn("go", "sign", "YES")])
        now = self.finish_watching(s, self.begin(s))
        self.assertEqual(s.target(), "YES")
        s.update(snap_for(None, now + 0.1), [SimpleNamespace(letter="NO", score=1)], now + 0.1)
        self.assertEqual(s.signed, 0)
        s.update(snap_for(None, now + 0.2), [SimpleNamespace(letter="YES", score=1)], now + 0.2)
        self.assertEqual(s.signed, 1)
        self.assertEqual(brain.events[-1]["mode"], "sign")

    def test_skip_resets_streak_and_moves_on(self):
        s, brain = self.session([friend.Turn("a", "spell", "CAT"), friend.Turn("b", "spell", "DOG"),
                                 friend.Turn("c", "spell", "SUN")])
        now = self.finish_watching(s, self.begin(s))
        now = self.sign_letters(s, "CAT", now)
        s.update(None, [], now + 1.0)
        now = self.finish_watching(s, now + 1.0)
        self.assertEqual(s.streak, 1)
        s.skip(now)
        self.assertEqual((s.streak, s.best, s.phase), (0, 1, "idle"))
        self.assertEqual(brain.events[-1]["type"], "skipped")
        self.assertEqual(brain.events[-1]["word"], "DOG")
        s.update(None, [], now + friend.THINK_MIN + 0.1)
        self.assertEqual(s.turn.word, "SUN")
        s2, _ = self.session([])
        s2.skip(0.0)                                            # nothing to skip: harmless

    def test_replay_returns_to_watching_then_to_your_turn(self):
        s, _ = self.session([friend.Turn("go", "spell", "CAT")])
        now = self.finish_watching(s, self.begin(s))
        self.assertEqual(s.phase, "turn")
        s.replay(now + 1)
        self.assertEqual((s.phase, s.target()), ("watch", None))
        self.finish_watching(s, now + 1)
        self.assertEqual(s.phase, "turn")

    def test_typing_during_your_turn(self):
        s, brain = self.session([friend.Turn("go", "spell", "CAT"), friend.Turn("Nice to meet you!"),
                                 friend.Turn("Let's do this", "sign", "HELLO")])
        now = self.finish_watching(s, self.begin(s))
        s.submit_text("  hi there  ", now)
        self.assertEqual(brain.events[-1], dict(type="chat", text="hi there", name="Tze", count=0, streak=0))
        s.update(snap_for(None, now + 1), [], now + 1)
        self.assertEqual((s.phase, s.turn.word), ("turn", "CAT"))      # chat-only reply: keep going
        self.assertEqual(s.log[-1].text, "Nice to meet you!")
        s.submit_text("do hello", now + 1)
        s.update(snap_for(None, now + 2), [], now + 2)
        self.assertEqual((s.phase, s.turn.word), ("watch", "HELLO"))   # the friend changed the word
        s.submit_text("   ", now)                                      # blank: ignored
        self.assertFalse(s.thinking)

    def test_a_chat_only_answer_while_idle_still_gives_you_something_to_sign(self):
        s, _ = self.session([friend.Turn("just chatting")])
        self.begin(s)
        self.assertEqual(s.phase, "watch")
        self.assertTrue(valid(s.turn))

    def test_messages_typed_while_the_friend_thinks_are_queued_latest_wins(self):
        s, brain = self.session([friend.Turn("a", "spell", "CAT"), friend.Turn("b", "spell", "DOG")])
        s.start(0.0)
        s.submit_text("first", 0.1)
        s.submit_text("second", 0.2)
        s.update(None, [], 1.0)
        self.assertEqual(s.turn.word, "CAT")
        self.assertEqual([e["type"] for e in brain.events], ["start", "chat"])
        self.assertEqual(brain.events[-1]["text"], "second")

    def test_hint_appears_once_after_being_stuck(self):
        s, _ = self.session([friend.Turn("go", "sign", "HELLO")])
        now = self.finish_watching(s, self.begin(s))
        s.update(None, [], now + friend.HINT_AFTER - 1)
        self.assertFalse([m for m in s.log if m.who == "note"])
        s.update(None, [], now + friend.HINT_AFTER + 1)
        s.update(None, [], now + friend.HINT_AFTER + 5)
        notes = [m for m in s.log if m.who == "note"]
        self.assertEqual(len(notes), 1)
        self.assertIn("Flat hand", notes[0].text)

    def test_a_crashing_brain_falls_back_instead_of_freezing(self):
        class Broken:
            name = "claude"
            last_error = None

            def turn(self, event, convo=None):
                raise RuntimeError("kaboom")

        s = friend.FriendSession(Broken(), SIGNS, name="Tze", threaded=False)
        self.begin(s)
        self.assertEqual(s.phase, "watch")
        self.assertIn("kaboom", s.error)
        self.assertIn("offline", s.brain_label.lower())

    def test_threaded_brain_does_not_block_the_game_loop(self):
        class Slow(ScriptedBrain):
            def turn(self, event, convo=None):
                time.sleep(0.25)
                return super().turn(event, convo)

        s = friend.FriendSession(Slow([friend.Turn("hi", "spell", "CAT")]), SIGNS, name="Tze")
        t0 = time.perf_counter()
        s.start(0.0)
        self.assertLess(time.perf_counter() - t0, 0.1)           # returned straight away
        self.assertTrue(s.thinking)
        deadline = time.perf_counter() + 3
        while s.phase == "idle" and time.perf_counter() < deadline:
            s.update(None, [], 10.0)
            time.sleep(0.02)
        self.assertEqual(s.phase, "watch")

    def test_conversation_history_sent_to_the_brain(self):
        s, _ = self.session([friend.Turn("a", "spell", "CAT"), friend.Turn("b", "spell", "DOG")])
        now = self.finish_watching(s, self.begin(s))
        now = self.sign_letters(s, "CAT", now)
        roles = [m["role"] for m in s.convo]
        self.assertEqual(roles, ["user", "assistant", "user"])
        self.assertEqual(json.loads(s.convo[1]["content"])["expect"][0]["word"], "CAT")
        self.assertIn("answered CAT", s.convo[2]["content"])

    def test_progress_for_each_kind_of_step(self):
        s, _ = self.session([friend.Turn("go", "spell", "CAT"), friend.Turn("go", "sign", "YES"),
                             friend.Turn("go", "spell", "ZAP")])
        self.assertEqual(s.progress(None), 0.0)
        now = self.finish_watching(s, self.begin(s))
        for i in range(1, 7):                                  # hold C for ~0.3 s of the 0.5 s needed
            s.update(snap_for("C", now + 0.05 * i), [], now + 0.05 * i)
        self.assertGreater(s.progress(snap_for("C", now + 0.3)), 0.4)
        self.assertLess(s.progress(snap_for("C", now + 0.3)), 1.0)
        s.skip(now)
        s.update(None, [], now + 1.0)
        now = self.finish_watching(s, now + 1.0)
        sn = snap_for(None, now)
        sn["sign_score"] = 0.6
        self.assertAlmostEqual(s.progress(sn), 0.6)
        s.skip(now)
        s.update(None, [], now + 1.0)
        now = self.finish_watching(s, now + 1.0)
        sn["dyn_state"] = {"Z": ("arming", 0.4)}
        self.assertAlmostEqual(s.progress(sn), 0.4)
        sn["dyn_state"] = {"Z": ("drawing", 1.0)}
        self.assertEqual(s.progress(sn), 1.0)

    def test_labels(self):
        s, _ = self.session([])
        self.assertEqual(s.brain_label, "Offline replies")
        claude = friend.ClaudeBrain("k", signs=SIGNS)
        s2 = friend.FriendSession(claude, SIGNS, threaded=False)
        self.assertEqual(s2.brain_label, "Claude")
        claude.last_error = "API error 500"
        self.assertIn("offline", s2.brain_label)


class Screen(unittest.TestCase):
    def setUp(self):
        self.brain = ScriptedBrain([friend.Turn("Hi Tze!", "sign", "HELLO"), friend.Turn("ok", "spell", "CAT")])
        self.session = friend.FriendSession(self.brain, SIGNS, name="Tze", rng=random.Random(1), threaded=False)
        self.screen = friend.FriendScreen(self.session, "FESTIVAL")
        self.canvas = ui.new_canvas(friend.W, friend.H)
        self.frame = np.full((480, 854, 3), 120, np.uint8)

    def draw(self, snap="frame", error=None, now=100.0):
        s = {"t": now, "frame": self.frame, "pred": None, "sign_score": 0.0, "dyn_state": {}} \
            if snap == "frame" else snap
        self.canvas[:] = 0
        self.screen.draw(self.canvas, s, error, now)
        return self.canvas.copy()

    def test_draws_in_every_phase_and_theme(self):
        for theme in ("FESTIVAL", "CYBER_DARK", "NEON_ARCADE", "CLEAN_SLATE"):
            screen = friend.FriendScreen(self.session, theme)
            self.session.turn, self.session.phase = None, "idle"
            for phase, thinking in (("idle", True), ("idle", False)):
                self.session.thinking = thinking
                screen.draw(self.canvas, None, None, 1.0)
            self.session.thinking = False
            self.session.start(0.0)
            self.session.update(None, [], 1.0)
            for now in (1.0, 1.0 + friend.animation_length(self.session.turn) + 0.1):
                self.session.update(None, [], now)
                self.canvas[:] = 0
                screen.draw(self.canvas, {"t": now, "frame": self.frame, "pred": None, "sign_score": 0.4,
                                          "dyn_state": {}}, None, now)
                self.assertGreater(int(self.canvas.max()), 0, theme)
            self.session.turn, self.session.phase = None, "idle"
            self.brain.turns = [friend.Turn("Hi Tze!", "sign", "HELLO"), friend.Turn("ok", "spell", "CAT")]
            self.session.log.clear()

    def test_the_friends_hand_is_drawn_when_it_signs(self):
        before = self.draw(now=1.0)
        self.session.start(0.0)
        self.session.update(None, [], 1.0)
        self.assertIsNotNone(self.session.turn)
        after = self.draw(now=1.0)
        x, y, w, h = (ui.px(v) for v in (40, 84, 560, 322))
        self.assertGreater(int(np.abs(after[y:y + h, x:x + w].astype(int) - before[y:y + h, x:x + w]).sum()), 50000)

    def test_camera_error_and_missing_camera_messages_render(self):
        a = self.draw(snap=None, now=1.0)
        b = self.draw(snap=None, error="Could not open webcam 0", now=1.0)
        self.assertFalse(np.array_equal(a, b))

    def test_send_button_sends_and_keeps_typing(self):
        self.screen.input.text = "hello friend"
        self.screen._queue(("send",))
        self.screen.run_pending(5.0)
        self.assertEqual(self.screen.input.text, "")
        self.assertTrue(self.screen.input.focus)
        self.assertEqual(self.session.log[0].text, "hello friend")
        self.assertEqual(self.brain.events[-1]["text"], "hello friend")
        self.screen.run_pending(5.0)                           # nothing pending: nothing happens

    def test_enter_in_the_box_sends(self):
        self.screen.input.text = "hi"
        self.screen.input.focus = True
        self.screen.handle_key(13)
        self.screen.run_pending(5.0)
        self.assertEqual(self.session.log[0].text, "hi")

    def test_escape_blurs_the_box_first_then_goes_back(self):
        self.screen.input.focus = True
        self.screen.handle_key(27)
        self.assertFalse(self.screen.quit)
        self.assertFalse(self.screen.input.focus)
        self.screen.handle_key(27)
        self.assertTrue(self.screen.quit)
        self.screen.quit = False
        self.screen.handle_key(-1)
        self.assertFalse(self.screen.quit)

    def test_typing_goes_into_the_box_not_the_shortcuts(self):
        self.screen.input.focus = True
        for ch in "rsq":
            self.screen.handle_key(ord(ch))
        self.assertEqual(self.screen.input.text, "rsq")
        self.assertFalse(self.screen.quit)

    def test_buttons_route_to_the_session(self):
        self.session.start(0.0)
        self.session.update(None, [], 1.0)
        with mock.patch.object(self.session, "replay") as replay, mock.patch.object(self.session, "skip") as skip:
            self.screen._queue(("replay",))
            self.screen.run_pending(2.0)
            replay.assert_called_once_with(2.0)
            self.screen._queue(("skip",))
            self.screen.run_pending(3.0)
            skip.assert_called_once_with(3.0)
        self.screen._queue(("quit",))
        self.screen.run_pending(4.0)
        self.assertTrue(self.screen.quit)
        self.assertEqual({"chat", "send", "replay", "skip", "back", "voice", "brain", "free", "key_page", "key_paste",
                          "key_cancel", "dict", "dict_video", "dict_close"}
                         | {f"dict_{w}" for w in friend.DICT_WORDS}, {w.id for w in self.screen.ui.widgets})

    def test_dictionary_shows_the_words_and_the_friend_signs_one(self):
        cells = [w for w in self.screen.ui.widgets if w.id.startswith("dict_") and w.id[5:] in friend.DICT_WORDS]
        self.assertEqual(len(cells), len(friend.DICT_WORDS))
        self.assertFalse(any(c.visible for c in cells))
        self.screen.toggle_dictionary()
        self.assertTrue(all(c.visible for c in cells))
        self.assertFalse(self.screen.input.visible)                # the chat hides behind it
        before = self.draw(now=1.0)
        self.screen.pick_word("HELLO", 1.0)
        turn, _ = self.screen.demo
        self.assertEqual((turn.mode, turn.word), ("sign", "HELLO"))
        self.assertTrue([c for c in cells if c.id == "dict_HELLO"][0].on)
        self.assertFalse([c for c in cells if c.id == "dict_GOOD"][0].on)
        after = self.draw(now=1.6)
        self.assertFalse(np.array_equal(before, after))
        self.screen.handle_key(27)                                 # Esc closes it, not the screen
        self.assertFalse(self.screen.quit)
        self.assertFalse(self.screen.dict_open)
        self.assertFalse(any(c.visible for c in cells))
        self.assertTrue(self.screen.input.visible)

    def test_wrap_text(self):
        text = "the quick brown fox jumps over the lazy dog " * 4
        lines = friend.wrap_text(text, 300, 0.5)
        self.assertGreater(len(lines), 2)
        self.assertEqual(" ".join(lines), text.strip())
        for line in lines:
            self.assertLessEqual(ui.text_size(line, 0.5, 1)[0], 300 + 40)
        self.assertEqual(friend.wrap_text("", 300), [])


class FakeWorker:
    def __init__(self, *a, **kw):
        import queue
        self.events = queue.Queue()
        self.error = None
        self.stopped = False
        self.sign_refs = {}
        self.trail_letter = self.sign_target = self.sign_quiet = None
        self.sign_extra = ()

    def start(self):
        pass

    def latest(self):
        return None

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        pass


class RunLoop(unittest.TestCase):
    def run_loop(self, visible, keys):
        import cv2
        from game import learn as game
        worker = FakeWorker()
        keys = iter(keys)
        brain = ScriptedBrain([friend.Turn("hi", "spell", "CAT")])
        with mock.patch.object(game, "VisionWorker", lambda *a, **k: worker), \
                mock.patch("asl.classifier.SignClassifier"), \
                mock.patch.object(friend, "open_window"), \
                mock.patch.object(cv2, "imshow"), mock.patch.object(cv2, "setMouseCallback"), \
                mock.patch.object(cv2, "destroyAllWindows") as destroy, \
                mock.patch.object(cv2, "getWindowProperty", side_effect=visible), \
                mock.patch.object(cv2, "waitKeyEx", side_effect=lambda *a: next(keys, 27)):
            result = friend.run(name="Tze", brain=brain, window="w", close_window=True)
        return result, worker, brain, destroy

    def test_escape_leaves_cleanly(self):
        result, worker, brain, destroy = self.run_loop(lambda *a: 1, [-1, -1, 27])
        self.assertTrue(result)
        self.assertTrue(worker.stopped)
        self.assertEqual(brain.events[0]["type"], "start")
        destroy.assert_called_once()

    def test_closing_the_window_reports_it(self):
        result, worker, _, _ = self.run_loop(lambda *a: 0, [-1])
        self.assertFalse(result)
        self.assertTrue(worker.stopped)

    def test_tells_the_vision_thread_what_to_watch_for(self):
        import cv2
        from game import learn as game
        worker = FakeWorker()
        seen = []
        keys = iter([-1] * 4)

        def wait(*a):
            seen.append((worker.trail_letter, worker.sign_target))
            return next(keys, 27)

        brain = ScriptedBrain([friend.Turn("hi", "sign", "YES")])
        real = friend.animation_length
        with mock.patch.object(game, "VisionWorker", lambda *a, **k: worker), \
                mock.patch("asl.classifier.SignClassifier"), mock.patch.object(friend, "open_window"), \
                mock.patch.object(friend, "animation_length", lambda t: 0.0), \
                mock.patch.object(friend, "THINK_MIN", 0.0), \
                mock.patch.object(cv2, "imshow"), mock.patch.object(cv2, "setMouseCallback"), \
                mock.patch.object(cv2, "destroyAllWindows"), \
                mock.patch.object(cv2, "getWindowProperty", return_value=1), \
                mock.patch.object(cv2, "waitKeyEx", side_effect=wait):
            friend.run(name="Tze", brain=brain, window="w")
        self.assertIn((None, "YES"), seen)
        self.assertEqual(real(friend.Turn("", "sign", "YES")) > 0, True)


class MainLauncher(unittest.TestCase):
    def test_main_has_a_friend_mode(self):
        import main
        with mock.patch("game.learn.ensure_assets"), mock.patch.object(friend, "run") as run:
            main.main(["--mode", "friend", "--name", "Ana"])
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["name"], "Ana")


if __name__ == "__main__":
    unittest.main()
