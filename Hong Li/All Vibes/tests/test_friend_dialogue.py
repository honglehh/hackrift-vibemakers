"""Digital Friend, conversation edition: short scripted exchanges ("How are you?" -> GOOD), phrases signed
with two hands, and the moving face/body (friend_avatar.py)."""
import io
import json
import random
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import friend  # noqa: E402
import friend_avatar as av  # noqa: E402
import ui_toolkit as ui  # noqa: E402
from asl import db  # noqa: E402

_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


def style(s):
    return mock.patch.object(config, "WORD_STYLE", s)


def playable(t: friend.Turn) -> bool:
    ok_reply = (t.mode == "sign" and t.word in friend.SIGN_WORDS) or (t.mode == "spell" and friend.good_spelling(t.word))
    return bool(ok_reply and all(w in friend.SIGN_WORDS and friend.SIGN_WORDS[w].sign_id in SIGNS for w in t.prompt))


class Script(unittest.TestCase):
    def test_every_exchange_is_playable_and_short(self):
        for ex in friend.EXCHANGES + (friend.HELLO_EX,):
            self.assertTrue(1 <= len(ex.signs) <= 5, ex)
            for w in ex.signs:
                self.assertIn(w, friend.SIGN_WORDS, ex)
                self.assertIn(friend.SIGN_WORDS[w].sign_id, SIGNS, ex)
            self.assertIn(ex.reply, friend.SIGN_WORDS, ex)
            self.assertTrue(friend.good_spelling(ex.reply), ex)        # can be answered either way
            self.assertLess(len(ex.say.split()), 12, ex)
            self.assertTrue(ex.after)

    def test_how_are_you_is_answered_with_good(self):
        self.assertEqual((friend.HOW_EX.signs, friend.HOW_EX.say, friend.HOW_EX.reply),
                         (("HOW", "YOU"), "How are you?", "GOOD"))

    def test_conversation_starts_hello_then_how_are_you_then_varies(self):
        b = friend.OfflineBrain(SIGNS, random.Random(1), style="sign")
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertEqual((t.prompt, t.word), (("HELLO",), "HELLO"))
        t = b.turn({"type": "signed_back", "name": "Tze", "count": 1, "streak": 1})
        self.assertEqual((t.prompt, t.word), (("HOW", "YOU"), "GOOD"))
        seen = [t.say]
        for i in range(2, 30):
            t = b.turn({"type": "signed_back", "name": "Tze", "count": i, "streak": i % 4})
            self.assertTrue(playable(t), t)
            self.assertEqual(t.mode, "sign")
            self.assertTrue(t.prompt)
            seen.append(t.say)
        self.assertGreater(len(set(seen)), 8)                          # lots of different questions
        for a, c in zip(seen, seen[1:]):
            self.assertNotEqual(a, c)

    def test_it_reacts_to_your_answer_before_asking_the_next_thing(self):
        b = friend.OfflineBrain(SIGNS, random.Random(2), style="sign")
        b.turn({"type": "start", "name": "Tze"})
        b.turn({"type": "signed_back", "name": "Tze", "count": 1, "streak": 1})   # now asking HOW YOU
        t = b.turn({"type": "signed_back", "name": "Tze", "count": 2, "streak": 2})
        self.assertTrue(t.say.startswith(friend.HOW_EX.after), t.say)

    def test_reply_mode_follows_the_words_setting(self):
        for s, allowed in (("spell", {"spell"}), ("sign", {"sign"}), ("both", {"spell", "sign"})):
            b = friend.OfflineBrain(SIGNS, random.Random(3), style=s)
            modes = {b.exchange(i).mode for i in range(60)}
            self.assertEqual(modes, allowed, s)
        b = friend.OfflineBrain(SIGNS, random.Random(3))
        with style("spell"):
            self.assertEqual({b.exchange(i).mode for i in range(20)}, {"spell"})

    def test_missing_signs_in_the_database_exclude_that_exchange(self):
        few = {k: v for k, v in SIGNS.items() if k != friend.SIGN_WORDS["EAT"].sign_id}
        b = friend.OfflineBrain(few, random.Random(4), style="sign")
        for i in range(80):
            self.assertNotIn("EAT", b.exchange(i).prompt)

    def test_typing_a_topic_steers_the_next_question(self):
        b = friend.OfflineBrain(SIGNS, random.Random(5), style="sign")
        t = b.turn({"type": "chat", "text": "water"})
        self.assertIn("WATER", t.prompt)
        t = b.turn({"type": "chat", "text": "i love my family"})
        self.assertIn("FAMILY", t.prompt)
        t = b.turn({"type": "chat", "text": "zzzz qqqq"})
        self.assertTrue(playable(t))


class CleanDialogue(unittest.TestCase):
    def fb(self, s="both"):
        return friend.OfflineBrain(SIGNS, random.Random(3), style=s)

    def test_dialogue_shape_is_accepted(self):
        t = friend.clean_turn({"say": "How are you?", "signs": ["how", "You"],
                             "expect": {"mode": "sign", "word": "good"}}, signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.prompt, t.mode, t.word), ("How are you?", ("HOW", "YOU"), "sign", "GOOD"))

    def test_unknown_signs_are_dropped_and_the_rest_kept(self):
        t = friend.clean_turn({"signs": ["HOW", "BANANA", "YOU"], "expect": {"mode": "spell", "word": "OK"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.prompt, t.mode, t.word), (("HOW", "YOU"), "spell", "OK"))

    def test_an_unplayable_answer_falls_back_to_a_whole_exchange(self):
        t = friend.clean_turn({"say": "Quick, sign supercalifragilistic", "signs": ["HOW"],
                             "expect": {"mode": "sign", "word": "SUPERCALIFRAGILISTIC"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertTrue(playable(t) and t.prompt and t.say)
        self.assertNotIn("supercali", t.say)

    def test_words_setting_is_enforced_for_the_answer(self):
        t = friend.clean_turn({"signs": ["HOW", "YOU"], "expect": {"mode": "sign", "word": "GOOD"}},
                            signs=SIGNS, fallback=self.fb("spell"))
        self.assertEqual((t.mode, t.word, t.prompt), ("spell", "GOOD", ("HOW", "YOU")))
        t = friend.clean_turn({"signs": ["HOW", "YOU"], "expect": {"mode": "spell", "word": "GOOD"}},
                            signs=SIGNS, fallback=self.fb("sign"))
        self.assertTrue(playable(t))
        self.assertEqual(t.mode, "sign")

    def test_limits_and_chat_only(self):
        t = friend.clean_turn({"signs": ["YOU"] * 20, "expect": {"mode": "sign", "word": "YES"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual(len(t.prompt), 6)
        t = friend.clean_turn({"say": "just chatting", "signs": ["YOU"], "expect": None}, signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.mode), ("just chatting", None))
        t = friend.clean_turn({"signs": "HOW YOU", "expect": {"mode": "sign", "word": "YES"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.prompt, t.word), ((), "YES"))                      # not a list: ignored


class Response:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Providers(unittest.TestCase):
    def env(self, **kw):
        return mock.patch.dict("os.environ", dict({"FRIEND_PROVIDER": "", "ANTHROPIC_API_KEY": ""}, **kw))

    def test_scripted_by_default_claude_only_with_a_key(self):
        with mock.patch.object(friend, "KEY_FILE", Path("/nonexistent/key")):
            with self.env():
                self.assertIsInstance(friend.make_brain("T", SIGNS), friend.OfflineBrain)
            with self.env(ANTHROPIC_API_KEY="a"):
                self.assertIsInstance(friend.make_brain("T", SIGNS), friend.ClaudeBrain)
            with self.env(ANTHROPIC_API_KEY="a", FRIEND_PROVIDER="offline"):
                self.assertIsInstance(friend.make_brain("T", SIGNS), friend.OfflineBrain)

    def test_no_gemini_leftovers(self):
        self.assertFalse(hasattr(friend, "GeminiBrain"))
        root = Path(__file__).resolve().parents[1]
        for name in ("friend.py", "friend_avatar.py", "README.md", ".gitignore"):
            self.assertNotIn("gemini", (root / name).read_text(encoding="utf-8").lower(), name)

    def test_a_custom_brain_is_a_few_lines(self):
        class Echo(friend.LLMBrain):
            name, label = "echo", "Echo"

            def ask(self, convo):
                return '{"say": "Hi from Echo", "signs": ["HELLO"], "expect": {"mode": "sign", "word": "HELLO"}}'

        t = Echo("k", signs=SIGNS).turn({"type": "start", "name": "Tze"})
        self.assertEqual((t.say, t.prompt, t.word), ("Hi from Echo", ("HELLO",), "HELLO"))

    def test_llm_failures_fall_back_to_the_scripted_friend(self):
        def boom(req, timeout=None):
            raise urllib.error.HTTPError("u", 401, "x", {}, io.BytesIO(b""))

        b = friend.ClaudeBrain("k", signs=SIGNS, fallback=friend.OfflineBrain(SIGNS, random.Random(7), style="both"),
                             opener=boom)
        self.assertTrue(playable(b.turn({"type": "start", "name": "Tze"})))
        self.assertIn("check your key", b.last_error)
        s = friend.FriendSession(b, SIGNS, name="Tze", threaded=False)
        s.start(0.0)
        s.update(None, [], 5.0)
        self.assertIn("offline right now", s.brain_label)


class Phrases(unittest.TestCase):
    def test_length_is_raise_plus_words_plus_glides(self):
        t = friend.Turn("", "sign", "GOOD", ("HOW", "YOU"))
        expect = friend.RAISE + sum(friend.item_length("sign", w) for w in ("HOW", "YOU")) + friend.MOVE
        self.assertAlmostEqual(friend.animation_length(t), expect)
        one = friend.Turn("", "sign", "HELLO", ("HELLO",))
        self.assertAlmostEqual(friend.animation_length(one), friend.RAISE + friend.item_length("sign", "HELLO"))

    def test_hands_sign_the_words_in_order(self):
        t = friend.Turn("", "sign", "GOOD", ("HOW", "YOU", "HAPPY"))
        total = friend.animation_length(t)
        items = [friend.animate(t, x, SIGNS, loop=False).item for x in np.linspace(0, total, 90)]
        self.assertEqual(items, sorted(items))
        self.assertEqual(set(items), {0, 1, 2})
        self.assertEqual(friend.animate(t, total, SIGNS, loop=False).item, 2)
        self.assertAlmostEqual(friend.animate(t, 0.0, SIGNS).total, total)

    def test_the_hand_glides_between_words_instead_of_popping(self):
        t = friend.Turn("", "sign", "GOOD", ("HOW", "YOU"))
        end_of_first = friend.RAISE + friend.item_length("sign", "HOW")
        frames = [friend.animate(t, end_of_first + k * friend.MOVE / 8, SIGNS, loop=False) for k in range(9)]
        xs = [f.anchor[0] + f.offset[0] * friend.PALM * friend.MOVE for f in frames]
        ys = [f.anchor[1] + f.offset[1] * friend.PALM for f in frames]
        jumps = [float(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])) for i in range(8)]
        self.assertTrue(all(np.isfinite(jumps)))
        feats = [f.features for f in frames]
        self.assertGreater(float(np.abs(feats[-1] - feats[0]).max()), 0.05)           # the shape changes...
        steps = [float(np.abs(feats[i + 1] - feats[i]).max()) for i in range(8)]
        self.assertLess(max(steps), 0.7 * sum(steps))                                  # ...gradually

    def test_a_phrase_can_mix_signs_and_spelling(self):
        t = friend.Turn("", "sign", "GOOD", ("HOW", "OK"))
        total = friend.animation_length(t)
        self.assertAlmostEqual(total, friend.RAISE + friend.item_length("sign", "HOW")
                               + friend.item_length("spell", "OK") + friend.MOVE)
        f = friend.animate(t, friend.RAISE + friend.item_length("sign", "HOW") + friend.MOVE + 0.1, SIGNS)
        self.assertEqual(f.item, 1)
        self.assertEqual(f.features.shape, (63,))

    def test_two_handed_signs_get_a_mirrored_second_hand(self):
        both = [w for w, ws in friend.SIGN_WORDS.items() if "both" in (ws.how or "").lower()]
        self.assertGreater(len(both), 5)
        for w in both:
            f = friend.animate(friend.Turn("", "sign", w), friend.RAISE + 0.1, SIGNS)
            self.assertTrue(f.two_handed, w)
            np.testing.assert_allclose(f.other[1][0], -f.offset[0], atol=1e-6)
            np.testing.assert_allclose(f.other[2][0], -f.anchor[0], atol=1e-6)
            self.assertTrue(np.isfinite(f.other[0]).all())
        one = [w for w, ws in friend.SIGN_WORDS.items() if "both" not in (ws.how or "").lower()][0]
        f = friend.animate(friend.Turn("", "sign", one), friend.RAISE + 0.1, SIGNS)
        self.assertFalse(f.two_handed)
        np.testing.assert_allclose(f.other[0], friend._rest_features(), atol=1e-6)      # the free hand just floats

    def test_the_free_hand_is_always_there(self):
        for turn in (friend.Turn("", "sign", "GOOD", ("HOW", "YOU")), friend.Turn("", "spell", "CAT")):
            for x in np.linspace(0, friend.animation_length(turn) + friend.LOOP_REST, 25):
                f = friend.animate(turn, float(x), SIGNS)
                self.assertEqual(len(f.other), 3)
                self.assertTrue(np.isfinite(f.other[0]).all())

    def test_every_sign_says_where_it_is_made(self):
        places = {friend.animate(friend.Turn("", "sign", w), friend.RAISE + 0.1, SIGNS).place
                  for w in friend.usable_sign_words(SIGNS)}
        self.assertTrue(places <= set(friend.PLACE_XY) - {"rest"}, places)
        self.assertEqual(friend.animate(friend.Turn("", "spell", "CAT"), friend.RAISE + 0.1, SIGNS).place, "face")
        self.assertIs(friend.FriendScreen.HAND_PLACE, friend.PLACE_XY)


class Avatar(unittest.TestCase):
    def test_every_mood_has_a_distinct_face(self):
        looks = {m: av.mood_look(m, 5.3) for m in av.MOODS}
        self.assertGreater(looks["talk"].mouth, 0.0)
        self.assertEqual(looks["think"].mouth, 0.0)
        self.assertGreater(looks["think"].gaze[1] * -1, 0.5)                    # eyes up
        self.assertGreater(looks["happy"].tongue, 0.5)
        self.assertGreater(looks["happy"].smile, looks["idle"].smile)
        self.assertGreater(looks["listen"].gaze[0], 0.5)                        # looks at the camera
        for look in looks.values():
            self.assertTrue(np.isfinite([look.bob, look.tilt, look.mouth, look.blink, look.lean]).all())

    def test_it_moves_blinks_and_talks_over_time(self):
        bobs = {round(av.mood_look("idle", t / 10).bob, 2) for t in range(40)}
        self.assertGreater(len(bobs), 10)
        self.assertEqual(av.mood_look("idle", 0.085).blink, 1.0)
        self.assertEqual(av.mood_look("idle", 1.0).blink, 0.0)
        mouths = [av.mood_look("talk", t / 10).mouth for t in range(30)]
        self.assertGreater(max(mouths) - min(mouths), 0.4)
        self.assertEqual(av.mood_look("talk", 1.0, gaze_at=(0.1, 0.2)).gaze, (0.1, 0.2))

    def draw(self, look, rect=(40, 84, 560, 322)):
        canvas = np.full((ui.px(720), ui.px(1280), 3), 7, np.uint8)
        av.draw_avatar(canvas, rect, look, ink="#1E2A5A", fill="#FFF8E7", accent="#E8688A")
        return canvas

    def test_draws_only_inside_its_card(self):
        canvas = self.draw(av.mood_look("talk", 2.0))
        x, y, w, h = (ui.px(v) for v in (40, 84, 560, 322))
        outside = canvas.copy()
        outside[y:y + h, x:x + w] = 7
        self.assertTrue((outside == 7).all())
        self.assertGreater(int((canvas[y:y + h, x:x + w] != 7).sum()), 20000)
        self.assertTrue((canvas[y, x] == 7).all())                              # rounded corner left alone

    def test_different_faces_look_different(self):
        a, b = self.draw(av.mood_look("idle", 1.0)), self.draw(av.mood_look("happy", 1.0))
        self.assertGreater(int(np.abs(a.astype(int) - b.astype(int)).sum()), 5000)
        c = self.draw(av.mood_look("talk", 0.3)), self.draw(av.mood_look("talk", 0.45))
        self.assertFalse(np.array_equal(*c))

    def test_the_character_has_dark_hair_glasses_and_a_tongue(self):
        canvas = self.draw(av.Look(tongue=1.0, smile=1.0))
        dark_hair = ((canvas[..., 0] == 52) & (canvas[..., 1] == 36) & (canvas[..., 2] == 34)).sum()
        pink = ((np.abs(canvas[..., 2].astype(int) - 0xE8) < 6) & (np.abs(canvas[..., 1].astype(int) - 0x68) < 6)).sum()
        self.assertGreater(int(dark_hair), 3000)
        self.assertGreater(int(pink), 20)

    def test_a_custom_png_replaces_the_drawn_character(self):
        import cv2
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "friend_avatar.png"
            sprite = np.zeros((200, 100, 4), np.uint8)
            sprite[..., :3] = (0, 200, 0)
            sprite[..., 3] = 255
            cv2.imwrite(str(png), sprite)
            with mock.patch.object(av, "CUSTOM_FILE", png):
                custom = av.load_custom()
                self.assertIsNotNone(custom)
                canvas = np.full((ui.px(720), ui.px(1280), 3), 7, np.uint8)
                av.draw_avatar(canvas, (40, 84, 560, 322), av.Look(), ink="#000", fill="#FFF", accent="#F0F",
                               custom=custom)
                green = ((canvas[..., 1] == 200) & (canvas[..., 0] == 0)).sum()
                self.assertGreater(int(green), 10000)
        with mock.patch.object(av, "CUSTOM_FILE", Path("/nonexistent/friend_avatar.png")):
            self.assertIsNone(av.load_custom())


class SessionAndScreen(unittest.TestCase):
    def setUp(self):
        self.brain = mock.Mock(spec=["turn", "label", "is_llm", "last_error", "name"])
        self.brain.label, self.brain.is_llm, self.brain.last_error, self.brain.name = "Offline replies", False, None, "x"
        self.turns = [friend.Turn("How are you?", "sign", "GOOD", ("HOW", "YOU")),
                      friend.Turn("Nice!", "sign", "YES", ("YOU", "HAPPY"))]
        self.brain.turn.side_effect = lambda e, c=None: self.turns.pop(0)
        self.s = friend.FriendSession(self.brain, SIGNS, name="Tze", threaded=False)

    def test_mood_follows_the_conversation(self):
        s = self.s
        self.assertEqual(s.mood(0.0), "think")                                  # nothing yet
        s.start(10.0)
        self.assertEqual(s.mood(10.0), "think")
        s.update(None, [], 11.0)
        self.assertEqual(s.phase, "watch")
        self.assertEqual(s.mood(11.0), "talk")
        s.update(None, [], 11.0 + friend.animation_length(s.turn) + 0.1)
        self.assertEqual(s.mood(20.0), "listen")
        s._succeed(30.0)
        self.assertEqual(s.mood(30.5), "happy")
        self.assertNotEqual(s.mood(33.0), "happy")

    def test_the_log_shows_every_word_signed(self):
        self.s.start(0.0)
        self.s.update(None, [], 1.0)
        self.assertEqual([m.text for m in self.s.log], ["How are you?", "*signs HOW YOU*"])

    def test_the_hint_names_the_answer(self):
        self.s.start(0.0)
        self.s.update(None, [], 1.0)
        now = 1.0 + friend.animation_length(self.s.turn) + 0.1
        self.s.update(None, [], now)
        self.s.update(None, [], now + friend.HINT_AFTER + 1)
        self.assertIn("GOOD", [m for m in self.s.log if m.who == "note"][0].text)

    def draw(self, now, theme="FESTIVAL"):
        screen = friend.FriendScreen(self.s, theme)
        canvas = ui.new_canvas(friend.W, friend.H)
        snap = {"t": now, "frame": np.full((480, 854, 3), 100, np.uint8), "pred": None, "sign_score": 0.0,
                "dyn_state": {}}
        screen.draw(canvas, snap, None, now)
        return canvas

    def test_two_floating_hands_are_drawn_even_while_idle(self):
        idle = self.draw(1.0)
        x, y, w, h = (ui.px(v) for v in (40, 84, 560, 322))
        card = idle[y:y + h, x:x + w].astype(int)
        left, right = card[:, :w // 3], card[:, 2 * w // 3:]
        white = lambda a: int(((a > 245).all(axis=2)).sum())               # noqa: E731 - hand fill is white
        self.assertGreater(white(left), 800)
        self.assertGreater(white(right), 800)

    def test_the_signing_hand_goes_to_where_the_sign_is_made(self):
        self.s.start(0.0)
        self.s.update(None, [], 1.0)
        a = self.draw(1.0 + 0.3)
        b = self.draw(1.0 + 1.6)
        self.assertFalse(np.array_equal(a, b))

    def test_banner_shows_phrase_then_the_answer_you_owe(self):
        self.s.start(0.0)
        self.s.update(None, [], 1.0)
        watch = self.draw(1.5)
        self.s.update(None, [], 1.0 + friend.animation_length(self.s.turn) + 0.2)
        self.assertEqual(self.s.phase, "turn")
        turn = self.draw(1.0 + friend.animation_length(self.s.turn) + 0.3)
        x, y, w, h = (ui.px(v) for v in (40 + 560 - 276, 94, 262, 36))
        self.assertFalse(np.array_equal(watch[y:y + h, x:x + w], turn[y:y + h, x:x + w]))

    def test_every_theme_and_style_draws_a_whole_conversation(self):
        for theme in ("FESTIVAL", "CYBER_DARK", "NEON_ARCADE", "CLEAN_SLATE"):
            for st in ("spell", "sign", "both"):
                with style(st):
                    brain = friend.OfflineBrain(SIGNS, random.Random(1))
                    s = friend.FriendSession(brain, SIGNS, name="Tze", threaded=False)
                    screen = friend.FriendScreen(s, theme)
                    canvas = ui.new_canvas(friend.W, friend.H)
                    now = 0.0
                    s.start(now)
                    for _ in range(3):
                        now += 1.0
                        s.update(None, [], now)
                        for dt in (0.2, 1.5, friend.animation_length(s.turn) + 0.2):
                            screen.draw(canvas, None, None, now + dt)
                            s.update(None, [], now + dt)
                        s._succeed(now + 5)
                        now += 6
                        s.update(None, [], now)
                    self.assertGreater(int(canvas.max()), 0)


if __name__ == "__main__":
    unittest.main()
