"""AI twin, conversation edition: short scripted exchanges ("How are you?" -> GOOD), phrases signed
with two hands, the Gemini hookup, and the moving face/body (twin_avatar.py)."""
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
import twin  # noqa: E402
import twin_avatar as av  # noqa: E402
import ui_toolkit as ui  # noqa: E402
from asl import db  # noqa: E402

_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


def style(s):
    return mock.patch.object(config, "WORD_STYLE", s)


def playable(t: twin.Turn) -> bool:
    ok_reply = (t.mode == "sign" and t.word in twin.SIGN_WORDS) or (t.mode == "spell" and twin.good_spelling(t.word))
    return bool(ok_reply and all(w in twin.SIGN_WORDS and twin.SIGN_WORDS[w].sign_id in SIGNS for w in t.prompt))


class Script(unittest.TestCase):
    def test_every_exchange_is_playable_and_short(self):
        for ex in twin.EXCHANGES + (twin.HELLO_EX,):
            self.assertTrue(1 <= len(ex.signs) <= 5, ex)
            for w in ex.signs:
                self.assertIn(w, twin.SIGN_WORDS, ex)
                self.assertIn(twin.SIGN_WORDS[w].sign_id, SIGNS, ex)
            self.assertIn(ex.reply, twin.SIGN_WORDS, ex)
            self.assertTrue(twin.good_spelling(ex.reply), ex)        # can be answered either way
            self.assertLess(len(ex.say.split()), 12, ex)
            self.assertTrue(ex.after)

    def test_how_are_you_is_answered_with_good(self):
        self.assertEqual((twin.HOW_EX.signs, twin.HOW_EX.say, twin.HOW_EX.reply),
                         (("HOW", "YOU"), "How are you?", "GOOD"))

    def test_conversation_starts_hello_then_how_are_you_then_varies(self):
        b = twin.OfflineBrain(SIGNS, random.Random(1), style="sign")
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
        b = twin.OfflineBrain(SIGNS, random.Random(2), style="sign")
        b.turn({"type": "start", "name": "Tze"})
        b.turn({"type": "signed_back", "name": "Tze", "count": 1, "streak": 1})   # now asking HOW YOU
        t = b.turn({"type": "signed_back", "name": "Tze", "count": 2, "streak": 2})
        self.assertTrue(t.say.startswith(twin.HOW_EX.after), t.say)

    def test_reply_mode_follows_the_words_setting(self):
        for s, allowed in (("spell", {"spell"}), ("sign", {"sign"}), ("both", {"spell", "sign"})):
            b = twin.OfflineBrain(SIGNS, random.Random(3), style=s)
            modes = {b.exchange(i).mode for i in range(60)}
            self.assertEqual(modes, allowed, s)
        b = twin.OfflineBrain(SIGNS, random.Random(3))
        with style("spell"):
            self.assertEqual({b.exchange(i).mode for i in range(20)}, {"spell"})

    def test_missing_signs_in_the_database_exclude_that_exchange(self):
        few = {k: v for k, v in SIGNS.items() if k != twin.SIGN_WORDS["EAT"].sign_id}
        b = twin.OfflineBrain(few, random.Random(4), style="sign")
        for i in range(80):
            self.assertNotIn("EAT", b.exchange(i).prompt)

    def test_typing_a_topic_steers_the_next_question(self):
        b = twin.OfflineBrain(SIGNS, random.Random(5), style="sign")
        t = b.turn({"type": "chat", "text": "water"})
        self.assertIn("WATER", t.prompt)
        t = b.turn({"type": "chat", "text": "i love my family"})
        self.assertIn("FAMILY", t.prompt)
        t = b.turn({"type": "chat", "text": "zzzz qqqq"})
        self.assertTrue(playable(t))


class CleanDialogue(unittest.TestCase):
    def fb(self, s="both"):
        return twin.OfflineBrain(SIGNS, random.Random(3), style=s)

    def test_dialogue_shape_is_accepted(self):
        t = twin.clean_turn({"say": "How are you?", "signs": ["how", "You"],
                             "expect": {"mode": "sign", "word": "good"}}, signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.prompt, t.mode, t.word), ("How are you?", ("HOW", "YOU"), "sign", "GOOD"))

    def test_unknown_signs_are_dropped_and_the_rest_kept(self):
        t = twin.clean_turn({"signs": ["HOW", "BANANA", "YOU"], "expect": {"mode": "spell", "word": "OK"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.prompt, t.mode, t.word), (("HOW", "YOU"), "spell", "OK"))

    def test_an_unplayable_answer_falls_back_to_a_whole_exchange(self):
        t = twin.clean_turn({"say": "Quick, sign supercalifragilistic", "signs": ["HOW"],
                             "expect": {"mode": "sign", "word": "SUPERCALIFRAGILISTIC"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertTrue(playable(t) and t.prompt and t.say)
        self.assertNotIn("supercali", t.say)

    def test_words_setting_is_enforced_for_the_answer(self):
        t = twin.clean_turn({"signs": ["HOW", "YOU"], "expect": {"mode": "sign", "word": "GOOD"}},
                            signs=SIGNS, fallback=self.fb("spell"))
        self.assertEqual((t.mode, t.word, t.prompt), ("spell", "GOOD", ("HOW", "YOU")))
        t = twin.clean_turn({"signs": ["HOW", "YOU"], "expect": {"mode": "spell", "word": "GOOD"}},
                            signs=SIGNS, fallback=self.fb("sign"))
        self.assertTrue(playable(t))
        self.assertEqual(t.mode, "sign")

    def test_limits_and_chat_only(self):
        t = twin.clean_turn({"signs": ["YOU"] * 20, "expect": {"mode": "sign", "word": "YES"}},
                            signs=SIGNS, fallback=self.fb())
        self.assertEqual(len(t.prompt), 6)
        t = twin.clean_turn({"say": "just chatting", "signs": ["YOU"], "expect": None}, signs=SIGNS, fallback=self.fb())
        self.assertEqual((t.say, t.mode), ("just chatting", None))
        t = twin.clean_turn({"signs": "HOW YOU", "expect": {"mode": "sign", "word": "YES"}},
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


def gemini_reply(text):
    return Response({"candidates": [{"content": {"parts": [{"text": text}]}}]})


class GeminiBrain(unittest.TestCase):
    def brain(self, opener, s="both"):
        fb = twin.OfflineBrain(SIGNS, random.Random(7), style=s)
        return twin.GeminiBrain("g-key", signs=SIGNS, fallback=fb, opener=opener)

    def test_request_shape_and_dialogue_answer(self):
        seen = {}

        def opener(req, timeout=None):
            seen.update(url=req.full_url, headers={k.lower(): v for k, v in req.header_items()},
                        body=json.loads(req.data.decode()))
            return gemini_reply('{"say": "How are you?", "signs": ["HOW", "YOU"], '
                                '"expect": {"mode": "sign", "word": "GOOD"}}')

        b = self.brain(opener)
        convo = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "{}"},
                 {"role": "user", "content": "[The player answered HELLO]"}]
        t = b.turn({"type": "signed_back"}, convo)
        self.assertEqual((t.prompt, t.word), (("HOW", "YOU"), "GOOD"))
        self.assertIsNone(b.last_error)
        self.assertIn("generativelanguage.googleapis.com", seen["url"])
        self.assertIn(twin.DEFAULT_GEMINI_MODEL, seen["url"])
        self.assertEqual(seen["headers"]["x-goog-api-key"], "g-key")
        self.assertNotIn("g-key", seen["url"])                                  # the key is never in the URL
        self.assertEqual([c["role"] for c in seen["body"]["contents"]], ["user", "model", "user"])
        self.assertIn("HOW", seen["body"]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(seen["body"]["generationConfig"]["responseMimeType"], "application/json")

    def test_model_can_be_changed_with_an_environment_variable(self):
        with mock.patch.dict("os.environ", {"TWIN_GEMINI_MODEL": "gemini-9-ultra"}):
            self.assertEqual(twin.GeminiBrain("k").model, "gemini-9-ultra")

    def test_failures_fall_back_to_the_offline_twin(self):
        def http(code):
            def opener(req, timeout=None):
                raise urllib.error.HTTPError(twin.GEMINI_URL, code, "x", {}, io.BytesIO(b""))
            return opener

        b = self.brain(http(400))
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertTrue(playable(t))
        self.assertIn("check your key", b.last_error)
        b = self.brain(http(429))
        b.turn({"type": "start", "name": "Tze"})
        self.assertIn("429", b.last_error)
        b = self.brain(lambda req, timeout=None: Response({"candidates": []}))            # blocked / empty
        self.assertTrue(playable(b.turn({"type": "start", "name": "Tze"})))
        self.assertIn("no text", b.last_error)
        b = self.brain(lambda req, timeout=None: gemini_reply("sorry, I can't"))
        self.assertTrue(playable(b.turn({"type": "chat", "text": "hi"})))
        self.assertTrue(b.last_error)

    def test_screen_label_and_error_line(self):
        b = self.brain(lambda req, timeout=None: Response({"candidates": []}))
        s = twin.TwinSession(b, SIGNS, name="Tze", threaded=False)
        self.assertEqual(s.brain_label, "Gemini")
        s.start(0.0)
        s.update(None, [], 5.0)
        self.assertIn("offline right now", s.brain_label)


class Providers(unittest.TestCase):
    ENV = {"TWIN_PROVIDER": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "ANTHROPIC_API_KEY": ""}

    def env(self, **kw):
        return mock.patch.dict("os.environ", dict(self.ENV, **kw))

    def no_files(self):
        gone = Path("/nonexistent/key")
        return mock.patch.multiple(twin, KEY_FILE=gone, GEMINI_KEY_FILE=gone)

    def test_auto_prefers_gemini_then_claude_then_offline(self):
        with self.no_files():
            with self.env():
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.OfflineBrain)
            with self.env(ANTHROPIC_API_KEY="a"):
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.ClaudeBrain)
            with self.env(ANTHROPIC_API_KEY="a", GEMINI_API_KEY=" g "):
                b = twin.make_brain("T", SIGNS)
                self.assertIsInstance(b, twin.GeminiBrain)
                self.assertEqual(b.api_key, "g")
            with self.env(GOOGLE_API_KEY="g2"):
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.GeminiBrain)

    def test_twin_provider_forces_a_choice(self):
        with self.no_files():
            both = dict(ANTHROPIC_API_KEY="a", GEMINI_API_KEY="g")
            with self.env(TWIN_PROVIDER="claude", **both):
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.ClaudeBrain)
            with self.env(TWIN_PROVIDER="gemini", **both):
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.GeminiBrain)
            with self.env(TWIN_PROVIDER="offline", **both):
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.OfflineBrain)
            with self.env(TWIN_PROVIDER="gemini", ANTHROPIC_API_KEY="a"):      # no Gemini key: not Claude
                self.assertIsInstance(twin.make_brain("T", SIGNS), twin.OfflineBrain)

    def test_gemini_key_file_is_used_and_git_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / ".twin_gemini_key"
            f.write_text("g-from-file\n")
            with self.env(), mock.patch.object(twin, "GEMINI_KEY_FILE", f):
                self.assertEqual(twin.find_gemini_key(), "g-from-file")
        self.assertIn(".twin_gemini_key", (config.ROOT / ".gitignore").read_text())

    def test_a_custom_brain_is_a_few_lines(self):
        class Echo(twin.LLMBrain):
            name, label = "echo", "Echo"

            def ask(self, convo):
                return '{"say": "Hi from Echo", "signs": ["HELLO"], "expect": {"mode": "sign", "word": "HELLO"}}'

        t = Echo("k", signs=SIGNS).turn({"type": "start", "name": "Tze"})
        self.assertEqual((t.say, t.prompt, t.word), ("Hi from Echo", ("HELLO",), "HELLO"))


class Phrases(unittest.TestCase):
    def test_length_is_the_words_plus_short_gaps(self):
        t = twin.Turn("", "sign", "GOOD", ("HOW", "YOU"))
        expect = sum(twin.item_length("sign", w) for w in ("HOW", "YOU")) + twin.WORD_GAP
        self.assertAlmostEqual(twin.animation_length(t), expect)
        one = twin.Turn("", "sign", "HELLO", ("HELLO",))
        self.assertAlmostEqual(twin.animation_length(one), twin.item_length("sign", "HELLO"))

    def test_hands_sign_the_words_in_order(self):
        t = twin.Turn("", "sign", "GOOD", ("HOW", "YOU", "HAPPY"))
        total = twin.animation_length(t)
        items = [twin.animate(t, x, SIGNS, loop=False).item for x in np.linspace(0, total, 60)]
        self.assertEqual(items, sorted(items))
        self.assertEqual(set(items), {0, 1, 2})
        self.assertEqual(twin.animate(t, total, SIGNS, loop=False).item, 2)
        f = twin.animate(t, 0.0, SIGNS)
        self.assertAlmostEqual(f.total, total)

    def test_a_phrase_can_mix_signs_and_spelling(self):
        t = twin.Turn("", "sign", "GOOD", ("HOW", "OK"))
        total = twin.animation_length(t)
        self.assertAlmostEqual(total, twin.item_length("sign", "HOW") + twin.item_length("spell", "OK") + twin.WORD_GAP)
        f = twin.animate(t, twin.item_length("sign", "HOW") + twin.WORD_GAP + 0.1, SIGNS)
        self.assertEqual(f.item, 1)
        self.assertEqual(f.features.shape, (63,))

    def test_two_handed_signs_get_a_mirrored_second_hand(self):
        both = [w for w, ws in twin.SIGN_WORDS.items() if "both" in (ws.how or "").lower()]
        self.assertGreater(len(both), 5)
        for w in both:
            f = twin.animate(twin.Turn("", "sign", w), 0.0, SIGNS)
            self.assertIsNotNone(f.other, w)
            np.testing.assert_allclose(f.other[1][0], -f.offset[0], atol=1e-6)
            self.assertTrue(np.isfinite(f.other[0]).all())
        one = [w for w, ws in twin.SIGN_WORDS.items() if "both" not in (ws.how or "").lower()]
        self.assertIsNone(twin.animate(twin.Turn("", "sign", one[0]), 0.0, SIGNS).other)

    def test_every_sign_says_where_it_is_made(self):
        places = {twin.animate(twin.Turn("", "sign", w), 0.5, SIGNS).place for w in twin.usable_sign_words(SIGNS)}
        self.assertTrue(places <= set(twin.TwinScreen.HAND_PLACE), places)
        self.assertEqual(twin.animate(twin.Turn("", "spell", "CAT"), 0.0, SIGNS).place, "face")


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
            png = Path(d) / "twin_avatar.png"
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
        with mock.patch.object(av, "CUSTOM_FILE", Path("/nonexistent/twin_avatar.png")):
            self.assertIsNone(av.load_custom())


class SessionAndScreen(unittest.TestCase):
    def setUp(self):
        self.brain = mock.Mock(spec=["turn", "label", "is_llm", "last_error", "name"])
        self.brain.label, self.brain.is_llm, self.brain.last_error, self.brain.name = "Offline replies", False, None, "x"
        self.turns = [twin.Turn("How are you?", "sign", "GOOD", ("HOW", "YOU")),
                      twin.Turn("Nice!", "sign", "YES", ("YOU", "HAPPY"))]
        self.brain.turn.side_effect = lambda e, c=None: self.turns.pop(0)
        self.s = twin.TwinSession(self.brain, SIGNS, name="Tze", threaded=False)

    def test_mood_follows_the_conversation(self):
        s = self.s
        self.assertEqual(s.mood(0.0), "think")                                  # nothing yet
        s.start(10.0)
        self.assertEqual(s.mood(10.0), "think")
        s.update(None, [], 11.0)
        self.assertEqual(s.phase, "watch")
        self.assertEqual(s.mood(11.0), "talk")
        s.update(None, [], 11.0 + twin.animation_length(s.turn) + 0.1)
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
        now = 1.0 + twin.animation_length(self.s.turn) + 0.1
        self.s.update(None, [], now)
        self.s.update(None, [], now + twin.HINT_AFTER + 1)
        self.assertIn("GOOD", [m for m in self.s.log if m.who == "note"][0].text)

    def draw(self, now, theme="FESTIVAL"):
        screen = twin.TwinScreen(self.s, theme)
        canvas = ui.new_canvas(twin.W, twin.H)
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
        self.s.update(None, [], 1.0 + twin.animation_length(self.s.turn) + 0.2)
        self.assertEqual(self.s.phase, "turn")
        turn = self.draw(1.0 + twin.animation_length(self.s.turn) + 0.3)
        x, y, w, h = (ui.px(v) for v in (40 + 560 - 276, 94, 262, 36))
        self.assertFalse(np.array_equal(watch[y:y + h, x:x + w], turn[y:y + h, x:x + w]))

    def test_every_theme_and_style_draws_a_whole_conversation(self):
        for theme in ("FESTIVAL", "CYBER_DARK", "NEON_ARCADE", "CLEAN_SLATE"):
            for st in ("spell", "sign", "both"):
                with style(st):
                    brain = twin.OfflineBrain(SIGNS, random.Random(1))
                    s = twin.TwinSession(brain, SIGNS, name="Tze", threaded=False)
                    screen = twin.TwinScreen(s, theme)
                    canvas = ui.new_canvas(twin.W, twin.H)
                    now = 0.0
                    s.start(now)
                    for _ in range(3):
                        now += 1.0
                        s.update(None, [], now)
                        for dt in (0.2, 1.5, twin.animation_length(s.turn) + 0.2):
                            screen.draw(canvas, None, None, now + dt)
                            s.update(None, [], now + dt)
                        s._succeed(now + 5)
                        now += 6
                        s.update(None, [], now)
                    self.assertGreater(int(canvas.max()), 0)


if __name__ == "__main__":
    unittest.main()
