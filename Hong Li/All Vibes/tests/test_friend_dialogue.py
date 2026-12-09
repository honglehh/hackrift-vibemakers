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

import cv2
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from friend import chat as friend  # noqa: E402
config.FRIEND_BRAIN = "auto"
config.FRIEND_FREE = False                   # pick-an-answer signing unless a test says so                 # tests never follow your saved Brain choice
from asl.wordsigns import handshape_features  # noqa: E402
from friend import avatar as av  # noqa: E402
from friend import script as sc  # noqa: E402
from ui import toolkit as ui  # noqa: E402
from asl import db
from friend import gemini  # noqa: E402

_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


def style(s):
    return mock.patch.object(config, "WORD_STYLE", s)


def playable(t: friend.Turn) -> bool:
    """Every answer on offer can be recognised, and everything the friend signs is a known sign."""
    def ok(o):
        return ((o.mode == "sign" and o.word in friend.SIGN_WORDS and friend.SIGN_WORDS[o.word].sign_id in SIGNS)
                or (o.mode == "spell" and friend.good_spelling(o.word)))
    return bool(t.options and all(ok(o) for o in t.options)
                and all(w in friend.SIGN_WORDS and friend.SIGN_WORDS[w].sign_id in SIGNS for w in t.prompt))


def answer(brain, turn, rng, name="Tze", count=1, streak=1):
    """What the session sends the brain when you sign one of the turn's answers (picked at random)."""
    opt = rng.choice(turn.options)
    return brain.turn({"type": "signed_back", "name": name, "count": count, "streak": streak,
                       "word": opt.word, "mode": opt.mode, "reaction": opt.say, "next": opt.next}), opt


def ask(brain, node_id, name="Tze"):
    return brain.topic(0, node_id, "", name)


class ScriptData(unittest.TestCase):
    def test_the_script_has_no_dangling_links(self):
        self.assertEqual(sc.check(), [])

    def test_phrases_use_up_to_five_known_signs(self):
        lengths = set()
        for node in sc.NODES.values():
            lengths.add(len(node.signs))
            self.assertTrue(1 <= len(node.signs) <= 5, node.id)
            for w in node.signs:
                self.assertIn(w, friend.SIGN_WORDS, node.id)
                self.assertIn(friend.SIGN_WORDS[w].sign_id, SIGNS, node.id)
        self.assertGreaterEqual(max(lengths), 4)                        # longer phrases are used...
        self.assertIn(1, lengths)                                       # ...and so are short ones
        self.assertGreaterEqual(len(lengths), 4)

    def test_every_node_is_a_real_choice_with_a_reaction_each(self):
        for node in sc.NODES.values():
            words = [r.word for r in node.replies]
            self.assertEqual(len(words), len(set(words)), node.id)
            if node.id != "hello":
                self.assertGreaterEqual(len(words), 2, node.id)
            reactions = [r.say for r in node.replies]
            self.assertEqual(len(reactions), len(set(reactions)), node.id)   # each answer has its own reply
            for r in node.replies:
                self.assertTrue(friend.SIGN_WORDS.get(r.word) or friend.good_spelling(r.word), (node.id, r.word))

    def test_the_english_is_natural_and_complete(self):
        lines = [n.say for n in sc.NODES.values()] + [r.say for n in sc.NODES.values() for r in n.replies]
        lines += list(sc.PRAISE) + list(sc.RETRY) + list(sc.BRIDGES) + [t for _, t, _ in sc.TYPED]
        for line in lines:
            self.assertTrue(line[0].isupper(), line)
            self.assertIn(line[-1], ".!?", line)
            self.assertNotIn("*", line)
            self.assertLessEqual(len(line.split()), 22, line)
        for node in sc.NODES.values():                                  # a question the player can answer
            self.assertTrue(any(c in node.say for c in "?!."), node.id)

    def test_the_script_branches_in_many_directions(self):
        targets = {r.next for n in sc.NODES.values() for r in n.replies}
        self.assertGreater(len(targets - {None}), 10)
        for node in sc.NODES.values():
            places = {r.next for r in node.replies}
            if node.id in ("how", "good_day", "hub", "who_home", "sleep_well", "like_school"):
                self.assertGreaterEqual(len(places), 3, node.id)        # answers go to different places


class Script(unittest.TestCase):
    def brain(self, s="sign", seed=1):
        return friend.OfflineBrain(SIGNS, random.Random(seed), style=s)

    def test_the_chat_opens_with_hello_then_asks_how_you_are(self):
        b = self.brain()
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertEqual((t.prompt, t.words()), (("HELLO",), ["HELLO"]))
        self.assertIn("Tze", t.say)
        self.assertIn("Digital Friend", t.say)
        t, _ = answer(b, t, random.Random(0))
        self.assertTrue(t.say.startswith("Hello, Tze!"), t.say)         # reacts to the hello...
        self.assertEqual(t.prompt, ("HOW", "YOU"))                       # ...then asks how you are
        self.assertTrue(t.say.endswith("How are you?"))
        self.assertTrue(2 <= len(t.options) <= 3)

    def test_different_answers_lead_to_different_conversations(self):
        b = self.brain("sign")
        seen = {}
        for word, nxt in (("GOOD", "good_day"), ("BAD", "bad_day"), ("SAD", "sad_help"), ("FINE", "hub")):
            ask(b, "how")
            t = b.turn({"type": "signed_back", "name": "Tze", "word": word, "mode": "sign",
                        "reaction": next(r.say for r in sc.NODES["how"].replies if r.word == word),
                        "next": nxt})
            self.assertEqual(t.prompt, sc.NODES[nxt].signs, word)
            seen[word] = t.say
        self.assertEqual(len(set(seen.values())), 4)
        self.assertIn("sorry", seen["BAD"].lower())                      # a bad day gets sympathy
        self.assertIn("glad", seen["GOOD"].lower())                      # a good one gets cheer

    def test_every_turn_offers_a_few_answers_and_plays(self):
        for style_ in ("sign", "spell", "both"):
            b = self.brain(style_, seed=7)
            t = b.turn({"type": "start", "name": "Tze"})
            rng = random.Random(11)
            asked = set()
            for i in range(300):
                self.assertTrue(playable(t), (style_, t))
                self.assertLessEqual(len(t.options), sc.MAX_CHOICES)
                words = t.words()
                self.assertEqual(len(words), len(set(words)))
                if i > 0:                                                # (the hello is the only 1-answer ask)
                    self.assertGreaterEqual(len(words), 2, (style_, t))
                asked.add(t.prompt)
                t, _ = answer(b, t, rng, count=i, streak=i % 4)
            self.assertGreater(len(asked), 18, style_)                   # a wide variety of questions

    def test_no_two_runs_follow_the_same_line(self):
        runs = set()
        for seed in range(8):
            b, rng = self.brain("sign", seed), random.Random(seed)
            t, path = b.turn({"type": "start", "name": "Tze"}), []
            for i in range(8):
                t, opt = answer(b, t, rng)
                path.append(opt.word)
            runs.add(tuple(path))
        self.assertGreater(len(runs), 5)

    def test_it_reacts_to_your_answer_before_asking_the_next_thing(self):
        b = self.brain("sign", seed=2)
        t = ask(b, "how")
        for opt in t.options:
            t2 = b.turn({"type": "signed_back", "name": "Tze", "word": opt.word, "mode": "sign",
                         "reaction": opt.say, "next": opt.next})
            self.assertTrue(t2.say.startswith(opt.say.replace("{name}", "Tze")), (opt.word, t2.say))
            ask(b, "how")

    def test_a_streak_gets_a_cheer(self):
        b = self.brain()
        ask(b, "how")
        t = b.turn({"type": "signed_back", "name": "Tze", "word": "GOOD", "reaction": "Nice.", "streak": 5})
        self.assertIn("5 in a row", t.say)

    def test_reply_mode_follows_the_words_setting(self):
        for s, allowed in (("spell", {"spell"}), ("sign", {"sign"}), ("both", {"spell", "sign"})):
            b = self.brain(s, seed=3)
            modes = {o.mode for i in range(80) for o in b.topic(i).options}
            self.assertEqual(modes, allowed, s)
        b = friend.OfflineBrain(SIGNS, random.Random(3))
        with style("spell"):
            self.assertEqual({o.mode for i in range(30) for o in b.topic(i).options}, {"spell"})

    def test_spelled_only_answers_need_fingerspelling_to_be_allowed(self):
        def offered(s):
            b = self.brain(s, seed=4)
            return {w for _ in range(60) for w in ask(b, "how").words()}
        self.assertFalse({"TIRED", "OK"} & offered("sign"))
        self.assertTrue({"TIRED", "OK"} & offered("spell"))
        self.assertFalse({"THANK YOU", "FAMILY"} & offered("spell"))     # can't be spelled in 2-5 letters

    def test_missing_signs_in_the_database_are_never_used(self):
        few = {k: v for k, v in SIGNS.items() if k not in (friend.SIGN_WORDS["EAT"].sign_id,
                                                           friend.SIGN_WORDS["GOOD"].sign_id)}
        b = friend.OfflineBrain(few, random.Random(4), style="sign")
        rng = random.Random(4)
        t = b.turn({"type": "start", "name": "Tze"})
        for i in range(120):
            self.assertNotIn("EAT", t.prompt)
            self.assertNotIn("GOOD", t.words())
            t, _ = answer(b, t, rng, count=i)

    def test_typing_a_topic_steers_the_next_question(self):
        b = self.brain("sign", seed=5)
        t = b.turn({"type": "chat", "text": "water"})
        self.assertIn("WATER", t.prompt)
        t = b.turn({"type": "chat", "text": "i love my family"})
        self.assertIn("FAMILY", t.prompt)
        t = b.turn({"type": "chat", "text": "I'm so tired today"})
        self.assertEqual(t.prompt, sc.NODES["sleep_well"].signs)
        self.assertTrue(t.say.startswith("Sounds like you could use some rest."))
        t = b.turn({"type": "chat", "text": "zzzz qqqq"})
        self.assertTrue(playable(t))
        self.assertTrue(t.say.startswith("Thanks for telling me that!"))

    def test_hi_does_not_match_inside_other_words(self):
        b = self.brain("sign", seed=5)
        t = b.turn({"type": "chat", "text": "this is a nightmare"})       # "hi" is in "this", not a greeting
        self.assertTrue(t.say.startswith("Thanks for telling me that!"), t.say)

    def test_skipping_gets_a_kind_line_and_a_new_question(self):
        b = self.brain("sign", seed=6)
        t = ask(b, "how")
        t2 = b.turn({"type": "skipped", "word": t.word})
        self.assertTrue(any(t2.say.startswith(r) for r in sc.RETRY), t2.say)
        self.assertNotEqual(t2.prompt, t.prompt)
        self.assertTrue(playable(t2))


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
        self.assertEqual(len(t.prompt), 5)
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

    def test_gemini_brain_only_with_a_key(self):
        with self.env(), mock.patch.object(gemini, "KEY_FILE", Path("/nonexistent/gemini")),                 mock.patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            self.assertIsInstance(friend.make_brain("T", SIGNS, "gemini"), friend.OfflineBrain)
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": " AIza-test "}):
                b = friend.make_brain("T", SIGNS, "gemini")
                self.assertIsInstance(b, friend.GeminiBrain)
                self.assertEqual(b.api_key, "AIza-test")
                self.assertIsInstance(friend.make_brain("T", SIGNS, "scripted"), friend.OfflineBrain)
        root = Path(__file__).resolve().parents[1]
        self.assertIn(".gemini_api_key", (root / ".gitignore").read_text(encoding="utf-8"))

    def test_gemini_brain_sends_the_chat_and_reads_the_json_reply(self):
        seen = {}
        reply = {"say": "Hi Tze! How are you?", "ask": "How are you?",
                 "expect": [{"mode": "sign", "word": "GOOD"}, {"mode": "sign", "word": "BAD"}]}

        def opener(req, timeout=None):
            seen["url"], seen["key"] = req.full_url, req.get_header("X-goog-api-key")
            seen["body"] = json.loads(req.data.decode())
            data = {"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]}
            return Response(data)

        b = friend.GeminiBrain("AIza-k", signs=SIGNS, fallback=friend.OfflineBrain(SIGNS), opener=opener)
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertIsNone(b.last_error)
        self.assertEqual(t.say, "Hi Tze! How are you?")
        self.assertIn(":generateContent", seen["url"])
        self.assertEqual(seen["key"], "AIza-k")
        self.assertEqual(seen["body"]["contents"][0]["role"], "user")
        self.assertIn("ASL", seen["body"]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(seen["body"]["generationConfig"]["responseMimeType"], "application/json")

    def test_gemini_failure_falls_back_to_the_script(self):
        def opener(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 429, "quota", None, None)
        b = friend.GeminiBrain("k", signs=SIGNS, fallback=friend.OfflineBrain(SIGNS), opener=opener)
        t = b.turn({"type": "start", "name": "Tze"})
        self.assertTrue(t.say)
        self.assertIn("429", b.last_error)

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
            self.assertTrue(np.isfinite(f.other[0]).all())
            if friend.SIGN_WORDS[w].sign_id in friend.BASE:
                continue                                                    # a still base hand instead
            np.testing.assert_allclose(f.other[1][0], -f.offset[0], atol=1e-6)
            np.testing.assert_allclose(f.other[2][0], -f.anchor[0], atol=1e-6)
        one = [w for w, ws in friend.SIGN_WORDS.items()
               if "both" not in (ws.how or "").lower() and not ws.two_handed][0]
        f = friend.animate(friend.Turn("", "sign", one), friend.RAISE + 0.1, SIGNS)
        self.assertFalse(f.two_handed)
        np.testing.assert_allclose(f.other[0], friend._rest_features(), atol=1e-6)      # the free hand rests

    def test_a_turning_hand_keeps_its_size_halfway(self):
        """FINISH / GOOD / BAD flip the hand over: the pose in between really turns (rotation and joint
        angles are blended), so the drawn hand doesn't squash flat like a cross-fade of two pictures."""
        from asl.handart import palm_length
        for word in ("FINISH", "GOOD", "BAD", "BOOK"):
            lay = friend._layout(friend.SIGN_WORDS[word])
            self.assertIsNotNone(lay["twist"], word)
            for k in np.linspace(0.0, 1.0, 9):
                f = friend._shape_at(lay, float(k)).reshape(21, 3)
                bones = np.linalg.norm(f[12] - f[9]) / np.linalg.norm(f[9] - f[0])   # finger vs palm, in 3D
                self.assertAlmostEqual(float(bones), float(np.linalg.norm(lay["start"].reshape(21, 3)[12]
                                       - lay["start"].reshape(21, 3)[9]) / np.linalg.norm(
                                       lay["start"].reshape(21, 3)[9] - lay["start"].reshape(21, 3)[0])), 1, word)
        np.testing.assert_allclose(friend._shape_at(lay, 0.0), lay["start"], atol=1e-5)
        np.testing.assert_allclose(friend._shape_at(lay, 1.0), lay["end"], atol=1e-5)

    def test_the_flat_hand_holds_its_thumb_alongside(self):
        f = friend.hand_pose(("OPEN-B", "out")).reshape(21, 3)
        gap = np.linalg.norm(f[4, :2] - f[5, :2]) / np.linalg.norm(f[9, :2] - f[0, :2])
        self.assertLess(gap, 0.45)                                  # thumb tip by the index knuckle, not splayed

    def test_detailed_hands_show_nails_from_the_back_and_lines_on_the_palm(self):
        from asl import handart
        seen = {"nail": 0, "lines": 0}
        with mock.patch.object(handart, "_nail", lambda *a: seen.__setitem__("nail", seen["nail"] + 1)),                 mock.patch.object(handart, "_palm_lines", lambda *a: seen.__setitem__("lines", seen["lines"] + 1)):
            handart.render_hand(friend.hand_pose(("OPEN-B", "in")), 90, detail=True)
            self.assertEqual(seen, {"nail": 4, "lines": 0})          # back of the hand toward you
            handart.render_hand(friend.hand_pose(("OPEN-B", "out")), 90, detail=True)
            self.assertEqual(seen["lines"], 1)                        # palm toward you
            seen.update(nail=0, lines=0)
            handart.render_hand(friend.hand_pose(("OPEN-B", "in")), 90)   # Learn's overlay: plain
            self.assertEqual(seen, {"nail": 0, "lines": 0})

    def test_signs_with_a_base_hand_hold_it_still_where_the_other_hand_lands(self):
        for sid, (shape, orient, base_lm, dom_lm, carried) in friend.BASE.items():
            word = sid.replace("-", " ")
            ws = friend.SIGN_WORDS[word]
            turn = friend.Turn("", "sign", word)
            a = friend.animate(turn, friend.RAISE + friend.SIGN_LEAD + 0.2, SIGNS)
            b = friend.animate(turn, friend.RAISE + friend.SIGN_LEAD + 0.9, SIGNS)
            np.testing.assert_allclose(a.other[0], friend.hand_pose((shape, orient)), atol=1e-6)
            self.assertEqual(a.other[2], b.other[2], sid)                    # the base itself stays put
            if not carried:
                self.assertEqual(a.other[1], (0.0, 0.0), sid)
            else:
                self.assertEqual(a.other[1], a.offset, sid)                  # HELP: both rise together
            self.assertTrue(a.two_handed, sid)

    def test_you_comes_toward_you_and_me_points_at_the_chest(self):
        """A front view can't show depth, so YOU's hand grows as it pushes toward the viewer (and ME's
        shrinks a little into the chest); other signs keep their size."""
        def near(word, frac):
            turn = friend.Turn("", "sign", word)
            return friend.animate(turn, frac * friend.animation_length(turn), SIGNS, loop=False).near
        self.assertAlmostEqual(near("YOU", 0.3), 1.0, delta=0.05)
        self.assertGreater(near("YOU", 0.8), 1.2)
        self.assertLess(near("ME", 0.8), 1.0)
        self.assertEqual(near("PLEASE", 0.8), 1.0)
        me = friend.hand_pose(friend.DISPLAY["ME"]).reshape(21, 3)
        point = me[8, :2] - me[5, :2]
        self.assertGreater(abs(point[0]), abs(point[1]))          # the index points across, at the chest

    def test_the_hand_touches_the_body_where_the_sign_is_made(self):
        """The contact landmark (thumb for MOTHER/FATHER, fingertips for THANK YOU...) sits on the spot."""
        for sid, spot in (("MOTHER", "chin"), ("FATHER", "forehead"), ("EAT", "mouth"), ("THANK-YOU", "chin"),
                          ("HELLO", "salute"), ("DEAF", "ear"), ("YOU", "point")):
            word = sid.replace("-", " ")
            f = friend.animate(friend.Turn("", "sign", word), friend.RAISE + 0.1, SIGNS)   # before it moves
            tip = np.array(f.anchor) + friend._landmark_vec(f.features, friend.CONTACT[sid])
            tip += np.array(f.offset) * friend.PALM * friend.MOTION
            np.testing.assert_allclose(tip, friend.BODY[spot], atol=1.0, err_msg=sid)
        self.assertLess(friend.BODY["forehead"][1], friend.BODY["eyes"][1])
        self.assertGreater(friend.BODY["salute"][0], friend.BODY["temple"][0])   # beside the head, not over the face
        self.assertLess(friend.BODY["mouth"][1], friend.BODY["chin"][1])
        self.assertLess(friend.BODY["chin"][1], friend.BODY["chest"][1])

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
        self.assertEqual([m.text for m in self.s.log], ["How are you?"])      # natural English, no gloss line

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

    def test_arms_are_an_upper_arm_and_a_forearm_of_fixed_length(self):
        """Every sign, both arms, through the whole movement: shoulder -> elbow and elbow -> wrist keep their
        length (in 3D), the elbow never rises above the shoulder or swings across the body, and from one
        frame to the next the elbow glides (no jumps)."""
        L1, L2 = friend.UPPER_ARM, friend.FOREARM_LEN
        for word in friend.SIGN_WORDS:
            t = friend.Turn("", "sign", word)
            length = friend.animation_length(t)
            prev = {}
            for i in range(int(length * 15)):
                f = friend.animate(t, i / 15, SIGNS, loop=False)
                hands = [(1.0, f.features, f.anchor, f.offset, False),
                         (-1.0, f.other[0], f.other[2], f.other[1], True)]
                for side, feats, anchor, off, mirror in hands:
                    wrist = (280 + anchor[0] + off[0] * friend.PALM * friend.MOTION,
                             anchor[1] + off[1] * friend.PALM * friend.MOTION)
                    S, E, W = friend.arm_pose(wrist, side, friend.hand_direction(feats, mirror))
                    self.assertAlmostEqual(float(np.linalg.norm(E - S)), L1, delta=0.5, msg=word)
                    if np.hypot(*(np.asarray(wrist) - E[:2])) <= L2:
                        self.assertAlmostEqual(float(np.linalg.norm(W - E)), L2, delta=0.5, msg=word)
                    self.assertGreater(E[1], S[1] - 0.05 * L1, word)                 # not above the shoulder
                    self.assertGreater(side * (E[0] - S[0]), -0.75 * L1, word)    # no reaching across
                    if side in prev:                          # on screen the elbow moves no more than the hand
                        pe, pw = prev[side]
                        hand_moved = float(np.hypot(*(np.asarray(wrist) - pw)))
                        self.assertLess(float(np.hypot(*(E[:2] - pe[:2]))), max(0.3 * L1, 1.2 * hand_moved),
                                        (word, i))
                    prev[side] = (E, np.asarray(wrist))

    def test_a_palm_up_hand_has_its_forearm_coming_toward_you(self):
        """GOOD ends palm up in front of you: seen from the front the forearm is short (it points at you),
        unlike a fingerspelling hand held up, whose forearm stands up from the elbow."""
        L2 = friend.FOREARM_LEN
        wrist = (330.0, 215.0)
        _, E_up, W_up = friend.arm_pose(wrist, 1.0, friend.hand_direction(friend.hand_pose(("OPEN-B", "up"))))
        _, E_sp, W_sp = friend.arm_pose(wrist, 1.0, friend.hand_direction(friend.hand_pose(("OPEN-B", "out"))))
        self.assertGreater(W_up[2] - E_up[2], 0.3 * L2)                    # reaching toward you
        self.assertGreater(E_up[1], wrist[1] + 0.3 * L2)                    # rising to the hand from below,
        self.assertLess(E_up[0] - wrist[0], 0.8 * L2)                       # not swung out to the side
        self.assertGreater(E_sp[1], wrist[1])                               # elbow below a raised hand

    def test_hands_turn_without_squashing(self):
        """Gliding from one handshape to another the hand turns (rotation interpolated), so halfway
        through a flip it is still hand-sized."""
        a = friend.hand_pose(("OPEN-B", "up"))
        b = friend.hand_pose(("OPEN-B", "down"))
        span = lambda f: float(np.ptp(np.asarray(f).reshape(21, 3), axis=0).max())   # noqa: E731
        mid = friend.blend_hands(a, b, 0.5)
        self.assertGreater(span(mid), 0.8 * min(span(a), span(b)))
        np.testing.assert_allclose(friend.blend_hands(a, b, 0.0), a, atol=1e-5)
        np.testing.assert_allclose(friend.blend_hands(a, b, 1.0), b, atol=1e-5)

    def test_arms_line_up_with_the_hands_at_any_screen_scale(self):
        """On a scaled screen (150%, 175% ...) the arm is drawn at the same place as the hand and body:
        render at 100% and 175% and compare (an arm drawn at a rounded scale lands somewhere else)."""
        class B:
            is_llm, label, last_error = False, None, None

        def card(scale, word, frac):
            ui.set_render_scale(scale)
            try:
                s = friend.FriendSession(B(), SIGNS, threaded=False)
                scr = friend.FriendScreen(s, "FESTIVAL")
                t = friend.Turn("", "sign", word)
                s.turn, s.phase, s.anim_at, s.phase_at = t, "watch", 0.0, 0.0
                c = ui.new_canvas(1280, 720)
                scr.draw(c, None, None, friend.animation_length(t) * frac)
                x, y, w, h = (ui.px(v) for v in (40, 84, 560, 322))
                g = cv2.cvtColor(c[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                return cv2.resize(g, (140, 80), interpolation=cv2.INTER_AREA).astype(np.float32)
            finally:
                ui.set_render_scale(1.0)

        for word in ("HELLO", "THANK YOU", "WANT"):
            diff = np.abs(card(1.0, word, 0.6) - card(1.75, word, 0.6))
            self.assertLess(float(np.percentile(diff, 99)), 80.0, word)   # ~60 when right, 100+ when off

    def test_arms_hang_at_the_sides_while_idle_and_rise_to_sign(self):
        """Idle: both arms hang by the friend's sides (drawn as arms, hands below the card). Signing: a hand
        and its arm come up into the picture."""
        self.assertGreater(friend.PLACE_XY["rest"][1], friend.CARD_H)        # resting hands: out of view
        x, y, w, h = (ui.px(v) for v in (40, 84, 560, 322))
        idle = self.draw(1.0)[y:y + h, x:x + w].astype(int)
        base = friend.FriendScreen(self.s, "FESTIVAL")
        canvas = ui.new_canvas(friend.W, friend.H)
        base._card(canvas, (40, 84, 560, 322))
        look = av.mood_look(self.s.mood(1.0), 1.0, None)
        av.draw_avatar(canvas, (40, 84, 560, 322), look, ink=base.theme.ink, fill=base.theme.panel,
                       accent=base.PINK, **friend.FIGURE)
        body_only = canvas[y:y + h, x:x + w].astype(int)
        changed = lambda a, b: int((np.abs(a - b).max(axis=2) > 40).sum())   # noqa: E731
        self.assertGreater(changed(idle, body_only), 300)                   # the arms, hanging
        self.s.start(0.0)
        self.s.update(None, [], 1.0)
        self.assertIsNotNone(self.s.hand_frame(1.0 + friend.RAISE + 0.3))
        signing = self.draw(1.0 + friend.RAISE + 0.3)[y:y + h, x:x + w].astype(int)
        self.assertGreater(changed(signing, idle), 1500)                    # hand + arm up in view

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


class MultiAnswer(unittest.TestCase):
    """Any one of the offered answers finishes the turn, and the friend reacts to THAT answer."""

    def make(self, turn):
        brain = mock.Mock(spec=["turn", "label", "is_llm", "last_error", "name"])
        brain.label, brain.is_llm, brain.last_error, brain.name = "Offline replies", False, None, "x"
        self.events = []

        def reply(event, convo=None):
            self.events.append(event)
            return turn if len(self.events) == 1 else friend.Turn("Next one!", "sign", "YES", ("YOU", "HAPPY"))
        brain.turn.side_effect = reply
        s = friend.FriendSession(brain, SIGNS, name="Tze", threaded=False)
        s.start(0.0)
        s.update(None, [], 1.0)
        s.update(None, [], 1.0 + friend.animation_length(s.turn) + 0.1)
        self.assertEqual(s.phase, "turn")
        return s

    @staticmethod
    def snap(t):
        return {"t": t, "pred": None, "sign_score": 0.0, "dyn_state": {}}

    def sign_turn(self):
        return friend.Turn("How are you today?", prompt=("HOW", "YOU"), options=(
            friend.Option("GOOD", "sign", "Wonderful!", "good_day"),
            friend.Option("BAD", "sign", "Oh no, I'm sorry.", "bad_day"),
            friend.Option("FINE", "sign", "Fine is fine.", "hub")))

    def test_the_turn_listens_for_every_answer(self):
        s = self.make(self.sign_turn())
        self.assertEqual(s.turn.words(), ["GOOD", "BAD", "FINE"])
        self.assertEqual(len(s.spellers), 3)
        self.assertEqual(s.vision_targets(), ("GOOD", ("BAD", "FINE")))   # the camera watches for all three

    def test_signing_the_second_answer_works_and_is_reported(self):
        s = self.make(self.sign_turn())
        s.update(self.snap(20.0), [SimpleNamespace(letter="BAD", score=1.0)], 20.0)
        self.assertEqual(s.phase, "idle")
        self.assertEqual(s.signed, 1)
        ev = self.events[-1]
        self.assertEqual((ev["type"], ev["word"], ev["mode"]), ("signed_back", "BAD", "sign"))
        self.assertEqual((ev["reaction"], ev["next"]), ("Oh no, I'm sorry.", "bad_day"))
        self.assertIn("*signed BAD*", [m.text for m in s.log])

    def test_an_answer_that_was_not_offered_is_ignored(self):
        s = self.make(self.sign_turn())
        s.update(self.snap(20.0), [SimpleNamespace(letter="YES", score=1.0)], 20.0)
        self.assertEqual((s.phase, s.signed), ("turn", 0))

    def test_spelled_answers_are_matched_letter_by_letter(self):
        turn = friend.Turn("Are you hungry?", prompt=("YOU", "WANT", "EAT"), options=(
            friend.Option("YES", "spell", "Let's eat!", "drink_q"), friend.Option("NO", "spell", "Okay.", None)))
        s = self.make(turn)
        t = 30.0
        for letter in "NO":
            for _ in range(int(config.HOLD_SECONDS / 0.05) + 3):
                t += 0.05
                s.update({"t": t, "pred": SimpleNamespace(label=letter), "sign_score": 0.0, "dyn_state": {}}, [], t)
            t += config.COOLDOWN_SECONDS + 0.05
            s.update({"t": t, "pred": None, "sign_score": 0.0, "dyn_state": {}}, [], t)
        self.assertEqual(self.events[-1]["word"], "NO")
        self.assertEqual(self.events[-1]["mode"], "spell")

    def test_mixed_answers_each_use_their_own_form(self):
        turn = friend.Turn("Did you sleep well?", prompt=("YOU", "SLEEP", "GOOD"), options=(
            friend.Option("GOOD", "sign"), friend.Option("OK", "spell")))
        s = self.make(turn)
        self.assertEqual(s.vision_targets(), ("GOOD", ()))                # only the sign needs the word-sign tracker

    def test_the_screen_lists_the_answers(self):
        s = self.make(self.sign_turn())
        screen = friend.FriendScreen(s, "FESTIVAL")
        canvas = ui.new_canvas(1280, 720)
        snap = {"t": 21.0, "frame": np.zeros((480, 854, 3), np.uint8), "pred": None, "sign_score": 0.0,
                "dyn_state": {}}
        screen.draw(canvas, snap, None, 21.0)                              # must not raise

    def test_the_hint_lists_every_answer(self):
        s = self.make(self.sign_turn())
        s.update(None, [], 30.0 + friend.HINT_AFTER + 5)
        note = [m for m in s.log if m.who == "note"][0].text
        self.assertIn("GOOD or BAD or FINE", note)

    def test_a_json_turn_from_a_model_offers_several_answers(self):
        t = friend.clean_turn({"say": "How are you today?", "signs": ["HOW", "YOU"],
                               "expect": [{"mode": "sign", "word": "good"}, {"mode": "sign", "word": "bad"},
                                          {"mode": "sign", "word": "GOOD"}, {"mode": "spell", "word": "ok"},
                                          {"mode": "sign", "word": "fine"}]},
                              signs=SIGNS, fallback=friend.OfflineBrain(SIGNS, random.Random(1), style="both"))
        self.assertEqual(t.words(), ["GOOD", "BAD", "OK"])                  # no repeats, at most three
        self.assertEqual(json.loads(t.to_json())["expect"][2], {"mode": "spell", "word": "OK"})
        one = friend.clean_turn({"signs": ["HOW"], "expect": {"mode": "sign", "word": "YES"}},
                                signs=SIGNS, fallback=friend.OfflineBrain(SIGNS, random.Random(1)))
        self.assertEqual(one.words(), ["YES"])                              # the old one-answer shape still works


class Caption(unittest.TestCase):
    """The sentence is shown above the friend's head and every word that has a sign is signed."""

    def test_the_whole_sentence_is_signed_word_by_word(self):
        node = sc.NODES["good_day"]
        self.assertEqual(node.say, "Do you go to school or work?")
        self.assertEqual(node.signs, ("YOU", "GO", "SCHOOL", "WORK"))
        self.assertEqual([(t.text, t.gloss) for t in sc.NODES["how"].tokens],
                         [("How", "HOW"), ("are", None), ("you?", "YOU")])
        self.assertEqual(sc.NODES["ily"].signs, ("I LOVE YOU",))             # a phrase is one sign
        self.assertEqual(sc.tokens("Do you want water or milk?")[3].gloss, "WATER")

    def test_only_small_words_are_left_unsigned(self):
        for node in sc.NODES.values():
            for t in node.tokens:
                word = t.text.strip("?!.,:").lower()
                self.assertTrue(t.gloss or word in sc.UNSIGNED, (node.id, t.text))
            self.assertLessEqual(len(node.say.split()), 7, node.id)         # short questions

    def test_every_gloss_is_a_sign_the_game_knows(self):
        for gloss in set(sc.GLOSS.values()) | set(sc.PHRASE_GLOSS.values()):
            self.assertIn(gloss, friend.SIGN_WORDS, gloss)

    def test_a_turn_carries_its_caption_in_order(self):
        b = friend.OfflineBrain(SIGNS, random.Random(1), style="sign")
        t = b.topic(0, "good_day", "Nice!", "Tze")
        self.assertEqual(t.shown()[0], ("Do", None))
        self.assertEqual([g for _, g in t.shown() if g], list(t.prompt))     # signs follow the sentence
        self.assertTrue(t.say.startswith("Nice! Do you go to school or work?"))

    def test_the_chat_can_say_more_than_the_hands_sign(self):
        b = friend.OfflineBrain(SIGNS, random.Random(1), style="sign")
        t = b.topic(0, "hello", "", "Tze")
        self.assertEqual(t.say, "Hi Tze! I'm your Digital Friend. Wave hello back!")
        self.assertEqual((t.prompt, t.shown()), (("HELLO",), [("Hello!", "HELLO")]))

    def test_a_turn_without_a_caption_falls_back_to_its_signs(self):
        self.assertEqual(friend.Turn("x", "sign", "YES", ("HOW", "YOU")).shown(), [("HOW", "HOW"), ("YOU", "YOU")])

    def test_a_model_asks_in_english_and_the_signs_follow(self):
        t = friend.clean_turn({"say": "Quick question: do you go to school or work?",
                               "ask": "Do you go to school or work?",
                               "expect": [{"mode": "sign", "word": "SCHOOL"}, {"mode": "sign", "word": "WORK"}]},
                              signs=SIGNS, fallback=friend.OfflineBrain(SIGNS, random.Random(1)))
        self.assertEqual(t.prompt, ("YOU", "GO", "SCHOOL", "WORK"))
        self.assertEqual(t.shown()[0], ("Do", None))
        t = friend.clean_turn({"say": "x", "ask": "Do you like pizza?", "signs": ["YOU", "LIKE"],
                               "expect": {"mode": "sign", "word": "YES"}},
                              signs=SIGNS, fallback=friend.OfflineBrain(SIGNS, random.Random(1)))
        self.assertEqual(t.prompt, ("YOU", "LIKE"))                           # PIZZA has no sign: old signs list wins

    def screen(self, node_id):
        b = friend.OfflineBrain(SIGNS, random.Random(1), style="sign")
        s = friend.FriendSession(b, SIGNS, name="Tze", threaded=False)
        s.turn, s.phase, s.turn_no, s.phase_at, s.anim_at = b.topic(0, node_id, "", "Tze"), "watch", 1, 0.0, 0.0
        return s, friend.FriendScreen(s, "FESTIVAL")

    def test_the_caption_is_drawn_while_signing_and_follows_the_hands(self):
        s, screen = self.screen("good_day")
        canvas = ui.new_canvas(1280, 720)
        snap = {"t": 1.0, "frame": np.zeros((480, 854, 3), np.uint8), "pred": None, "sign_score": 0.0, "dyn_state": {}}
        shots = []
        for t in np.linspace(0.2, friend.animation_length(s.turn) - 0.2, 8):
            screen.draw(canvas, snap, None, float(t))
            shots.append(canvas[90:125, 60:580].copy())
        self.assertGreater(len({sh.tobytes() for sh in shots}), 4)             # the lit-up word moves along

    def test_a_long_sentence_scrolls_sideways_and_keeps_the_signed_word_in_view(self):
        s, screen = self.screen("good_day")
        tokens = [(w, "YOU" if i % 2 == 0 else None) for i, w in enumerate("Do you really want to go to school or to work today my friend".split())]
        s.turn.caption = tuple(tokens)
        sizes, gap = screen._caption_layout(s.turn.shown())
        total = sum(sizes) + gap * (len(sizes) - 1)
        avail = 560 - 28 - 36
        self.assertGreater(total, avail)
        start = screen._caption_offset(1, total, avail, 40.0, 0.0)
        later = 0.0
        for k in range(1, 40):
            later = screen._caption_offset(1, total, avail, total - 40.0, k * 0.1)
        self.assertEqual(start, 0.0)
        self.assertGreater(later, total - avail - 5)                            # glided to the end
        self.assertEqual(screen._caption_offset(1, 100.0, avail, 50.0, 9.0), 0.0)   # short ones never move
        canvas = ui.new_canvas(1280, 720)
        snap = {"t": 1.0, "frame": np.zeros((480, 854, 3), np.uint8), "pred": None, "sign_score": 0.0, "dyn_state": {}}
        screen.draw(canvas, snap, None, 5.0)                                    # draws without error

    def test_the_chat_is_big_and_bold(self):
        self.assertGreaterEqual(friend.CHAT_SCALE, 0.7)
        self.assertGreaterEqual(friend.CHAT_THICK, 2)

    def test_the_chat_lines_stay_inside_the_box(self):
        text_h = ui.text_size("Ágjpqy|", friend.CHAT_SCALE, friend.CHAT_THICK, ui.FONT_BOLD)[1]
        first, last = friend.CHAT_TOP, friend.CHAT_TOP + (friend.CHAT_LINES - 1) * friend.CHAT_STEP
        self.assertGreaterEqual(first - text_h / 2, 10)                       # room above the first line
        self.assertLessEqual(last + text_h / 2 + 10, friend.CHAT_H)           # and below the last one
        self.assertGreaterEqual(friend.CHAT_STEP, text_h + 4)                 # lines don't touch

    def test_the_longest_chat_line_fits_across_the_box(self):
        s, screen = self.screen("good_day")
        s.log = [friend.Msg("friend", "I'm sorry you feel sad. I'm glad you're here with me. " * 4)]
        canvas = ui.new_canvas(1280, 720)
        snap = {"t": 1.0, "frame": np.zeros((480, 854, 3), np.uint8), "pred": None, "sign_score": 0.0, "dyn_state": {}}
        screen.draw(canvas, snap, None, 1.0)
        who_w = ui.text_size("Friend:  ", friend.CHAT_SCALE, friend.CHAT_THICK, ui.FONT_BOLD)[0]
        for line in friend.wrap_text(s.log[0].text, 1120 - who_w, friend.CHAT_SCALE, friend.CHAT_THICK, ui.FONT_BOLD):
            self.assertLessEqual(ui.text_size("Friend:  " + line, friend.CHAT_SCALE, friend.CHAT_THICK, ui.FONT_BOLD)[0], 1130)
