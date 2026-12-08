"""The Digital Friend's spoken voice (asl/voice.py) and how the chat screen uses it.
No sound is played: the speech process is replaced by a fake pipe."""
from __future__ import annotations

import io
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import friend  # noqa: E402
from asl import db  # noqa: E402
from asl.voice import Voice, speakable  # noqa: E402

_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


class FakeProc:
    def __init__(self):
        self.stdin = io.BytesIO()

    def poll(self):
        return None

    def lines(self):
        return self.stdin.getvalue().decode("utf-8").splitlines()


def fake_voice() -> tuple[Voice, FakeProc]:
    v = Voice(start=False)
    v.proc = FakeProc()
    return v, v.proc


class Speakable(unittest.TestCase):
    def test_drops_stage_directions_and_markup(self):
        self.assertEqual(speakable("Hi Tze! *signs HELLO*  How are you?"), "Hi Tze! How are you?")
        self.assertEqual(speakable("`code` _x_ #tag <b>"), "code x tag b")
        self.assertEqual(speakable(None), "")
        self.assertEqual(len(speakable("a" * 1000)), 400)

    def test_the_script_asks_for_a_male_voice_first(self):
        v = Voice(start=False)
        self.assertLess(v.voices.index("Mark"), v.voices.index("David"))
        script = v.script()
        self.assertIn("'Mark', 'David'", script)
        self.assertIn("Gender -eq 'Male'", script)
        self.assertNotIn("__", script)                          # every placeholder filled in


class Speaking(unittest.TestCase):
    def test_say_sends_one_line_and_respects_off(self):
        v, proc = fake_voice()
        self.assertTrue(v.say("Hello there *waves*"))
        self.assertEqual(proc.lines(), ["SAY Hello there"])
        self.assertFalse(v.say("*only a direction*"))            # nothing left to read
        v.enabled = False
        self.assertFalse(v.say("quiet please"))
        v.stop()
        self.assertEqual(proc.lines(), ["SAY Hello there", "STOP"])

    def test_natural_voice_comes_back_after_a_quota_error(self):
        import urllib.error
        from asl import voice as voice_mod
        v, proc = fake_voice()
        v.use_cloud("k")
        self.assertTrue(v.natural)
        v.cloud_error, v.cloud_retry_at = "Gemini error 429", 100.0       # every voice model used up
        with mock.patch.object(voice_mod.time, "monotonic", return_value=50.0):
            self.assertFalse(v.natural)                                   # Windows voice for now
        with mock.patch.object(voice_mod.time, "monotonic", return_value=101.0):
            self.assertTrue(v.natural)                                    # ... then Gemini again
        v.cloud_retry_at = None                                           # a bad key: stays off
        with mock.patch.object(voice_mod.time, "monotonic", return_value=1e9):
            self.assertFalse(v.natural)

    def test_without_a_process_nothing_happens(self):
        v = Voice(start=False)
        self.assertFalse(v.say("hi"))
        v.stop()
        v.close()

    def test_session_reads_out_only_the_friends_chat_lines(self):
        session = friend.FriendSession(friend.OfflineBrain(rng=random.Random(2)), SIGNS, name="Tze",
                                       rng=random.Random(2), threaded=False)
        v, proc = fake_voice()
        session.voice = v
        session.say("friend", "Nice to meet you!")
        session.say("you", "HELLO", sign=True)
        session.say("friend", "HELLO", sign=True)                 # a signed word is shown, not spoken
        session.say("note", "Tip: hold still")
        self.assertEqual(proc.lines(), ["SAY Nice to meet you!"])

    def test_the_voice_button_turns_speech_on_and_off(self):
        session = friend.FriendSession(friend.OfflineBrain(rng=random.Random(2)), SIGNS, name="Tze",
                                       rng=random.Random(2), threaded=False)
        v, proc = fake_voice()
        session.voice = v
        screen = friend.FriendScreen(session, "FESTIVAL")
        with mock.patch.object(config, "FRIEND_VOICE", True), \
                mock.patch.object(config, "save_user_settings") as save:
            v.enabled = True
            screen._queue(("voice",))
            screen.run_pending(1.0)
            self.assertFalse(config.FRIEND_VOICE)
            self.assertFalse(v.enabled)
            self.assertEqual(screen.voice_btn.text, "Voice: off")
            self.assertIn("STOP", proc.lines())                    # cuts off the current line
            screen._queue(("voice",))
            screen.run_pending(2.0)
            self.assertTrue(v.enabled)
            self.assertEqual(screen.voice_btn.text, "Voice: on")
            self.assertEqual(save.call_count, 2)


if __name__ == "__main__":
    unittest.main()
