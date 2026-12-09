"""Gemini helpers (asl/gemini.py) and the chat screen's Brain button / Connect Gemini panel.
No network: every HTTP call goes to a fake opener."""
from __future__ import annotations

import base64
import json
import random
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from friend import chat as friend  # noqa: E402
from asl import db
from friend import gemini  # noqa: E402

config.FRIEND_BRAIN = "auto"
_conn = db.connect()
SIGNS = db.load_signs(_conn)
_conn.close()


class Resp:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Keys(unittest.TestCase):
    def test_cleaning_and_checking_what_was_pasted(self):
        self.assertEqual(gemini.clean_key('  "AIzaSyAbc_123-xyz"\n'), "AIzaSyAbc_123-xyz")
        self.assertEqual(gemini.clean_key("GEMINI_API_KEY=AIzaSyAbc"), "AIzaSyAbc")
        self.assertTrue(gemini.looks_like_key("AIzaSyD-abcdefghijklmnopqrstuvwxyz12"))
        self.assertFalse(gemini.looks_like_key("hello"))
        self.assertFalse(gemini.looks_like_key("https://aistudio.google.com/apikey?x=1"))
        self.assertEqual(gemini.masked("AIzaSyD-abcdefghijklmnop1234"), "AIza********1234")

    def test_key_from_env_or_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / ".gemini_api_key"
            with mock.patch.object(gemini, "KEY_FILE", path), mock.patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
                self.assertIsNone(gemini.find_key())
                gemini.save_key(" AIzaFromFile ")
                self.assertEqual(gemini.find_key(), "AIzaFromFile")
                with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "AIzaFromEnv"}):
                    self.assertEqual(gemini.find_key(), "AIzaFromEnv")
                gemini.forget_key()
                self.assertIsNone(gemini.find_key())

    def test_check_key(self):
        ok = gemini.check_key("k", opener=lambda req, timeout=None: Resp({"models": []}))
        self.assertEqual(ok, (True, "Key works"))

        def bad(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 400, "bad", None, None)
        self.assertEqual(gemini.check_key("k", opener=bad), (False, "Gemini error 400 (check your key)"))


class SlowModel(unittest.TestCase):
    def test_a_slow_model_is_skipped_for_the_backup(self):
        tried = []

        def opener(req, timeout=None):
            tried.append((req.full_url.split("/models/")[1].split(":")[0], timeout))
            if len(tried) == 1:
                raise TimeoutError("The read operation timed out")
            return Resp({"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]})

        self.assertEqual(gemini.chat("k", "sys", [{"role": "user", "content": "hi"}], opener=opener),
                         '{"ok": true}')
        self.assertEqual(tried[0], (gemini.CHAT_MODEL, gemini.MODEL_TIMEOUT))
        self.assertEqual(tried[1][0], gemini.BACKUP_MODELS[0])

    def test_offline_is_not_retried(self):
        def opener(req, timeout=None):
            raise urllib.error.URLError("getaddrinfo failed")

        with self.assertRaises(urllib.error.URLError):
            gemini.chat("k", "sys", [{"role": "user", "content": "hi"}], opener=opener)


class Speech(unittest.TestCase):
    def test_wav_and_raw_pcm_replies_become_wav(self):
        pcm = b"\x01\x00" * 100
        sent = {}

        def opener(req, timeout=None):
            sent["body"] = json.loads(req.data.decode())
            part = {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000",
                                   "data": base64.b64encode(pcm).decode()}}
            return Resp({"candidates": [{"content": {"parts": [part]}}]})

        wav = gemini.speech("k", "Hello!", voice="Puck", opener=opener)
        self.assertEqual(wav[:4], b"RIFF")
        self.assertTrue(wav.endswith(pcm))
        cfg = sent["body"]["generationConfig"]
        self.assertEqual(cfg["responseModalities"], ["AUDIO"])
        self.assertEqual(cfg["speechConfig"]["voiceConfig"]["voice"], "Puck")
        self.assertEqual(sent["body"]["contents"][0]["parts"][0]["text"], "Hello!")

    def test_falls_back_to_the_older_request_shape(self):
        calls = []

        def opener(req, timeout=None):
            body = json.loads(req.data.decode())
            calls.append(body)
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 400, "bad", None, None)
            wav = gemini._wav(b"\0\0" * 10)
            return Resp({"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav).decode()}}]}}]})

        self.assertEqual(gemini.speech("k", "Hi", opener=opener)[:4], b"RIFF")
        self.assertIn("prebuiltVoiceConfig", json.dumps(calls[1]))


class VoiceModels(unittest.TestCase):
    def setUp(self):
        gemini._tts_resting.clear()

    def tearDown(self):
        gemini._tts_resting.clear()

    def test_a_used_up_voice_model_hands_over_to_the_next(self):
        asked = []

        def opener(req, timeout=None):
            model = req.full_url.split("models/")[1].split(":")[0]
            asked.append(model)
            if model == gemini.TTS_MODEL:
                raise urllib.error.HTTPError(req.full_url, 429, "quota", None, None)
            wav = gemini._wav(b"\0\0" * 10)
            return Resp({"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav).decode()}}]}}]})

        with mock.patch.dict("os.environ", {"GEMINI_TTS_MODEL": ""}):
            self.assertEqual(gemini.speech("k", "Hi", opener=opener, now=0.0)[:4], b"RIFF")
            self.assertEqual(asked, [gemini.TTS_MODEL, gemini.TTS_BACKUPS[0]])
            asked.clear()
            gemini.speech("k", "Hi again", opener=opener, now=10.0)       # the used-up one rests
            self.assertEqual(asked, [gemini.TTS_BACKUPS[0]])
            asked.clear()
            gemini.speech("k", "Later", opener=opener, now=10.0 + gemini.TTS_REST[429])
            self.assertEqual(asked[0], gemini.TTS_MODEL)                  # ... then is tried again

    def test_a_bad_key_is_not_retried_on_other_models(self):
        asked = []

        def opener(req, timeout=None):
            asked.append(req.full_url)
            raise urllib.error.HTTPError(req.full_url, 403, "no", None, None)

        with self.assertRaises(urllib.error.HTTPError):
            gemini.speech("k", "Hi", opener=opener, now=0.0)
        self.assertEqual(len(asked), 1)


class BrainButton(unittest.TestCase):
    def setUp(self):
        self.session = friend.FriendSession(friend.OfflineBrain(SIGNS, random.Random(1)), SIGNS, name="Tze",
                                            rng=random.Random(1), threaded=False)
        self.screen = friend.FriendScreen(self.session, "FESTIVAL")
        self.tmp = tempfile.TemporaryDirectory()
        self.key_file = Path(self.tmp.name) / ".gemini_api_key"
        self.patches = [mock.patch.object(gemini, "KEY_FILE", self.key_file),
                        mock.patch.dict("os.environ", {"GEMINI_API_KEY": "", "FRIEND_PROVIDER": ""}),
                        mock.patch.object(config, "save_user_settings"),
                        mock.patch.object(config, "FRIEND_BRAIN", "auto")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_without_a_key_the_button_opens_the_connect_panel(self):
        self.assertEqual(self.screen.brain_btn.text, "Brain: Scripted")
        self.screen._queue(("brain",))
        self.screen.run_pending(1.0)
        self.assertIsNotNone(self.screen.key_panel)
        visible = {w.id for w in self.screen.ui.widgets if w.visible}
        self.assertEqual(visible, {"key_page", "key_paste", "key_cancel"})
        self.screen.paste_key("not a key")
        self.assertIn("No key", self.screen.key_panel["msg"])
        self.screen.handle_key(27)                                       # ESC closes the panel, not the chat
        self.assertIsNone(self.screen.key_panel)
        self.assertFalse(self.screen.quit)
        self.assertIn("chat", {w.id for w in self.screen.ui.widgets if w.visible})

    def test_a_good_key_is_checked_saved_and_switches_to_gemini(self):
        self.screen.open_key_panel()
        with mock.patch.object(gemini, "check_key", return_value=(True, "Key works")), \
                mock.patch.object(friend.threading, "Thread") as thread:
            thread.side_effect = lambda target, **kw: mock.Mock(start=target)
            self.screen.paste_key("AIzaSyD-abcdefghijklmnopqrstuvwxyz12")
        self.screen.poll_key()
        self.assertIsNone(self.screen.key_panel)
        self.assertEqual(self.key_file.read_text().strip(), "AIzaSyD-abcdefghijklmnopqrstuvwxyz12")
        self.assertIsInstance(self.session.brain, friend.GeminiBrain)
        self.assertEqual(config.FRIEND_BRAIN, "gemini")
        self.assertEqual(self.screen.brain_btn.text, "Brain: Gemini")
        self.screen.toggle_brain()                                       # and back to the script
        self.assertIsInstance(self.session.brain, friend.OfflineBrain)
        self.assertEqual(config.FRIEND_BRAIN, "scripted")

    def test_a_bad_key_is_not_saved(self):
        self.screen.open_key_panel()
        with mock.patch.object(gemini, "check_key", return_value=(False, "Gemini error 400 (check your key)")), \
                mock.patch.object(friend.threading, "Thread") as thread:
            thread.side_effect = lambda target, **kw: mock.Mock(start=target)
            self.screen.paste_key("AIzaSyD-abcdefghijklmnopqrstuvwxyz12")
        self.screen.poll_key()
        self.assertIn("didn't work", self.screen.key_panel["msg"])
        self.assertFalse(self.key_file.exists())
        self.assertIsInstance(self.session.brain, friend.OfflineBrain)

    def test_the_key_typed_is_never_put_in_the_chat(self):
        self.screen.open_key_panel()
        with mock.patch.object(gemini, "check_key", return_value=(True, "ok")), \
                mock.patch.object(friend.threading, "Thread") as thread:
            thread.side_effect = lambda target, **kw: mock.Mock(start=target)
            self.screen.paste_key("AIzaSyD-SECRETSECRETSECRETSECRET99")
        self.screen.poll_key()
        self.assertFalse(any("SECRET" in m.text for m in self.session.log))


if __name__ == "__main__":
    unittest.main()
