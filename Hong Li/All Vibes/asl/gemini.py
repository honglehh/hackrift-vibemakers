"""Google Gemini for the Digital Friend: the API key, a key check, and natural speech.

The key comes from (first found wins):
  1. the GEMINI_API_KEY environment variable,
  2. the one line in ``.gemini_api_key`` next to main.py (git-ignored; the chat
     screen's "Brain" button writes it for you when you paste a key).

Everything here uses plain HTTPS (urllib): nothing extra to install. Calls are
blocking, so callers run them on a background thread.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import struct
import sys
import urllib.error
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_FILE = ROOT / ".gemini_api_key"
KEY_PAGE = "https://aistudio.google.com/apikey"
API = "https://generativelanguage.googleapis.com/v1beta"
CHAT_MODEL = "gemini-flash-latest"          # alias that always points at the current Flash model
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Achird"                        # friendly male voice ("Charon", "Puck", "Orus" also work)
TTS_STYLE = "warm, friendly and relaxed, like chatting with a good friend"
TIMEOUT = 15.0


# ----------------------------------------------------------------------------- the key
def find_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            key = KEY_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            key = ""
    return key or None


def clean_key(text: str) -> str:
    """What the user pasted -> just the key (no spaces, quotes or 'GEMINI_API_KEY=')."""
    text = str(text or "").strip().strip("'\"")
    if "=" in text:
        text = text.split("=", 1)[1].strip().strip("'\"")
    return "".join(text.split())


def looks_like_key(text: str) -> bool:
    k = clean_key(text)
    return 20 <= len(k) <= 200 and all(c.isalnum() or c in "-_." for c in k)


def save_key(key: str, path: Path | None = None) -> None:
    (path or KEY_FILE).write_text(clean_key(key) + "\n", encoding="utf-8")


def forget_key(path: Path | None = None) -> None:
    try:
        (path or KEY_FILE).unlink()
    except OSError:
        pass


def masked(key: str) -> str:
    k = clean_key(key)
    return (k[:4] + "*" * 8 + k[-4:]) if len(k) > 10 else "*" * len(k)


# ----------------------------------------------------------------------------- HTTP
def _request(path: str, key: str, body: dict | None = None, opener=None, timeout=TIMEOUT) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{API}/{path}", data=data, method="GET" if body is None else "POST",
                                 headers={"x-goog-api-key": key, "content-type": "application/json"})
    with (opener or urllib.request.urlopen)(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def error_text(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        hint = {400: "check your key", 401: "check your key", 403: "key not allowed",
                429: "rate limit reached, try again in a minute", 503: "Google is busy, try again soon"}.get(exc.code, "")
        return f"Gemini error {exc.code}" + (f" ({hint})" if hint else "")
    if isinstance(exc, urllib.error.URLError):
        return "no internet connection"
    return f"{type(exc).__name__}: {exc}"[:80]


def check_key(key: str, opener=None) -> tuple[bool, str]:
    """Ask Google whether the key works (lists one model). -> (ok, message)."""
    try:
        _request("models?pageSize=1", clean_key(key), opener=opener, timeout=10)
        return True, "Key works"
    except Exception as exc:  # noqa: BLE001
        return False, error_text(exc)


BACKUP_MODELS = ("gemini-3.6-flash", "gemini-flash-lite-latest")   # tried when the main model is busy (503)
CHAT_TIMEOUT = 25.0                 # the last model tried may take this long
MODEL_TIMEOUT = 12.0                # a model slower than this is skipped for the next one


def _timed_out(exc) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, TimeoutError) or "timed out" in str(reason).lower()


def chat(key: str, system: str, messages: list, *, model=None, opener=None) -> str:
    """One chat turn. ``messages`` use roles user / assistant; returns the model's text.
    Thinking is switched off where the model allows it (a quick reply matters more here), and when the
    model is busy (HTTP 503) a backup model is tried."""
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages]
    first = model or os.environ.get("GEMINI_MODEL") or CHAT_MODEL
    models = [first] + [m for m in BACKUP_MODELS if m != first]
    last = None
    for i, name in enumerate(models):
        wait = CHAT_TIMEOUT if i == len(models) - 1 else MODEL_TIMEOUT
        for think in ({"thinkingBudget": 0}, None):
            config = {"responseMimeType": "application/json", "temperature": 0.9, "maxOutputTokens": 2048}
            if think:
                config["thinkingConfig"] = think
            body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                    "generationConfig": config}
            try:
                data = _request(f"models/{name}:generateContent", key, body, opener=opener, timeout=wait)
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code == 400 and think:
                    continue                      # this model won't switch thinking off: ask plainly
                if exc.code in (404, 429, 500, 503):
                    break                         # busy, rate-limited or unknown model: next model
                raise
            except (TimeoutError, OSError) as exc:  # too slow (or the connection dropped): next model
                last = exc
                if isinstance(exc, urllib.error.URLError) and not _timed_out(exc):
                    raise                         # offline / no DNS: another model won't help
                break
            parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raise last or ValueError("no model answered")


# ----------------------------------------------------------------------------- natural speech
def _wav(pcm: bytes, rate=24000) -> bytes:
    head = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    return head + pcm


# Each voice model has its own free quota (a few lines a minute, a few dozen a day), so when the main
# one is used up the next one speaks: the voice stays natural instead of dropping to the Windows voice.
TTS_BACKUPS = ("gemini-3.8-flash-lite-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts")
TTS_REST = {429: 300.0, 503: 30.0, 404: 86400.0, 500: 30.0}   # seconds a model is skipped after an error
_tts_resting: dict = {}                     # model -> time.monotonic() until which it is skipped


def tts_models() -> list:
    """Voice models to try, in order: GEMINI_TTS_MODEL (or TTS_MODEL), then the backups."""
    first = os.environ.get("GEMINI_TTS_MODEL") or TTS_MODEL
    return [first] + [m for m in TTS_BACKUPS if m != first]


def speech(key: str, text: str, *, voice=None, style=TTS_STYLE, model=None, opener=None, now=None) -> bytes:
    """``text`` spoken by a natural Gemini voice, as WAV bytes (24 kHz mono).

    With no ``model`` given, a model that is out of quota (429), busy, missing or too slow is skipped
    for a while (TTS_REST) and the next voice model in ``tts_models()`` speaks instead."""
    if model is not None:
        return _speech(key, text, voice=voice, style=style, model=model, opener=opener)
    now = time.monotonic() if now is None else now
    models = [m for m in tts_models() if _tts_resting.get(m, 0.0) <= now] or tts_models()[:1]
    last = None
    for m in models:
        try:
            wav = _speech(key, text, voice=voice, style=style, model=m, opener=opener)
            _tts_resting.pop(m, None)
            return wav
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise                             # the key itself: another model won't help
            last = exc
            _tts_resting[m] = now + TTS_REST.get(exc.code, 60.0)
        except (TimeoutError, OSError, ValueError) as exc:
            if isinstance(exc, urllib.error.URLError) and not _timed_out(exc):
                raise                             # offline
            last = exc
            _tts_resting[m] = now + 30.0
    raise last or ValueError("no voice model answered")


def _speech(key: str, text: str, *, voice=None, style=TTS_STYLE, model=None, opener=None) -> bytes:
    voice = voice or os.environ.get("GEMINI_VOICE") or TTS_VOICE
    part = {"text": text}
    if style:
        part["speech_metadata"] = {"style": style}
    body = {"contents": [{"role": "user", "parts": [part]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"voice": voice}}}}
    path = f"models/{model}:generateContent"
    try:
        data = _request(path, key, body, opener=opener, timeout=12)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        # older request shape (prebuilt voice, style in the text) for models that want it
        body["contents"][0]["parts"] = [{"text": f"Say in a {style} way: {text}" if style else text}]
        body["generationConfig"]["speechConfig"] = {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}
        data = _request(path, key, body, opener=opener, timeout=12)
    for p in (data.get("candidates") or [{}])[0].get("content", {}).get("parts", []):
        inline = p.get("inlineData") or p.get("inline_data")
        if inline and inline.get("data"):
            raw = base64.b64decode(inline["data"])
            mime = (inline.get("mimeType") or inline.get("mime_type") or "").lower()
            if raw[:4] == b"RIFF":
                return raw
            rate = 24000
            if "rate=" in mime:
                try:
                    rate = int(mime.split("rate=")[1].split(";")[0])
                except ValueError:
                    pass
            return _wav(raw, rate)
    raise ValueError("no audio in the reply")


# ----------------------------------------------------------------------------- clipboard
def clipboard_text() -> str:
    """Text on the Windows clipboard ("" if none / not Windows)."""
    if sys.platform != "win32":
        return ""
    CF_UNICODETEXT = 13
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.GetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


__all__ = ["find_key", "save_key", "forget_key", "clean_key", "looks_like_key", "masked", "check_key", "chat",
           "speech", "clipboard_text", "error_text", "KEY_FILE", "KEY_PAGE"]
