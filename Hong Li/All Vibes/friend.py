"""Sign Off - chat with your Digital Friend.

A short, friendly chat in sign language. A line-art friend (face, body, two floating hands) signs a
phrase to you - "HOW YOU" for "How are you?" - and you sign ONE simple word back on your camera
(GOOD), either as a whole word sign or fingerspelled letter by letter. The friend reacts, then asks
the next little question.

    python main.py --mode friend          (or Menu > "Chat with your Digital Friend")

Where the friend's words come from
  * The scripted friend (default): short, friendly exchanges, no network or key needed. It also
    answers what you type, using keywords.
  * Optionally Claude (Anthropic) when ANTHROPIC_API_KEY is set or ``.friend_api_key`` exists
    (git-ignored); FRIEND_PROVIDER=offline forces the scripted friend. If the network fails mid-chat
    the scripted friend takes over, so the mode always works.

Which answers: Settings > Words decides (Spell A-Z = you fingerspell, ASL signs = you sign the whole
word, Spell or sign = the friend chooses each time). Only words the game can recognise are used.

Pieces
  * ``OfflineBrain`` / ``LLMBrain`` (``ClaudeBrain``) decide what the friend says
    and signs (``Turn``); ``clean_turn`` makes any model answer playable.
  * ``animate``       the friend's hands at time t for a turn (phrases, two-handed signs).
  * ``friend_avatar``   the friend's moving face and body.
  * ``FriendSession``   the conversation + turn state machine (no drawing).
  * ``FriendScreen``    the OpenCV screen (ui_toolkit), ``run`` the main loop.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

import config
import friend_avatar as av
import friend_script as sc
import ui_toolkit as ui
from asl import db, gemini, startasl
from asl.handart import palm_length, render_hand
from asl.signguide import UNDO, FreeSign
from asl.voice import Voice
from asl.features import normalize_landmarks
from asl.handmodel import EXT, TOGETHER, HandPose, _abs, _thumb_target, build_landmarks
from asl.wordsigns import ORIENT, WORD_SIGNS, _axis_rot, display as sign_display, shape as sign_shape, spelling
from multiplayer_ui import Speller, draw_word, open_window

WINDOW = "Digital Friend"
W, H = 1280, 720
DICT_RECT = (640, 84, 600, 388)                # the dictionary panel (over the camera)
DICT_COLS = 6
FRIEND_NAME = "Friend"
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-haiku-5-5"            # fast + cheap: a chat turn should feel instant
KEY_FILE = config.ROOT / ".friend_api_key"
API_TIMEOUT = 15.0
THINK_MIN = 0.7                               # the friend never answers faster than this (feels natural)
CHAT_LINES, CHAT_STEP, CHAT_TOP, CHAT_H = 4, 34, 32, 160      # lines shown, line spacing, first line, box height
CHAT_SCALE, CHAT_THICK = 0.72, 2              # the chat box at the bottom: big and bold so it's easy to read
HINT_AFTER = 22.0                             # seconds stuck before the friend offers help
FREE_LETTER_HOLD = 0.7                        # free signing: hold a letter this long to add it
FREE_SEND_AFTER = 2.0                         # free signing: hands down this long sends what you signed
FREE_MAX = 24                                 # free signing: most items in one message
FREE_SPELLING = 1.5                           # free signing: this soon after a letter you're still spelling
                                              # (small word signs are ignored, so letter changes aren't words)
FREE_WORD_GAP = 2.5                           # free signing: a pause this long between letters starts a new word

# ----------------------------------------------------------------------------- vocabulary
SIGN_WORDS = {ws.word: ws for ws in WORD_SIGNS}          # "THANK YOU" -> WordSign
DICT_WORDS = sorted(SIGN_WORDS)                           # the dictionary, A to Z
FALLBACK_SPELL = ["CAT", "DOG", "SUN", "HAT", "CUP", "BIG", "BAD", "SAD", "YES", "NO", "ME", "YOU",
                  "GO", "EAT", "BOY", "HOW", "WHO", "WHY", "BOOK", "FISH", "GOOD", "HOME", "LOVE",
                  "HELP", "MORE", "NAME", "PLAY", "STOP", "WANT", "WATER", "HAPPY", "MILK"]

def allowed_modes(style: str | None = None) -> tuple:
    """Settings > Words: spell -> fingerspell only; sign -> word signs only; both -> either."""
    style = style or config.WORD_STYLE
    return {"spell": ("spell",), "sign": ("sign",)}.get(style, ("spell", "sign"))


def usable_sign_words(signs: dict | None) -> list:
    """Word signs the game can recognise (they exist in the database), easiest first."""
    words = [w for w, ws in SIGN_WORDS.items() if signs is None or ws.sign_id in signs]
    return sorted(words, key=lambda w: (SIGN_WORDS[w].difficulty, w))


def good_spelling(word) -> bool:
    """Simple to fingerspell: 2-5 letters, A-Z only, no J / Z (those need a drawn motion)."""
    return bool(isinstance(word, str) and re.fullmatch(r"[A-Z]{2,5}", word)
                and "J" not in word and "Z" not in word)


def spell_words(conn=None) -> list:
    """Short everyday words from the database (falls back to a built-in list)."""
    words = []
    try:
        own = conn is None
        conn = conn or db.connect()
        try:
            rows = conn.execute("SELECT prompt_text FROM prompts WHERE prompt_type = 'word' "
                                "AND difficulty <= 2").fetchall()
        finally:
            if own:
                conn.close()
        words = [r[0] for r in rows if good_spelling(r[0])]
    except Exception:  # noqa: BLE001 - no database yet: use the built-in words
        pass
    return sorted(set(words or FALLBACK_SPELL), key=lambda w: (len(w), w))


# ----------------------------------------------------------------------------- one friend beat
@dataclass(frozen=True)
class Option:
    """One answer you may give (signed whole, or fingerspelled), with the friend's reaction to it."""
    word: str
    mode: str = "sign"               # "sign" | "spell"
    say: str = ""                    # what the friend says when you pick this one
    next: str | None = None          # which script node follows (None = a fresh topic)

    def steps(self) -> list:
        """What you must sign for this answer, in order (letters, or the one word-sign id)."""
        if self.mode == "spell":
            return spelling(self.word)
        if self.mode == "sign" and self.word in SIGN_WORDS:
            return [SIGN_WORDS[self.word].sign_id]
        return []


@dataclass
class Turn:
    """What the friend does in one beat: say something, sign a short phrase (up to 5 signs), and wait
    for you to answer with ANY of ``options`` (each signed whole or fingerspelled). ``mode`` / ``word``
    are the first option, which is also what a one-answer turn expects."""
    say: str = ""
    mode: str | None = None          # how you answer: "spell" | "sign" | None (chat only)
    word: str | None = None          # the first answer: "GOOD" / "THANK YOU"
    prompt: tuple = ()               # whole-word signs the friend signs to you ("HOW", "YOU"); empty = it
    #                                  just signs ``word`` itself (echo practice)
    options: tuple = ()              # every answer you may give (the first is mode/word)
    caption: tuple = ()              # the sentence shown above its head: ((word as shown, sign made or None), ...)

    def __post_init__(self):
        self.prompt = tuple(self.prompt or ())
        self.caption = tuple((str(t), g) for t, g in (self.caption or ()))
        opts = tuple(self.options or ())
        if self.mode and self.word and not any(o.word == self.word and o.mode == self.mode for o in opts):
            opts = (Option(self.word, self.mode),) + opts
        if opts and not (self.mode and self.word):
            self.mode, self.word = opts[0].mode, opts[0].word
        self.options = opts

    @property
    def signs(self) -> bool:
        return bool(self.options)

    def shown(self) -> list:
        """The sentence shown above the friend's head: [(word, sign or None), ...]. Words that have a sign
        are signed in this order; small words ("are", "to") are shown but not signed."""
        if self.caption:
            return list(self.caption)
        return [(w, w) for w in self.prompt]

    def phrase(self) -> list:
        """What the friend's hands do, in order: [(mode, word), ...]."""
        if not self.signs:
            return []
        if self.prompt:
            return [("sign" if w in SIGN_WORDS else "spell", w) for w in self.prompt]
        return [(self.mode, self.word)]

    def steps(self) -> list:
        """What the player must sign back for the first answer (letters, or the word-sign id)."""
        return self.options[0].steps() if self.options else []

    def words(self) -> list:
        """Every answer you may give, as plain words: ["GOOD", "BAD"]."""
        return [o.word for o in self.options]

    def to_json(self) -> str:
        return json.dumps({"say": self.say, "signs": list(self.prompt),
                           "expect": [{"mode": o.mode, "word": o.word} for o in self.options] or None})


class OfflineBrain:
    """Scripted friend: no network, no key. It walks the branching script in ``friend_script``, so
    every answer leads somewhere of its own, and it always returns a valid, recognisable turn."""
    name = "offline"
    label = "Offline replies"
    is_llm = False
    last_error = None

    def __init__(self, signs=None, rng=None, spell=None, style=None):
        self.signs = signs
        self.rng = rng or random.Random()
        self.spell = spell if spell is not None else spell_words()
        self.style = style                 # None = follow config.WORD_STYLE live
        self.last = None
        self.current: sc.Node | None = None
        self.seen: list = []               # ids of the last few topics (so they don't repeat)

    # -- one word to sign back (also the fallback for a confused model)
    def pick(self, count=0, want=None) -> Turn:
        """A word to sign. ``want`` is a word the player mentioned (used when possible)."""
        modes = allowed_modes(self.style)
        signs = usable_sign_words(self.signs)
        if want and "sign" in modes and want in signs:
            return self._remember(Turn(mode="sign", word=want))
        if want and "spell" in modes and good_spelling(want):
            return self._remember(Turn(mode="spell", word=want))
        hard = 1 if count < 3 else 2           # start with the easiest words
        mode = self.rng.choice(modes)
        if mode == "sign":
            pool = [w for w in signs if SIGN_WORDS[w].difficulty <= hard] or signs
        else:
            pool = [w for w in self.spell if len(w) <= (3 if count < 3 else 5)] or self.spell
        pool = [w for w in pool if w != self.last] or pool
        return self._remember(Turn(mode=mode, word=self.rng.choice(pool)))

    def _remember(self, turn: Turn) -> Turn:
        self.last = turn.word
        return turn

    # -- the branching script
    def _options(self, node, mode, usable) -> list:
        out = []
        for rep in node.replies:
            if mode == "sign" and rep.word in usable:
                out.append(Option(rep.word, "sign", rep.say, rep.next))
            elif mode == "spell" and good_spelling(rep.word):
                out.append(Option(rep.word, "spell", rep.say, rep.next))
        return out

    def _plan(self, node):
        """(mode, options) to ask this node with, or None when the game can't play it (a sign it
        can't recognise, or no answer that fits Settings > Words)."""
        usable = set(usable_sign_words(self.signs))
        if not all(w in usable for w in node.signs):
            return None
        modes = list(allowed_modes(self.style))
        self.rng.shuffle(modes)
        plans = [(m, self._options(node, m, usable)) for m in modes]
        plans = [p for p in plans if p[1]]
        if not plans:
            return None
        mode, opts = ([p for p in plans if len(p[1]) >= 2] or plans)[0]      # prefer a real choice
        if len(opts) > sc.MAX_CHOICES:
            keep = sorted(self.rng.sample(range(len(opts)), sc.MAX_CHOICES))
            opts = [opts[i] for i in keep]
        return mode, opts

    def _ask(self, node, lead, name) -> Turn | None:
        plan = self._plan(node)
        if plan is None:
            return None
        _, opts = plan
        self.current = node
        self.seen = (self.seen + [node.id])[-8:]
        self.last = opts[0].word
        say = " ".join(p for p in (lead, node.chat.replace("{name}", name)) if p)
        return Turn(say=say, mode=opts[0].mode, word=opts[0].word, prompt=node.signs, options=tuple(opts),
                    caption=tuple((t.text, t.gloss) for t in node.tokens))

    def topic(self, count=0, node_id=None, lead="", name="there", bridge=True) -> Turn:
        """The next question: the script node you were sent to if it can be played, otherwise a fresh
        topic that hasn't come up lately. ``lead`` = the friend's reaction to what you just did."""
        tried = []
        if node_id in sc.NODES:
            tried.append((sc.NODES[node_id], lead))
        pool = [sc.NODES[i] for i in sc.STARTERS if sc.NODES[i] is not self.current]
        fresh = [n for n in pool if n.id not in self.seen] or pool
        self.rng.shuffle(fresh)
        gap = f"{lead} {self.rng.choice(sc.BRIDGES)}" if (lead and bridge) else lead
        tried += [(n, gap) for n in fresh]
        tried += [(n, gap) for n in sc.NODES.values()]
        for node, say in tried:
            turn = self._ask(node, say, name)
            if turn is not None:
                return turn
        return self.pick(count)

    def _typed(self, low: str, name: str):
        """What to say about a message you typed, and the node it leads to."""
        for keys, text, nxt in sc.TYPED:
            if any(re.search(rf"\b{re.escape(k)}" + ("" if len(k) >= 4 else r"\b"), low) for k in keys):
                return text.replace("{name}", name), nxt
        return "Thanks for telling me that!", None

    def turn(self, event: dict, convo=None) -> Turn:
        kind = event.get("type")
        count = int(event.get("count", 0))
        name = event.get("name", "there")
        if kind == "start":
            self.seen, self.current = [], None
            return self.topic(count, "hello", name=name)
        if kind == "signed_back":
            lead = (event.get("reaction") or self.rng.choice(sc.PRAISE)).replace("{name}", name)
            streak = int(event.get("streak", 0))
            if streak and streak % 5 == 0:
                lead += f" That's {streak} in a row, you're on fire!"
            return self.topic(count, event.get("next"), lead, name)
        if kind == "skipped":
            return self.topic(count, None, self.rng.choice(sc.RETRY), name, bridge=False)
        lead, nxt = self._typed(str(event.get("text", "")).strip().lower(), name)
        return self.topic(count, nxt, lead, name)


def _option(mode, word, modes, usable):
    """A playable Option for a (mode, word) the model asked for, or None."""
    mode = str(mode or "").lower()
    word = re.sub(r"\s+", " ", str(word or "")).strip().upper().replace("-", " ")
    if mode == "sign" and "sign" in modes and word in usable:
        return Option(word, "sign")
    if mode == "spell" and "spell" in modes and good_spelling(word):
        return Option(word, "spell")
    if mode == "sign" and "spell" in modes and good_spelling(word):          # no such sign: spell it
        return Option(word, "spell")
    return None


def clean_turn(raw, *, signs=None, fallback: OfflineBrain | None = None, count=0) -> Turn:
    """Turn model output into a Turn the game can play: invalid or disallowed words are swapped
    for a safe one, so a confused answer never breaks the game. Accepts the dialogue shape
    {"say", "signs": [...], "expect": [{"mode", "word"}, ...]} (one answer may be a plain object)
    and the older {"say", "sign": {...}}."""
    fallback = fallback or OfflineBrain(signs)
    say = ""
    expect = None
    words = None
    ask = ""
    if isinstance(raw, dict):
        say = re.sub(r"\s+", " ", str(raw.get("say") or "")).strip()[:300]
        expect = raw.get("expect") if "expect" in raw else raw.get("sign")
        words = raw.get("signs")
        ask = re.sub(r"\s+", " ", str(raw.get("ask") or "")).strip()[:120]
    modes = allowed_modes(fallback.style)
    usable = usable_sign_words(signs)
    prompt, caption = (), ()
    toks = sc.tokens(ask) if ask else ()
    if toks and all(t.gloss in usable for t in toks if t.gloss) and any(t.gloss for t in toks):
        prompt = tuple(t.gloss for t in toks if t.gloss)[:sc.MAX_SIGNS]    # sign the question word by word
        caption = tuple((t.text, t.gloss) for t in toks)
    elif isinstance(words, (list, tuple)):
        cleaned = [re.sub(r"\s+", " ", str(w)).strip().upper().replace("-", " ") for w in words]
        prompt = tuple(w for w in cleaned if w in usable)[:sc.MAX_SIGNS]
    if expect is None:
        return Turn(say, None, None)                         # chat only
    items = expect if isinstance(expect, (list, tuple)) else [expect]
    options = []
    for item in items:
        if isinstance(item, dict):
            opt = _option(item.get("mode"), item.get("word"), modes, usable)
            if opt is not None and all(o.word != opt.word for o in options):
                options.append(opt)
    if options:
        options = options[:sc.MAX_CHOICES]
        return Turn(say, options[0].mode, options[0].word, prompt, tuple(options), caption)
    return fallback.topic(count)                             # asked for something we can't play


# ----------------------------------------------------------------------------- the language models
def find_api_key() -> str | None:
    """Anthropic (Claude) key: ANTHROPIC_API_KEY, or the one line in ``.friend_api_key``."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        try:
            key = KEY_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            key = ""
    return key or None


class LLMBrain:
    """The friend's voice from a language model. Subclasses only say how to ask (``ask``). Any failure
    falls back to the offline friend for that turn (``last_error`` says why, the screen shows it).

    To plug in another AI, subclass this, set ``name`` / ``label`` and implement
    ``ask(convo) -> str`` (return the model's raw text); see ClaudeBrain below for a ~10 line example."""
    name = "llm"
    label = "AI"
    is_llm = True

    def __init__(self, api_key, *, model=None, signs=None, fallback: OfflineBrain | None = None,
                 friend_name=FRIEND_NAME, opener=None):
        self.api_key = api_key
        self.model = model
        self.signs = signs
        self.fallback = fallback or OfflineBrain(signs)
        self.friend_name = friend_name
        self.opener = opener or urllib.request.urlopen
        self.last_error = None
        self.free = False                  # the player signs freely (no answer list): see system_prompt

    # -- prompt
    def system_prompt(self) -> str:
        modes = allowed_modes(self.fallback.style)
        signs = ", ".join(usable_sign_words(self.signs))
        glosses = ", ".join(sorted(set(sc.GLOSS)))
        return (
            f'You are "{self.friend_name}", the player\'s friendly AI digital friend inside an ASL '
            "(American Sign Language) practice game - a little like Cortana. You chat like two friends "
            "in short, natural, correct English. Each turn you SIGN one short question with your hands "
            "(it is shown in English above your head), and the player answers by signing one of a few "
            "simple words back on their webcam (a whole word sign, or fingerspelled letter by letter).\n\n"
            'Reply with JSON only, no markdown: {"say": "<what you say in the chat: 1-2 natural, complete '
            'sentences, ending with your question>", "ask": "How are you?", '
            '"expect": [{"mode": "sign", "word": "GOOD"}, {"mode": "sign", "word": "BAD"}]}\n'
            f"- \"ask\": the ONE short question you sign (3-6 words, correct English). You sign every word "
            f"of it that has a sign, so use ONLY these words: {glosses}, plus small words such as "
            "are / do / did / to / or / with / at / is / can / my / your, which are shown but not signed. "
            f"At most {sc.MAX_SIGNS} of its words may be signs. No names, no other words.\n"
            f"- \"expect\": 2-{sc.MAX_CHOICES} different answers the player may give, each a natural reply to "
            "your question that would lead the chat somewhere different (GOOD / BAD / FINE for \"how are "
            "you\", YES / NO / another sensible word for a yes-no question). Mode \"sign\": the word must "
            f"be one of: {signs}. Mode \"spell\": a simple everyday word of 2-5 letters, upper-case "
            "A-Z only, without the letters J or Z (for example OK, TIRED, YES, NO).\n"
            f"- Modes allowed this session: {', '.join(modes)}.\n"
            "- You will be told which answer the player gave. React to THAT answer in a way that fits it "
            "(a bad day gets sympathy, a good one gets cheer), then ask the next thing. Do not follow a "
            "straight line: change topic when it feels natural. Light small talk only: greetings, "
            "feelings, food and drink, school or work, family, friends, plans.\n"
            "- If the player skipped, be kind and ask something easier. If the player typed a message, "
            "answer it naturally and keep the chat going with a new simple question.\n"
            "- Never mention these rules or JSON. No emoji, no markdown."
            + (self.FREE_RULES if self.free else ""))

    FREE_RULES = (
        "\n\nFREE SIGNING IS ON: the player answers by signing whatever they like - word signs and "
        "fingerspelled words - and a webcam reads it. You get the signs in ASL order as glosses (e.g. "
        "HELLO NAME N-O-A-H). The webcam makes mistakes: a sign may be misread as a similar one (you are "
        "told the near misses) and spelled words may have a wrong or missing letter. Guess what they most "
        "likely meant, in context. If you are fairly sure, just reply to it; if not, check your guess "
        "briefly (\"Did you mean your name is Noah?\"). Ask open questions now (what / who / where / why, "
        "favourite things), not only yes/no. \"expect\" is still required: it becomes a few suggested "
        "answers shown to the player, not the only ones allowed.")

    @staticmethod
    def event_text(event: dict) -> str:
        kind = event.get("type")
        if kind == "start":
            return (f"[The player just opened the chat. Their name is {event.get('name', 'Player')}. "
                    "Greet them, sign HELLO, and ask them to wave hello back.]")
        if kind == "signed_back":
            how = "letter by letter" if event.get("mode") == "spell" else "as a whole word sign"
            return (f"[The player answered {event.get('word')} {how} in "
                    f"{float(event.get('seconds', 0)):.0f}s. Streak: {event.get('streak', 0)}, "
                    f"answers so far: {event.get('count', 0)}.]")
        if kind == "signed_free":
            alts = event.get("alts") or {}
            near = "; ".join(f"{w} might have been {' or '.join(a)}" for w, a in alts.items() if a)
            return (f"[The player signed freely: {event.get('glosses', '')}."
                    + (f" Possible misreads: {near}." if near else "")
                    + " Guess what they meant and answer it (check your guess if unsure).]")
        if kind == "skipped":
            return f"[The player skipped your question (they were to answer {event.get('word')}).]"
        return f"Player says: {str(event.get('text', '')).strip()}"

    @staticmethod
    def messages(convo: list) -> list:
        """Chat messages: starts with a user turn, roles alternate (merge neighbours), last 14."""
        out: list = []
        for m in convo[-14:]:
            if out and out[-1]["role"] == m["role"]:
                out[-1]["content"] += "\n" + m["content"]
            else:
                out.append({"role": m["role"], "content": m["content"]})
        while out and out[0]["role"] != "user":
            out.pop(0)
        return out

    # -- call (override this)
    def ask(self, convo: list) -> str:
        raise NotImplementedError

    @staticmethod
    def parse(text: str):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("no JSON in the reply")
        return json.loads(m.group(0))

    def http_error(self, exc: urllib.error.HTTPError) -> str:
        return f"API error {exc.code}" + (" (check your key)" if exc.code in (400, 401, 403) else "")

    def turn(self, event: dict, convo=None) -> Turn:
        count = int(event.get("count", 0))
        try:
            raw = self.parse(self.ask(list(convo or [{"role": "user", "content": self.event_text(event)}])))
            self.last_error = None
            return clean_turn(raw, signs=self.signs, fallback=self.fallback, count=count)
        except urllib.error.HTTPError as exc:
            self.last_error = self.http_error(exc)
        except Exception as exc:  # noqa: BLE001 - offline, bad JSON, timeout ... never break the game
            self.last_error = f"{type(exc).__name__}: {exc}"[:80]
        return self.fallback.turn(event, convo)


class ClaudeBrain(LLMBrain):
    """Anthropic's Claude (Messages API)."""
    name = "claude"
    label = "Claude"

    def __init__(self, api_key, **kw):
        super().__init__(api_key, **kw)
        self.model = self.model or os.environ.get("FRIEND_MODEL") or DEFAULT_MODEL

    def http_error(self, exc):
        return f"API error {exc.code}" + (" (check your key)" if exc.code in (401, 403) else "")

    def ask(self, convo: list) -> str:
        body = json.dumps({"model": self.model, "max_tokens": 300, "system": self.system_prompt(),
                           "messages": self.messages(convo)}).encode()
        req = urllib.request.Request(API_URL, data=body, method="POST", headers={
            "content-type": "application/json", "x-api-key": self.api_key,
            "anthropic-version": API_VERSION})
        with self.opener(req, timeout=API_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class GeminiBrain(LLMBrain):
    """Google's Gemini (generateContent, JSON replies). Key: see asl/gemini.py."""
    name = "gemini"
    label = "Gemini"

    def http_error(self, exc):
        return gemini.error_text(exc)

    def ask(self, convo: list) -> str:
        return gemini.chat(self.api_key, self.system_prompt(), self.messages(convo), model=self.model,
                           opener=self.opener)


BRAINS = ("scripted", "gemini")                   # what the chat screen's Brain button switches between


def make_brain(name="Player", signs=None, kind=None):
    """Pick the friend's brain. ``kind``: "scripted" (the built-in chat), "gemini" (needs a Gemini key),
    or "auto"/None: the saved choice (config.FRIEND_BRAIN); "auto" there means Claude if an Anthropic key
    exists, else scripted. FRIEND_PROVIDER=offline forces the scripted friend."""
    offline = OfflineBrain(signs)
    if (os.environ.get("FRIEND_PROVIDER") or "auto").strip().lower() == "offline":
        return offline
    kind = (kind or getattr(config, "FRIEND_BRAIN", "auto") or "auto").lower()
    if kind == "gemini":
        key = gemini.find_key()
        return GeminiBrain(key, signs=signs, fallback=offline) if key else offline
    if kind == "scripted":
        return offline
    key = find_api_key()
    return ClaudeBrain(key, signs=signs, fallback=offline) if key else offline


# ----------------------------------------------------------------------------- the friend's hands
PALM = 62.0                       # logical px from wrist to the middle knuckle (life size for the figure)
MOTION = 1.3                      # sign paths are drawn a little bigger than life so they read clearly
FIGURE = dict(scale=0.8, top=16.0)          # how big / where the friend is drawn in its card
BODY = av.body_points(**FIGURE)              # (x from the card's centre, y from its top), logical px
# Where each kind of sign is made (the spot the hand touches or is held at), same units as BODY.
PLACE_XY = {"forehead": BODY["forehead"], "face": BODY["spell"], "chin": BODY["chin"],
            "chest": BODY["chest"], "space": BODY["space"], "rest": BODY["rest"]}
# Finer spots for signs whose description names a body part (overrides the coarse place).
SPOT = {"HELLO": "temple", "KNOW": "temple", "UNDERSTAND": "temple", "FATHER": "forehead", "WHY": "forehead",
        "EAT": "mouth", "WHO": "mouth", "HOME": "mouth_side", "DRINK": "chin", "DEAF": "ear",
        "SLEEP": "eyes", "SAD": "eye", "LOVE": "cross", "MORE": "pair", "FRIEND": "pair", "BOOK": "pair",
        "HOW": "pair", "FAMILY": "pair", "WANT": "front", "PLAY": "front", "WHAT": "front"}
# Which landmark touches the spot (MediaPipe numbering: 4 thumb tip, 8 index tip, 12 middle tip,
# 9 palm centre). Signs not listed hold the palm centre at the spot.
CONTACT = {"MOTHER": 4, "FATHER": 4, "FINE": 4, "THANK-YOU": 12, "GOOD": 12, "BAD": 12, "KNOW": 12,
           "WHY": 12, "EAT": 8, "HOME": 8, "HELLO": 8, "WATER": 8, "WHO": 8, "DEAF": 8, "ME": 8, "DRINK": 4,
           "UNDERSTAND": 5, "MORE": 12, "FRIEND": 8, "BOOK": 20, "HOW": 6}
# Two-handed signs where the other hand is a still base, not a mirror image:
# sign_id -> (base shape, base orientation, base landmark touched, signing-hand landmark that touches
# it (None = its lowest point), whether the base rides along with the signing hand).
BASE = {"HELP": ("OPEN-B", "up", 9, None, True), "SCHOOL": ("OPEN-B", "up", 9, None, False),
        "STOP": ("OPEN-B", "up", 9, None, False), "AGAIN": ("OPEN-B", "up", 9, None, False),
        "WORK": ("S", "down", 0, None, False), "NAME": ("H", "across", 7, None, False),
        "WHEN": ("1", "out", 8, 8, False)}
# How the signing hand is shown when the stored start shape reads badly from the front.
DISPLAY = {"STOP": ("OPEN-B", "across"), "WHEN": ("1", "across")}
# Signs whose hand turns as it moves, as a signer really makes them: (start, end) shapes.
TURNS = {"GO": (("1", "in"), ("1", "forward")),       # index fingers up, then arc forward to point away
         "COME": (("1", "forward"), ("1", "in"))}    # index fingers pointing out, then beckon back up
FLIP_Y = {"SCHOOL", "WORK", "NAME", "WHEN"}   # taps that come down onto the base (lift, then land)
BASE_DROP = {"WHEN": 30.0}                    # a base hand held lower (its raised finger is tall)
PATH_SCALE = {"STOP": 0.6, "THANK-YOU": 0.55, "PLEASE": 0.7, "SORRY": 0.7, "HAPPY": 0.8, "WHEN": 0.7}                    # paths drawn smaller so the hand stays clear of the face
ARM_W, ARM_ELBOW_W = 0.46, 0.62               # forearm width at the wrist / at the elbow, in palms
WRIST_MIN, WRIST_MAX = 0.3, 0.56              # the forearm's wrist end matches the drawn wrist, within these
FLAT_FOLLOW, FLAT_SHORT = 0.4, 0.7          # a sideways hand: how much its forearm follows it / how long
FOREARM, FOREARM_FOLLOW = 1.8, 0.55           # forearm length (palms); how much it follows the hand's line
ELBOW_BELOW_SHOULDER, ELBOW_REACH = 1.3, 1.9  # the elbow stays this far below / at most this far beside the shoulder
ELBOW_OUT, ELBOW_FOLLOW = 0.25, 0.4           # the elbow sits just outside the shoulder, drifting a little toward the hand
FOREARM_MAX, ELBOW_HIGHEST = 2.3, -0.1        # longest forearm (palms); a raised hand lifts the elbow up to here
ELBOW_LIFT_OUT = 0.9                          # ... and swings it out to the side (palms, at shoulder height)
SHOULDER_IN, SHOULDER_UP = 14.0, -4.0         # the arm grows out of the body just inside the shoulder point


@dataclass
class HandFrame:
    features: np.ndarray          # 63 normalised floats (the signing hand)
    offset: tuple                 # wrist offset in hand-lengths (x right, y down)
    letter: str                   # "J"/"Z" while signing those (draws the motion arrow), else ""
    step: int                     # which letter of a fingerspelled word is being shown
    total: float                  # seconds for one pass of the whole phrase
    item: int = 0                 # which word of the phrase is being signed
    place: str = "space"          # where the sign is made: forehead / face / chin / chest / space / rest
    anchor: tuple = PLACE_XY["space"]            # wrist rest point for ``place`` (see PLACE_XY)
    two_handed: bool = False      # the free hand copies the sign (mirrored)
    other: tuple | None = None    # the free hand: (features, offset, anchor) - always set by animate()
    moving: bool = False          # the hand is travelling along its sign path right now
    trail: tuple = ()             # recent palm positions (newest first) for the motion trail


# ---- timing (seconds). Slow and distinct on purpose; change TEMPO to speed everything up/down.
TEMPO = 1.0
LETTER_SECONDS = 1.7 / TEMPO     # time per fingerspelled letter
LETTER_MORPH = 0.6 / TEMPO       # glide from one letter shape to the next
SIGN_LEAD = 0.5 / TEMPO          # show the starting handshape before moving
SIGN_TAIL = 0.8 / TEMPO          # hold the finished handshape
RAISE = 1.2 / TEMPO              # lift the hand from rest (below the card) to the first sign
MOVE = 0.7 / TEMPO               # glide from one word to the next
LOWER = 1.0 / TEMPO              # settle back to rest after the phrase
LOOP_REST = LOWER + 0.7 / TEMPO  # a breather before the phrase repeats
WORD_GAP = MOVE                  # (kept for older callers) pause between two words


def _smooth(k: float) -> float:
    """Smootherstep: eases in and out with no jerk."""
    k = min(1.0, max(0.0, k))
    return k * k * k * (k * (k * 6 - 15) + 10)


def _lerp(a, b, k):
    return a + (b - a) * k


def _pose(sign_id: str, signs: dict) -> np.ndarray:
    return np.asarray(signs[sign_id].canonical_landmarks, dtype=np.float32)


def _sign_travel(ws) -> float:
    """Seconds spent moving along the sign's path (longer, wigglier paths get more time)."""
    return min(3.4, max(1.8, 0.7 * len(ws.path))) / TEMPO


def _spline(path: np.ndarray, u: float) -> np.ndarray:
    """Position at u in 0..1 along the path: a smooth Catmull-Rom curve (no sharp corners)."""
    n = len(path)
    if n == 1:
        return path[0]
    x = min(max(u, 0.0), 1.0) * (n - 1)
    i = min(int(x), n - 2)
    t = x - i
    p0, p1, p2, p3 = path[max(i - 1, 0)], path[i], path[i + 1], path[min(i + 2, n - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def item_length(mode: str, word: str) -> float:
    """Seconds to sign one word (a whole-word sign, or fingerspelled)."""
    if mode == "spell":
        return len(spelling(word or "")) * LETTER_SECONDS + 0.8 / TEMPO
    ws = SIGN_WORDS.get(word or "")
    return 0.0 if ws is None else SIGN_LEAD + _sign_travel(ws) + SIGN_TAIL


def animation_length(turn: Turn) -> float:
    """Seconds for the friend to sign its whole phrase once (the 'watch me' phase)."""
    items = turn.phrase()
    if not items:
        return 0.0
    return RAISE + sum(item_length(m, w) for m, w in items) + MOVE * (len(items) - 1)


# ---- the friend's handshapes. Built from the same hand model as the recogniser's templates, but drawn
# the way a signer really holds them (the templates are untouched, so recognition doesn't change).
FRIEND_SHAPES = {
    # a flat hand: fingers together, thumb lying alongside the index (not splayed out like a 5)
    "OPEN-B": HandPose((EXT,) * 4, TOGETHER, _abs(-0.53, -0.95, -0.04)),
}
TWIST_STEPS = 24                  # a hand that turns / changes shape mid-sign: poses precomputed per sign


def _friend_shape(name: str) -> HandPose:
    return FRIEND_SHAPES.get(name) or sign_shape(name)


def _orient_matrix(orient: str) -> np.ndarray:
    R = np.eye(3)
    for axis, deg in ORIENT[orient]:
        R = _axis_rot(axis, deg) @ R
    return R


def hand_pose(spec, spec_to=None, k: float = 0.0) -> np.ndarray:
    """Features (63) of the hand in ``spec`` = (shape, orientation), or part way (``k`` 0..1) to
    ``spec_to``. The in-between hand really turns (the rotation is interpolated) and its joints bend
    (angles, not points, are blended), so a hand that flips over (GOOD, FINISH, BAD) keeps its size
    instead of squashing flat halfway like a cross-fade of the two pictures would."""
    a = _friend_shape(spec[0])
    Ra = _orient_matrix(spec[1])
    if spec_to is None or k <= 0.0:
        pose, R = a, Ra
    else:
        b = _friend_shape(spec_to[0])
        Rb = _orient_matrix(spec_to[1])
        fingers = tuple(tuple(float(x) for x in np.asarray(fa, float) + (np.asarray(fb, float) - fa) * k)
                        for fa, fb in zip(a.fingers, b.fingers))
        abd = tuple(float(x) for x in np.asarray(a.abduction, float) + (np.asarray(b.abduction, float)
                                                                         - a.abduction) * k)
        ta, tb = _thumb_target(a), _thumb_target(b)
        pose = HandPose(fingers, abd, _abs(*(ta + (tb - ta) * k)))
        rvec, _ = cv2.Rodrigues(np.asarray(Rb @ Ra.T, np.float64))
        R = cv2.Rodrigues(rvec * k)[0] @ Ra
    pts = build_landmarks(HandPose(pose.fingers, pose.abduction, pose.thumb, (0.0, 0.0, 0.0))) @ np.asarray(R).T
    pts[:, 2] *= 0.6
    return normalize_landmarks(pts, "Right")


def _rest_features() -> np.ndarray:
    return hand_pose(("OPEN-B", "out"))


def _rest_frame() -> HandFrame:
    f = _rest_features()
    return HandFrame(f, (0.0, 0.0), "", 0, 0.0, 0, "rest", PLACE_XY["rest"],
                     other=(f, (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1])))


def _free_rest() -> tuple:
    """The unused hand: hanging down by the friend's side, below the card."""
    return (_rest_features(), (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1]))


def _landmark_vec(features, idx, mirror=False) -> np.ndarray:
    """Wrist -> landmark ``idx`` (or the lowest point when idx is None) in logical px, as drawn."""
    f = np.asarray(features, dtype=np.float32).reshape(21, 3)
    v = (f[:, :2] - f[0, :2]) * (PALM / max(palm_length(f), 1e-6))
    if mirror:
        v[:, 0] = -v[:, 0]
    return v[int(np.argmax(v[:, 1]))] if idx is None else v[idx]


def _spot(sign_id: str, place: str) -> tuple:
    return BODY[SPOT[sign_id]] if sign_id in SPOT else PLACE_XY.get(place, PLACE_XY["space"])


def sign_layout(ws) -> dict:
    """Where the hands go for one word sign: the point that touches the body (``spot``) and which landmark
    touches it, the shapes and path as shown, and the other hand (mirror image, still base, or at rest).
    The touching landmark - not the wrist - follows the path, so a hand that turns over (GOOD, BAD) or
    closes (SLEEP) stays where the sign is made."""
    a_spec = DISPLAY.get(ws.sign_id, ws.start)
    b_spec = ws.end or a_spec
    if ws.sign_id in TURNS:                                # the hand turns as it moves (shown, not matched)
        a_spec, b_spec = TURNS[ws.sign_id]
    start, end = hand_pose(a_spec), hand_pose(b_spec)
    twist = None
    if tuple(b_spec) != tuple(a_spec):                     # the hand turns or changes shape on the way
        twist = np.stack([hand_pose(a_spec, b_spec, i / TWIST_STEPS) for i in range(TWIST_STEPS + 1)])
    path = np.asarray(ws.path, dtype=np.float32).copy()
    if ws.sign_id in FLIP_Y:
        path[:, 1] = -path[:, 1]
    path *= PATH_SCALE.get(ws.sign_id, 1.0)
    reach = PALM * MOTION
    two = ws.two_handed or "both" in (ws.how or "").lower()
    out = {"start": start, "end": end, "twist": twist, "path": path, "two": two, "base": None}
    if ws.sign_id in BASE:
        shape, orient, base_lm, dom_lm, carried = BASE[ws.sign_id]
        bf = hand_pose((shape, orient))
        bx, by = BODY["base"]
        by += BASE_DROP.get(ws.sign_id, 0.0)
        b_anchor = np.array([bx, by]) - _landmark_vec(bf, 9, mirror=True)
        touch_point = b_anchor + _landmark_vec(bf, base_lm, mirror=True)
        at_end = ws.sign_id in ("STOP", "AGAIN")              # chops / flips land on the base at the end
        k = len(path) - 1 if at_end else 0
        feats = end if at_end else start
        if dom_lm is None:                                     # the signing hand's lowest point lands
            v = (feats.reshape(21, 3)[:, 1] - feats.reshape(21, 3)[0, 1])
            dom_lm = int(np.argmax(v))
        spot = touch_point - path[k] * reach - (0.0, 2.0)
        out.update(spot=(float(spot[0]), float(spot[1])), contact=dom_lm,
                   base=(bf, (float(b_anchor[0]), float(b_anchor[1])), carried))
        _fit_in_card(out, ws)
        return out
    out.update(spot=_spot(ws.sign_id, ws.place), contact=CONTACT.get(ws.sign_id, 9))
    if ws.place not in ("forehead", "face", "chin"):
        _fit_in_card(out, ws)
    return out


CARD_W, CARD_H = 560, 322                          # the friend's card (logical px)


def _fit_in_card(lay: dict, ws) -> None:
    """Raise / pull in a sign made in front of the body so that every hand it shows stays wholly in the
    picture (no hand half out of frame at the bottom or sides)."""
    reach = PALM * MOTION
    pad = 0.28 * PALM
    lo_y, hi_y = 34.0 + pad, CARD_H - 8.0 - pad
    xs, ys = [], []
    path = lay["path"]
    for u in np.linspace(0.0, 1.0, 13):
        feats = _shape_at(lay, _smooth(u))
        pos = _spline(path, _smooth(u)) * reach
        v = _landmark_vec(feats, lay["contact"])
        pts = [np.array(lay["spot"]) + pos + (_landmark_vec(feats, i) - v) for i in range(21)]
        if lay["two"] and lay["base"] is None:         # the mirror image
            pts += [np.array([-p[0], p[1]]) for p in pts]
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    if lay["base"] is not None:
        bf, (bx, by), carried = lay["base"]
        for i in range(21):
            q = np.array([bx, by]) + _landmark_vec(bf, i, mirror=True)
            xs.append(q[0])
            ys.append(q[1] + (max(0.0, float(path[:, 1].max())) * reach if carried else 0.0))
    dy = min(0.0, hi_y - max(ys))
    if min(ys) + dy < lo_y:
        dy = lo_y - min(ys)
    half = CARD_W / 2 - 10 - pad
    dx = min(0.0, half - max(xs)) + max(0.0, -half - min(xs))
    if dx or dy:
        lay["spot"] = (lay["spot"][0] + dx, lay["spot"][1] + dy)
        if lay["base"] is not None:
            bf, (bx, by), carried = lay["base"]
            lay["base"] = (bf, (bx + dx, by + dy), carried)
        lay["shift"] = (dx, dy)


def _shape_at(lay: dict, k: float) -> np.ndarray:
    """The sign's hand ``k`` (0..1) of the way from its start shape to its end shape."""
    twist = lay.get("twist")
    if twist is None:
        return lay["start"]
    x = min(max(k, 0.0), 1.0) * TWIST_STEPS
    i = min(int(x), TWIST_STEPS - 1)
    return _lerp(twist[i], twist[i + 1], x - i)


_LAYOUTS: dict = {}


def _layout(ws) -> dict:
    if ws.sign_id not in _LAYOUTS:
        _LAYOUTS[ws.sign_id] = sign_layout(ws)
    return _LAYOUTS[ws.sign_id]


def _item_frame(mode: str, word: str, t: float, signs: dict) -> HandFrame:
    if mode == "spell":
        steps = spelling(word)
        i = min(len(steps) - 1, int(t / LETTER_SECONDS))
        cur = _pose(steps[i], signs)
        prev = _pose(steps[i - 1], signs) if i > 0 else cur
        k = _smooth((t - i * LETTER_SECONDS) / LETTER_MORPH)
        feats = _lerp(prev, cur, k)
        sx, sy = PLACE_XY["face"]
        v = _landmark_vec(cur, 9)
        return HandFrame(feats, (0.0, 0.0), steps[i] if steps[i] in ("J", "Z") else "", i, 0.0, 0, "face",
                         (float(sx - v[0]), float(sy - v[1])), False, _free_rest())
    ws = SIGN_WORDS[word]
    lay = _layout(ws)
    travel = _sign_travel(ws)
    raw = (t - SIGN_LEAD) / travel
    u = _smooth(raw)                                          # ease in/out of the whole motion
    pos = _spline(lay["path"], u)
    feats = _shape_at(lay, _smooth(raw))
    place = ws.place if ws.place in PLACE_XY else "space"
    v = _landmark_vec(feats, lay["contact"])
    ax, ay = float(lay["spot"][0] - v[0]), float(lay["spot"][1] - v[1])
    off = (float(pos[0]), float(pos[1]))
    if lay["base"] is not None:
        bf, (bx, by), carried = lay["base"]
        other = (bf, off if carried else (0.0, 0.0), (bx, by))
    elif lay["two"]:
        other = (feats, (-off[0], off[1]), (-ax, ay))
    else:
        other = _free_rest()
    return HandFrame(feats, off, "", 0, 0.0, 0, place, (ax, ay), lay["two"], other, moving=0.0 < raw < 1.0)


def _blend(a: HandFrame, b: HandFrame, k: float, item: int) -> HandFrame:
    """Glide from frame ``a`` to frame ``b`` (k in 0..1, eased)."""
    k = _smooth(k)
    oa, ob = a.other, b.other
    other = (_lerp(oa[0], ob[0], k), (_lerp(oa[1][0], ob[1][0], k), _lerp(oa[1][1], ob[1][1], k)),
             (_lerp(oa[2][0], ob[2][0], k), _lerp(oa[2][1], ob[2][1], k)))
    return HandFrame(_lerp(a.features, b.features, k),
                     (_lerp(a.offset[0], b.offset[0], k), _lerp(a.offset[1], b.offset[1], k)), "", 0, 0.0, item,
                     b.place if k > 0.5 else a.place,
                     (_lerp(a.anchor[0], b.anchor[0], k), _lerp(a.anchor[1], b.anchor[1], k)),
                     a.two_handed or b.two_handed, other)


def _state(items: list, t: float, signs: dict) -> HandFrame:
    """The hands ``t`` seconds into one pass (no looping, no trail)."""
    n = len(items)

    def edge(idx, end):
        m, w = items[idx]
        return _item_frame(m, w, item_length(m, w) if end else 0.0, signs)

    if t < RAISE:
        return _blend(_rest_frame(), edge(0, False), t / RAISE, 0)
    acc = RAISE
    for idx, (mode, word) in enumerate(items):
        length = item_length(mode, word)
        if t < acc + length:
            frame = _item_frame(mode, word, t - acc, signs)
            frame.item = idx
            return frame
        acc += length
        if idx < n - 1:
            if t < acc + MOVE:
                k = (t - acc) / MOVE
                return _blend(edge(idx, True), edge(idx + 1, False), k, idx if k < 0.5 else idx + 1)
            acc += MOVE
    last = edge(n - 1, True)
    last.item = n - 1
    return last


TRAIL_POINTS, TRAIL_STEP = 10, 0.07


def arm_joints(wrist, side: float, palm: float = PALM, card_w: float = 560.0, bob: float = 0.0,
               along=None) -> tuple:
    """(shoulder, elbow) for an arm reaching ``wrist`` (card px), posed like a signer's.

    The forearm carries on from the hand (``along``: the hand's knuckles-to-wrist direction), bending
    down toward the ground, so the wrist stays fairly straight - a palm-up hand held out in front has
    its forearm coming in from below, not hanging at a right angle. The elbow then stays low (below
    the shoulder) and close to the body's side. ``side``: +1 the signing (viewer's right) arm, -1 the other."""
    sx, sy = BODY["shoulder"]
    shoulder = np.array([card_w / 2 + side * (sx - SHOULDER_IN), sy - SHOULDER_UP + bob], np.float32)
    wr = np.asarray(wrist, np.float32)
    down = np.array([side * 0.2, 1.0], np.float32)
    down /= float(np.hypot(*down))
    length, longest = FOREARM, FOREARM_MAX
    if along is None:
        d = down
    else:
        a = np.asarray(along, np.float32)
        a = a / max(float(np.hypot(*a)), 1e-6)
        if a[1] < -0.2:                       # the hand points down (wrist above it): the arm still hangs
            a = np.array([a[0], 0.0], np.float32)
        # a hand held flat (fingers sideways) has its forearm pointing at the viewer: seen from the
        # front it is short and drops to the elbow, rather than jutting out sideways
        upright = float(np.clip(a[1], 0.0, 1.0))
        follow = FOREARM_FOLLOW * (FLAT_FOLLOW + (1 - FLAT_FOLLOW) * upright)
        d = follow * a + (1 - follow) * down
        d /= max(float(np.hypot(*d)), 1e-6)
        length *= FLAT_SHORT + (1 - FLAT_SHORT) * upright
        longest *= FLAT_SHORT + (1 - FLAT_SHORT) * upright
    elbow = wr + d * length * palm
    # the elbow stays by the body's side: the forearm, not the upper arm, crosses to the chin / chest
    side_x = shoulder[0] + side * ELBOW_OUT * palm
    elbow[0] = side_x + ELBOW_FOLLOW * (elbow[0] - side_x)
    elbow[1] = max(elbow[1], shoulder[1] + ELBOW_BELOW_SHOULDER * palm)
    reach = ELBOW_REACH * palm                # never far out from (or across) the body
    elbow[0] = float(np.clip(elbow[0], shoulder[0] - reach, shoulder[0] + reach))
    v = elbow - wr                            # a forearm no longer than a forearm: a raised hand lifts
    n = float(np.hypot(*v))                   # the elbow too (FATHER at the forehead)
    if n > longest * palm:
        elbow = wr + v / n * longest * palm
        elbow[1] = max(elbow[1], shoulder[1] + ELBOW_HIGHEST * palm)
        usual = shoulder[1] + ELBOW_BELOW_SHOULDER * palm
        lift = (usual - elbow[1]) / max(usual - shoulder[1], 1e-3)   # 0 = hanging .. 1 = shoulder height
        elbow[0] += side * ELBOW_LIFT_OUT * palm * float(np.clip(lift, 0.0, 1.2))   # a raised elbow swings out
    return shoulder, elbow.astype(np.float32)


def _palm_xy(f: HandFrame) -> tuple:
    """Where the palm is (logical px from the card's centre-x / top): used for the motion trail."""
    v = _landmark_vec(f.features, 9)
    return (f.anchor[0] + f.offset[0] * PALM * MOTION + v[0], f.anchor[1] + f.offset[1] * PALM * MOTION + v[1])


def animate(turn: Turn, t: float, signs: dict, loop=True) -> HandFrame | None:
    """The friend's hands ``t`` seconds into signing its phrase: lift from rest, sign each word, glide to
    the next, settle back to rest, breathe, repeat."""
    items = turn.phrase()
    total = animation_length(turn)
    if not items or total <= 0:
        return None
    t = (t % (total + LOOP_REST)) if loop else min(t, total)
    if t > total:                                             # settling back to rest between repeats
        last = _state(items, total, signs)
        frame = _blend(last, _rest_frame(), (t - total) / LOWER, len(items) - 1)
        frame.total = total
        return frame
    frame = _state(items, t, signs)
    frame.total = total
    if frame.moving:                                          # the path the palm just travelled
        pts = [_palm_xy(frame)]
        for k in range(1, TRAIL_POINTS):
            earlier = _state(items, max(0.0, t - k * TRAIL_STEP), signs)
            if not earlier.moving or earlier.item != frame.item:
                break
            pts.append(_palm_xy(earlier))
        frame.trail = tuple(pts)
    return frame


def blit_rgba(canvas: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite an RGBA sprite (rgb in the canvas's channel order) onto canvas in place."""
    h, w = sprite.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4].astype(np.float32) / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (dst * (1 - a) + sub[..., :3].astype(np.float32) * a).astype(np.uint8)


# ----------------------------------------------------------------------------- the conversation
@dataclass
class Msg:
    who: str                       # "friend" | "you" | "note"
    text: str
    sign: bool = False             # a "*signs HELLO*" line


class FriendSession:
    """Conversation + turn state machine. No drawing and no camera: feed it ``update(snap, events,
    now)`` every frame. Phases: idle (waiting for the friend) -> watch (the friend signs) -> turn
    (you sign it back) -> idle again with the friend's reaction."""

    def __init__(self, brain, signs: dict, name="Player", rng=None, threaded=True):
        self.brain, self.signs, self.name = brain, signs, name
        self.rng = rng or random.Random()
        self.picker = OfflineBrain(signs, self.rng)      # for when the model only chats
        self.threaded = threaded
        self.log: list[Msg] = []
        self.convo: list[dict] = []
        self.turn: Turn | None = None
        self.phase = "idle"
        self.phase_at = self.turn_at = self.anim_at = 0.0
        self.turn_no = 0
        self.spellers: list = []                         # [(Option, Speller)], one per answer you may give
        self._idle = Speller(signs)
        self.signed = 0
        self.streak = 0
        self.best = 0
        self.hinted = False
        self.thinking = False
        self.happy_until = 0.0
        self._lock = threading.Lock()
        self._result = None
        self._queued: dict | None = None
        self._ready_at = 0.0
        self.voice = None                                # asl.voice.Voice: reads the friend's lines aloud
        self.free = False                                # free signing (chat AI only): sign anything, AI guesses
        self.transcript: list[dict] = []                 # free signing: {"kind": sign|spell, "text", "alts"}
        self._letter = None                              # free signing: (letter, since) being held
        self._letter_done = None                         # the letter just added (re-arms when the hand changes)
        self._hand_gone = None                           # when your hand left the camera
        self._letter_at = -1e9                           # when the last letter was added

    # -- chat log
    def say(self, who, text, sign=False):
        self.log.append(Msg(who, text, sign))
        del self.log[:-80]
        if who == "friend" and not sign and self.voice is not None:
            self.voice.say(text)

    @property
    def brain_label(self) -> str:
        label = getattr(self.brain, "label", None)
        if label is None or not getattr(self.brain, "is_llm", False):
            return "Offline replies"
        return label + (" (offline right now)" if self.brain.last_error else "")

    def mood(self, now: float) -> str:
        """Which face the friend pulls: happy after a right answer, thinking, talking (signing), listening."""
        if now < self.happy_until:
            return "happy"
        if self.thinking or self.turn is None:
            return "think"
        return {"watch": "talk", "turn": "listen"}.get(self.phase, "idle")

    @property
    def error(self):
        return getattr(self.brain, "last_error", None)

    # -- events -> the brain
    def start(self, now):
        self.request({"type": "start", "name": self.name}, now)

    def request(self, event: dict, now: float):
        event = dict(event, name=self.name, count=self.signed, streak=self.streak)
        if self.thinking:
            self._queued = event                          # answer the latest thing after this one
            return
        self.thinking = True
        self._ready_at = now + THINK_MIN
        if getattr(self.brain, "is_llm", False):
            self.brain.free = self.free
        self.convo.append({"role": "user", "content": ClaudeBrain.event_text(event)})
        convo = [dict(m) for m in self.convo]
        if self.threaded:
            threading.Thread(target=self._work, args=(event, convo), daemon=True,
                             name="friend-brain").start()
        else:
            self._work(event, convo)

    def _work(self, event, convo):
        try:
            turn = self.brain.turn(event, convo)
        except Exception as exc:  # noqa: BLE001 - a brain bug must not freeze the game
            self.brain.last_error = f"{type(exc).__name__}: {exc}"[:80]
            turn = self.picker.turn(event)
        with self._lock:
            self._result = turn

    def submit_text(self, text: str, now: float):
        text = (text or "").strip()[:200]
        if text:
            self.say("you", text)
            self.request({"type": "chat", "text": text}, now)

    def skip(self, now: float):
        if self.turn is None or self.phase == "idle":
            return
        self.transcript = []
        word = self.turn.word
        self.say("you", f"*skipped ({' / '.join(self.turn.words())})*", sign=True)
        self.streak = 0
        mode = self.turn.mode
        self._end_turn()
        self.request({"type": "skipped", "word": word, "mode": mode}, now)

    def replay(self, now: float):
        if self.turn is not None and self.turn.signs:
            self.phase, self.phase_at, self.anim_at = "watch", now, now

    def _end_turn(self):
        self.turn, self.phase = None, "idle"
        self.spellers = []

    # -- the answers you may give: one speller each, whichever you finish first wins
    def _lead(self):
        """(Option, Speller) furthest along, or None. Ties go to the first answer."""
        best = None
        for opt, sp in self.spellers:
            if best is None or (sp.step, sp.hold) > (best[1].step, best[1].hold):
                best = (opt, sp)
        return best

    @property
    def speller(self) -> Speller:
        lead = self._lead()
        return lead[1] if lead else self._idle

    def vision_targets(self):
        """(primary, extras): the word-sign ids the camera thread should watch for right now."""
        if self.phase != "turn" or self.listening_free():
            return None, ()
        ids = []
        for _, sp in self.spellers:
            t = sp.target
            if t and len(t) > 1 and t not in ids:
                ids.append(t)
        lead = self.target()
        primary = lead if lead in ids else (ids[0] if ids else None)
        return primary, tuple(i for i in ids if i != primary)

    # -- turn flow
    def _begin(self, turn: Turn, now: float):
        self.turn = turn
        self.turn_no += 1
        self.phase, self.phase_at, self.anim_at, self.hinted = "watch", now, now, False
        if not turn.say:
            self.say("friend", "*signs " + " ".join(w for _, w in turn.phrase()) + "*", sign=True)

    def _apply(self, turn: Turn, now: float):
        self.thinking = False
        self.convo.append({"role": "assistant", "content": turn.to_json()})
        if turn.say:
            self.say("friend", turn.say)
        if turn.signs:
            self._begin(turn, now)
        elif self.turn is None:                           # chat only, and nothing to sign yet
            self._begin(self.picker.pick(self.signed), now)
        queued, self._queued = self._queued, None
        if queued is not None:
            self.request(queued, now)

    def target(self):
        """The step the player is working on now (None while watching or waiting)."""
        return self.speller.target if self.phase == "turn" else None

    def update(self, snap, dyn_events, now: float):
        with self._lock:
            result, self._result = (self._result, None) if now >= self._ready_at else (None, self._result)
        if result is not None:
            self._apply(result, now)
        if self.turn is None:
            return
        if self.phase == "watch":
            if now - self.phase_at >= animation_length(self.turn):
                self.phase, self.turn_at = "turn", now
                self.spellers = []
                for opt in self.turn.options:
                    sp = Speller(self.signs)
                    sp.set_word(self.turn_no, opt.steps(), 0, now)
                    self.spellers.append((opt, sp))
            return
        if self.phase != "turn":
            return
        if self.listening_free():
            self._update_free(snap, dyn_events, now)
            return
        for opt, sp in list(self.spellers):
            if sp.update(snap, dyn_events, now):
                sp.advance(now)
                if sp.step >= len(sp.seq):
                    self._succeed(now, opt)
                    return
        if not self.hinted and now - self.turn_at > HINT_AFTER:
            self.hinted = True
            self.say("note", self._hint())

    # -- free signing: you sign whatever you like, the chat AI guesses what you meant
    def listening_free(self) -> bool:
        return (self.free and self.phase == "turn" and self.turn is not None
                and getattr(self.brain, "is_llm", False))

    def free_text(self) -> str:
        """What you've signed so far, e.g. ``HELLO NAME N-O-A-H``."""
        return " ".join("-".join(t["text"]) if t["kind"] == "spell" else t["text"] for t in self.transcript)

    def add_sign(self, word: str, alts=()):
        if len(self.transcript) < FREE_MAX:
            self.transcript.append({"kind": "sign", "text": word, "alts": tuple(alts)})

    def spelling(self, now: float) -> bool:
        """Part-way through a fingerspelled word: the camera then ignores small word signs."""
        return (self.listening_free() and bool(self.transcript) and self.transcript[-1]["kind"] == "spell"
                and now - self._letter_at < FREE_SPELLING)

    def add_letter(self, letter: str, now: float | None = None):
        last = self.transcript[-1] if self.transcript else None
        gap = now is not None and now - self._letter_at > FREE_WORD_GAP
        if now is not None:
            self._letter_at = now
        if last is not None and last["kind"] == "spell" and not gap:
            last["text"] += letter
        elif len(self.transcript) < FREE_MAX:
            self.transcript.append({"kind": "spell", "text": letter, "alts": ()})

    def undo(self):
        """Erase the last thing you signed (one letter of a spelled word at a time)."""
        if not self.transcript:
            return
        last = self.transcript[-1]
        if last["kind"] == "spell" and len(last["text"]) > 1:
            last["text"] = last["text"][:-1]
        else:
            self.transcript.pop()
        self._letter_done = None

    def _update_free(self, snap, dyn_events, now: float):
        free = (snap or {}).get("free") or {}
        for ev in dyn_events:
            if isinstance(ev, FreeSign):
                if ev.letter == UNDO:
                    self.undo()
                else:
                    self.add_sign(sign_display(ev.letter), [sign_display(a) for a in ev.alts])
                self._letter = None
            elif getattr(ev, "letter", None) in ("J", "Z"):
                self.add_letter(ev.letter, now)
                self._letter = None
        hand = (snap or {}).get("hand")
        pred = (snap or {}).get("pred")
        label = getattr(pred, "label", None) if hand is not None else None
        busy = free.get("undo", 0) > 0 or (
            (free.get("moving") or free.get("pending")) and not self.spelling(now))
        if label is None or busy or label in ("J", "Z") or not str(label).isalpha() or len(str(label)) != 1:
            self._letter = None
            if label is None:
                self._letter_done = None
        elif label != self._letter_done:
            if self._letter is None or self._letter[0] != label:
                self._letter = (label, now)
            elif now - self._letter[1] >= FREE_LETTER_HOLD:
                self.add_letter(label, now)
                self._letter_done, self._letter = label, None
        if hand is None:
            if self._hand_gone is None:
                self._hand_gone = now
            if (self.transcript and not free.get("pending")
                    and now - self._hand_gone >= FREE_SEND_AFTER):
                self.send_free(now)
        else:
            self._hand_gone = None

    def free_progress(self, now: float) -> tuple:
        """(what, 0..1) for the progress bar: a letter being held, or hands-down counting to send."""
        if self._letter is not None:
            return f"letter {self._letter[0]}", min(1.0, (now - self._letter[1]) / FREE_LETTER_HOLD)
        if self.transcript and self._hand_gone is not None:
            return "sending", min(1.0, (now - self._hand_gone) / FREE_SEND_AFTER)
        return "", 0.0

    def send_free(self, now: float):
        """Send what you signed to the chat AI, which guesses what you meant."""
        if not self.transcript or not self.listening_free():
            return
        items = [dict(t) for t in self.transcript]
        glosses = self.free_text()
        self.say("you", f"*signed {glosses}*", sign=True)
        self.signed += 1
        self.streak += 1
        self.best = max(self.best, self.streak)
        self.happy_until = now + 1.2
        plain = " ".join(t["text"] for t in items).lower()
        event = {"type": "signed_free", "glosses": glosses, "text": plain,
                 "alts": {t["text"]: list(t["alts"]) for t in items if t["alts"]},
                 "seconds": now - self.turn_at}
        self.transcript, self._letter, self._letter_done, self._hand_gone = [], None, None, None
        self._end_turn()
        self.request(event, now)

    def _hint(self) -> str:
        t = self.turn
        words = " or ".join(t.words())
        first = t.options[0]
        if first.mode == "sign":
            ws = SIGN_WORDS[first.word]
            return f"Stuck? Answer with {words}. For {first.word}: {ws.how or 'press Replay to see me sign again.'}"
        return f"Stuck? Spell {words} letter by letter. Press Replay and I'll show you each letter."

    def _succeed(self, now: float, opt: Option | None = None):
        turn = self.turn
        if opt is None:
            lead = self._lead()
            opt = lead[0] if lead else turn.options[0]
        self.signed += 1
        self.streak += 1
        self.best = max(self.best, self.streak)
        self.say("you", f"*signed {opt.word}*", sign=True)
        self.happy_until = now + 1.8
        event = {"type": "signed_back", "word": opt.word, "mode": opt.mode, "reaction": opt.say,
                 "next": opt.next, "seconds": now - self.turn_at}
        self._end_turn()
        self.request(event, now)

    # -- for drawing
    def hand_frame(self, now: float):
        if self.turn is None:
            return None
        return animate(self.turn, now - self.anim_at, self.signs)

    def progress(self, snap) -> float:
        """0..1 on the target step (hold bar / word-sign ring / J-Z arming)."""
        tgt = self.target()
        if tgt is None or snap is None:
            return 0.0
        sign = self.signs.get(tgt)
        if sign is not None and sign.motion_type == "sign":
            return float(min(1.0, snap.get("sign_score", 0.0)))
        if sign is not None and sign.motion_type == "dynamic":
            state, p = (snap.get("dyn_state") or {}).get(tgt, ("idle", 0.0))
            return 1.0 if state == "drawing" else float(p)
        return self.speller.progress


# ----------------------------------------------------------------------------- the screen
def wrap_text(text: str, max_w: float, scale=0.5, thickness=1, font=ui.FONT) -> list:
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if cur and ui.text_size(trial, scale, thickness, font)[0] > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


class FriendScreen:
    def __init__(self, session: FriendSession, theme=ui.DEFAULT_THEME):
        self._bob = 0.0
        self.session = session
        self.theme = ui.use_theme(theme)
        self.ui = ui.UIManager(self.theme)
        self.pending = None
        self.quit = False
        self.closed = False
        self._bg = None
        self.sent = 0
        th = self.theme
        self.input = self.ui.add(ui.UITextInput(
            "chat", "", (40, 644, 700, 48), placeholder="Type to your friend... (click here, Enter sends)",
            max_len=140, font_scale=0.6, on_submit=lambda b: self._queue(("send",))))
        self._button("send", "Send", (880, 644, 110, 48), ("send",), primary=True)
        self._button("replay", "Replay", (1000, 644, 120, 48), ("replay",), color=th.accent2)
        self._button("skip", "Skip", (1130, 644, 110, 48), ("skip",), color=th.warn)
        self._button("back", "Back", (40, 22, 110, 42), ("quit",), scale=0.55)
        self.voice_btn = self._button("voice", self._voice_text(), (1090, 22, 150, 42), ("voice",), scale=0.55)
        self.brain_btn = self._button("brain", self._brain_text(), (900, 22, 180, 42), ("brain",), scale=0.55)
        session.free = config.FRIEND_FREE
        self.free_btn = self._button("free", self._free_text(), (162, 22, 210, 42), ("free",), scale=0.55)
        # "Connect Gemini" panel (opens from the Brain button when no key is saved yet)
        self.key_panel = None                                  # {"msg": str, "busy": bool} while open
        self._key_result = None                                # (ok, message, key) from the check thread
        self.key_btns = [
            self._button("key_page", "1. Get a free key", (330, 420, 250, 50), ("key_page",), color=th.accent2),
            self._button("key_paste", "2. Paste key", (600, 420, 210, 50), ("key_paste",), primary=True),
            self._button("key_cancel", "Cancel", (830, 420, 120, 50), ("key_cancel",))]
        for btn in self.key_btns:
            btn.visible = False
        # Dictionary: the word signs, each with its Start ASL video and the friend signing it
        self.dict_btn = self._button("dict", "Dictionary", (750, 644, 120, 48), ("dict",), scale=0.5)
        self.dict_open = False
        self.dict_word = None                                  # the word picked in the dictionary
        self.demo = None                                       # (Turn, start): the friend signs a word for you
        self.dict_btns = []
        for i, word in enumerate(DICT_WORDS):
            r, c = divmod(i, DICT_COLS)
            self.dict_btns.append(self._button(f"dict_{word}", word.title(), self._dict_cell(r, c),
                                               ("dict_word", word), scale=0.4))
        self.dict_video = self._button("dict_video", "Start ASL video", (1068, 414, 160, 36), ("noop",),
                                       color=th.accent2, scale=0.42)
        self.dict_close = self._button("dict_close", "Close", (1150, 96, 80, 32), ("dict",), scale=0.42)
        for btn in self._dict_widgets():
            btn.visible = False
        self.popup = startasl.VideoPopup() if startasl.available() else None
        self.locate = None                                     # () -> (hwnd, view): where the window is on screen
        self.video_state = "idle"

    # -- widgets
    def _queue(self, action):
        self.pending = action

    def _button(self, wid, text, rect, action, *, primary=False, color=None, scale=0.6):
        th = self.theme
        col = color or (th.accent if primary else None)
        if th.light:
            colors = {}
            if col:
                colors.update(normal=col, hover=ui.mix(col, "#FFFFFF", 0.14), pressed=ui.mix(col, th.ink, 0.18))
            return self.ui.add(ui.UIButton(wid, text, rect, shape="pill", colors=colors, font_scale=scale,
                                           border_radius=16, on_click=lambda b: self._queue(action)))
        colors = {"outline": col or th.accent}
        if col:
            colors.update(normal=col, hover=ui.mix(col, "#FFFFFF", 0.22), pressed=ui.mix(col, "#000000", 0.2),
                          text=th.bg)
        return self.ui.add(ui.UIButton(
            wid, text, rect, shape="pill", colors=colors, font_scale=scale,
            effects=ui.Effects(shadow_alpha=0.5, shadow_blur=12, shadow_offset=(0, 6)),
            hover_effects=ui.Effects(glow_color=col or th.accent, glow_radius=18, glow_intensity=0.9),
            on_click=lambda b: self._queue(action)))

    def _voice_text(self) -> str:
        return "Voice: on" if config.FRIEND_VOICE else "Voice: off"

    def toggle_voice(self):
        config.FRIEND_VOICE = not config.FRIEND_VOICE
        config.save_user_settings()
        v = self.session.voice
        if v is not None:
            v.enabled = config.FRIEND_VOICE
            if not v.enabled:
                v.stop()
        self.voice_btn.text = self._voice_text()

    # -- dictionary
    @staticmethod
    def _dict_cell(r, c):
        return (DICT_RECT[0] + 12 + c * 97, DICT_RECT[1] + 48 + r * 29, 92, 25)

    def _dict_widgets(self):
        return self.dict_btns + [self.dict_video, self.dict_close]

    def toggle_dictionary(self) -> None:
        self.dict_open = not self.dict_open
        keep = set(map(id, self._dict_widgets())) | {id(self.dict_btn)}
        for w in self.ui.widgets:
            if w in self.key_btns:
                continue
            w.visible = (id(w) in keep) if self.dict_open else (w not in self._dict_widgets())
        self.dict_btn.text = "Back to chat" if self.dict_open else "Dictionary"
        self.dict_video.visible = self.dict_open and self.dict_word is not None \
            and startasl.video_id(SIGN_WORDS[self.dict_word].sign_id) is not None and self.popup is not None
        self.input.focus = False

    def pick_word(self, word: str, now: float) -> None:
        """Pick a word in the dictionary: the friend signs it, its Start ASL video is ready to hover."""
        self.dict_word = word
        self.demo = (Turn("", "sign", word), now)
        self.dict_video.visible = (self.popup is not None
                                   and startasl.video_id(SIGN_WORDS[word].sign_id) is not None)
        for b in self.dict_btns:
            b.toggle, b.on = True, b.id == f"dict_{word}"

    def _video(self, now) -> None:
        """Start ASL pop-up: plays the picked word's clip while the video tile is hovered."""
        if self.popup is None:
            return
        sign = SIGN_WORDS[self.dict_word].sign_id if (self.dict_open and self.dict_word) else None
        tile, hwnd = None, None
        if sign is not None and self.locate is not None:
            try:
                hwnd, view = self.locate()
            except Exception:  # noqa: BLE001 - window gone / not ready
                hwnd, view = None, None
            tile = startasl.to_screen(self.dict_video.rect, view, (W, H))
        self.video_state = self.popup.update(sign if tile else None, tile, hwnd, now)

    def _draw_dictionary(self, canvas) -> None:
        th = self.theme
        self._card(canvas, DICT_RECT)
        x, y, w, h = DICT_RECT
        ui.draw_text(canvas, f"Dictionary - {len(DICT_WORDS)} signs", (x + 18, y + 24), scale=0.62, thickness=2,
                     font=ui.FONT_BOLD, anchor="midleft", color=th.ink if th.light else th.accent, shadow=False)
        word = self.dict_word
        if word is None:
            msg = "Click a word: your friend signs it." + (" Then hover 'Start ASL video' to watch a real signer."
                                                           if self.popup is not None else "")
            ui.draw_text(canvas, msg, (x + 18, y + h - 34), scale=0.44, anchor="midleft",
                         color=th.text, shadow=False, max_width=w - 36)
            return
        ws = SIGN_WORDS[word]
        lines = wrap_text(f"{word}: {ws.how}", 400 if self.dict_video.visible else 560, 0.44)[:2]
        for i, line in enumerate(lines):
            ui.draw_text(canvas, line, (x + 18, y + h - 46 + i * 22), scale=0.44, anchor="midleft",
                         color=th.text, shadow=False)
        if self.popup is not None and startasl.video_id(ws.sign_id) is None:
            ui.draw_text(canvas, "(no Start ASL video for this one)", (x + w - 18, y + h - 24), scale=0.4,
                         anchor="midright", color=th.muted, shadow=False)
        elif self.video_state != "idle":
            ui.draw_text(canvas, "loading..." if self.video_state == "loading" else "playing",
                         (x + w - 18, y + h - 64), scale=0.38, anchor="midright", color=th.muted, shadow=False)

    # -- signing: free (anything, the AI guesses) <-> pick (one of the offered answers)
    def _free_text(self) -> str:
        return "Signing: Free" if config.FRIEND_FREE else "Signing: Pick"

    def toggle_free(self) -> None:
        s = self.session
        config.FRIEND_FREE = s.free = not config.FRIEND_FREE
        config.save_user_settings()
        s.transcript = []
        self.free_btn.text = self._free_text()
        if not s.free:
            s.say("note", "Pick mode: answer with one of the words shown.")
        elif getattr(s.brain, "is_llm", False):
            s.say("note", "Free signing: sign anything, hands down to send, thumbs down erases.")
        else:
            s.say("note", "Free signing needs the Gemini brain: click Brain to switch it on.")

    # -- brain: scripted <-> Gemini
    def _brain_text(self) -> str:
        return "Brain: Gemini" if isinstance(self.session.brain, GeminiBrain) else "Brain: Scripted"

    def set_brain(self, kind: str, key: str | None = None) -> None:
        s = self.session
        config.FRIEND_BRAIN = kind
        config.save_user_settings()
        s.brain = make_brain(s.name, s.signs, kind)
        if kind == "gemini" and s.voice is not None:
            s.voice.use_cloud(key or gemini.find_key())
        s.say("note", "Gemini is chatting now: ask it anything!" if kind == "gemini"
              else "Back to the scripted chat.")
        self.brain_btn.text = self._brain_text()

    def toggle_brain(self) -> None:
        if isinstance(self.session.brain, GeminiBrain):
            self.set_brain("scripted")
        elif gemini.find_key():
            self.set_brain("gemini")
        else:
            self.open_key_panel()

    def open_key_panel(self) -> None:
        self.key_panel = {"msg": "", "busy": False}
        for w in self.ui.widgets:
            w.visible = w in self.key_btns
        self.input.focus = False

    def close_key_panel(self) -> None:
        self.key_panel = None
        for w in self.ui.widgets:
            w.visible = w not in self.key_btns and w not in self._dict_widgets()
        self.dict_open = False
        self.dict_btn.text = "Dictionary"

    def paste_key(self, text: str | None = None) -> None:
        """Check the key from the clipboard (or ``text``) on a background thread."""
        panel = self.key_panel
        if panel is None or panel["busy"]:
            return
        raw = gemini.clipboard_text() if text is None else text
        if not gemini.looks_like_key(raw):
            panel["msg"] = "No key on the clipboard yet: copy it in AI Studio first, then click Paste key."
            return
        key = gemini.clean_key(raw)
        panel.update(busy=True, msg=f"Checking {gemini.masked(key)} ...")

        def check():
            ok, msg = gemini.check_key(key)
            self._key_result = (ok, msg, key)
        threading.Thread(target=check, daemon=True, name="gemini-key").start()

    def poll_key(self) -> None:
        res, self._key_result = self._key_result, None
        if res is None or self.key_panel is None:
            return
        ok, msg, key = res
        self.key_panel["busy"] = False
        if not ok:
            self.key_panel["msg"] = f"That key didn't work ({msg}). Copy it again and retry."
            return
        gemini.save_key(key)
        self.close_key_panel()
        self.set_brain("gemini", key)

    def _draw_key_panel(self, canvas) -> None:
        th = self.theme
        canvas[:] = (canvas.astype(np.float32) * 0.55).astype(np.uint8)          # dim the screen behind
        rect = (300, 150, 680, 340)
        self._card(canvas, rect)
        x, y = rect[0] + 34, rect[1] + 46
        col = th.text
        ui.draw_text(canvas, "Connect Gemini (free)", (x, y), scale=0.85, thickness=2, font=ui.FONT_BOLD,
                     anchor="midleft", color=th.ink if th.light else th.accent, shadow=False)
        lines = ["1. Click 'Get a free key': Google AI Studio opens in your browser.",
                 "    Sign in, click 'Create API key', then copy the key.",
                 "2. Come back here and click 'Paste key' (or press Ctrl+V).",
                 "The key stays on this PC (.gemini_api_key, never committed to git)."]
        for i, line in enumerate(lines):
            ui.draw_text(canvas, line, (x, y + 48 + 30 * i), scale=0.5, anchor="midleft", color=col, shadow=False)
        msg = self.key_panel.get("msg") if self.key_panel else ""
        if msg:
            ui.draw_text(canvas, msg, (x, y + 48 + 30 * len(lines) + 8), scale=0.48, thickness=2,
                         anchor="midleft", color=th.warn if not msg.startswith("Checking") else col,
                         shadow=False, max_width=rect[2] - 60)

    def attach(self, window: str):
        self.ui.attach(window)

    # -- input
    def handle_key(self, key: int) -> None:
        if key == -1:
            return
        if self.key_panel is not None:                    # Connect Gemini panel: Ctrl+V pastes, ESC closes
            k = key & 0xFF if key <= 0xFF else -1
            if k == 22:
                self.paste_key()
            elif k == 27:
                self.close_key_panel()
            return
        if self.ui.handle_key(key):
            return
        if key <= 0xFF and (key & 0xFF) == 27:            # ESC: close the dictionary / back to the menu
            if self.dict_open:
                self.toggle_dictionary()
            else:
                self.quit = True
        elif key <= 0xFF and (key & 0xFF) == 8 and self.session.listening_free():
            self.session.undo()                           # Backspace: erase the last sign you made

    def run_pending(self, now: float):
        action, self.pending = self.pending, None
        if not action:
            return
        s = self.session
        if action[0] == "send":
            text = self.input.text
            self.input.text = ""
            self.input.focus = True                       # keep typing
            if not text.strip() and s.transcript:
                s.send_free(now)                          # empty box: send what you signed
            else:
                s.submit_text(text, now)
        elif action[0] == "replay":
            s.replay(now)
        elif action[0] == "skip":
            s.skip(now)
        elif action[0] == "voice":
            self.toggle_voice()
        elif action[0] == "brain":
            self.toggle_brain()
        elif action[0] == "free":
            self.toggle_free()
        elif action[0] == "dict":
            self.toggle_dictionary()
        elif action[0] == "dict_word":
            self.pick_word(action[1], now)
        elif action[0] == "key_page":
            import webbrowser
            webbrowser.open(gemini.KEY_PAGE)
        elif action[0] == "key_paste":
            self.paste_key()
        elif action[0] == "key_cancel":
            self.close_key_panel()
        elif action[0] == "quit":
            self.quit = True

    # -- drawing
    def background(self):
        th = self.theme
        size = (ui.px(W), ui.px(H), th.name)
        if self._bg is None or self._bg[0] != size:
            if th.light:
                img = ui.festival_background(size[0], size[1], th.name)
            else:
                img = ui.create_radial_gradient(size[0], size[1], th.bg2, th.bg,
                                                center=(size[0] * .25, size[1] * .2))
            self._bg = (size, img)
        return self._bg[1]

    def _card(self, canvas, rect, fill=None, radius=22):
        th = self.theme
        if th.light:
            ui.draw_sticker(canvas, rect, fill or th.panel, th, border_radius=radius, depth=5, outline_width=3)
        else:
            ui.draw_shape(canvas, "rounded_rect", rect, fill or th.panel, outline=th.panel_hi,
                          border_radius=radius)

    def draw(self, canvas, snap, error, now):
        th, s = self.theme, self.session
        canvas[:] = self.background()
        # header
        ui.draw_text(canvas, "Digital Friend", (W / 2, 44), scale=1.0, thickness=3, font=ui.FONT_BOLD,
                     anchor="center", color=th.accent if not th.light else th.ink)
        heard = f"   |   Voice: {s.voice.engine}" if s.voice is not None and config.FRIEND_VOICE else ""
        ui.draw_text(canvas, f"Chatting with: {s.brain_label}{heard}", (W / 2, 78), scale=0.45, anchor="center",
                     color=th.text if th.light else th.muted, shadow=False)
        self.poll_key()
        self._draw_friend(canvas, now)
        self._draw_camera(canvas, snap, error, now)
        self._draw_status(canvas, snap, now)
        if self.dict_open:
            self._draw_dictionary(canvas)
        self._draw_chat(canvas, now)
        self._video(now)
        if self.key_panel is not None:
            self._draw_key_panel(canvas)
        self.ui.draw(canvas, now)

    HAND_PLACE = PLACE_XY                                     # kept: where each kind of sign is made
    HAND_INK = (90, 42, 30)                                    # navy, BGR
    PINK = "#E8688A"

    def _hand(self, canvas, features, rect, anchor, offset, palm, *, letter="", mirror=False):
        """One hand and its arm: ``anchor`` = wrist rest position (logical px), ``offset`` in hand-lengths.
        The arm runs from the friend's shoulder; hands below the card are simply cut off (arms down)."""
        x, y, w, h = rect
        th = self.theme
        sprite, wrist = render_hand(features, ui.px(palm), mirror=mirror, letter=letter,
                                    fill=ui.parse_color(th.panel), ink=ui.parse_color(th.ink if th.light else th.text),
                                    fill_alpha=1.0, line_alpha=1.0, detail=True)
        bx = anchor[0] + offset[0] * palm * MOTION
        by = anchor[1] + offset[1] * palm * MOTION
        X, Y = ui.px(x), ui.px(y)
        view = canvas[Y:Y + ui.px(h), X:X + ui.px(w)]
        self._arm(view, features, (bx - x, by - y), rect, palm, mirror)
        blit_rgba(view, sprite, ui.px(bx) - int(wrist[0]) - X, ui.px(by) - int(wrist[1]) - Y)

    def _arm(self, view, features, wrist, rect, palm, mirror):
        """Sleeve + forearm from the shoulder to ``wrist`` (logical px inside the card)."""
        th = self.theme
        x, y, w, h = rect
        side = -1.0 if mirror else 1.0
        wr = np.array(wrist, np.float32)
        f = np.asarray(features, np.float32).reshape(21, 3)
        stub = f[0, :2] - f[9, :2]
        if mirror:
            stub[0] = -stub[0]
        stub /= max(float(np.hypot(*stub)), 1e-6)
        # the drawn hand's wrist (asl.handart) runs from 0.22 palm-widths on the thumb side to 0.42 on
        # the little-finger side, so the forearm is centred there and just as wide (a turned hand is
        # narrower): the arm then meets the hand without a step or a thin neck
        across = np.array([-stub[1], stub[0]], np.float32)
        pinky = (f[17, :2] - f[5, :2]) * (palm / max(palm_length(f), 1e-6))
        if mirror:
            pinky[0] = -pinky[0]
        if float(np.dot(across, pinky)) < 0:
            across = -across
        pw = float(np.hypot(*pinky))
        wrist_w = float(np.clip(0.64 * pw + 0.06 * palm, WRIST_MIN * palm, WRIST_MAX * palm))
        wr = wr + stub * 0.5 * palm + across * 0.1 * pw       # the middle of the hand's own wrist stub
        shoulder, elbow = arm_joints(wr, side, palm, w, self._bob, along=stub)
        # a hand resting by the friend's side has no arm drawn (the body's outline is the arm); the arm
        # fades in as the hand comes up into the picture, so no second pair of limbs hangs at the sides
        fade = min(1.0, max(0.0, (h + 110 - wrist[1]) / 110.0))
        if fade <= 0.0:
            return
        k = ui.px(w) / float(w)                                   # exact render scale (px() rounds)
        line_w = max(2, int(ui.px(2.6)))
        out = view if fade >= 1.0 else view.copy()

        def capsule(a, b, width, fill, ink):
            p0, p1 = (int(a[0] * k), int(a[1] * k)), (int(b[0] * k), int(b[1] * k))
            cv2.line(out, p0, p1, ink, int(width * k) + 2 * line_w, cv2.LINE_AA)
            cv2.line(out, p0, p1, fill, int(width * k), cv2.LINE_AA)

        def sleeve(a, b, width, fill, ink):
            """Open at the shoulder (it grows out of the body, no seam), rounded at the elbow."""
            a, b = np.asarray(a, np.float32) * k, np.asarray(b, np.float32) * k
            d = b - a
            n = float(np.hypot(*d))
            if n < 1e-3:
                return
            perp = np.array([-d[1], d[0]], np.float32) / n * (width * k / 2)
            end = (int(b[0]), int(b[1]))
            cv2.circle(out, end, int(width * k / 2) + line_w, ink, -1, cv2.LINE_AA)
            cv2.circle(out, end, int(width * k / 2), fill, -1, cv2.LINE_AA)
            quad = np.array([a + perp, b + perp, b - perp, a - perp], np.int32)
            cv2.fillConvexPoly(out, quad, fill, cv2.LINE_AA)
            for side_ in (perp, -perp):
                p0, p1 = a + side_, b + side_
                cv2.line(out, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), ink, line_w, cv2.LINE_AA)

        def limb(a, b, wa, wb, fill, ink):
            """A tapered segment, ``wa`` wide at ``a`` and ``wb`` at ``b``, both ends rounded."""
            a, b = np.asarray(a, np.float32) * k, np.asarray(b, np.float32) * k
            d = b - a
            n = float(np.hypot(*d))
            if n < 1e-3:
                return
            u = np.array([-d[1], d[0]], np.float32) / n
            ra, rb = wa * k / 2, wb * k / 2
            for c, r in ((a, ra), (b, rb)):
                cv2.circle(out, (int(c[0]), int(c[1])), int(r) + line_w, ink, -1, cv2.LINE_AA)
            quad = np.array([a + u * (ra + line_w), b + u * (rb + line_w),
                             b - u * (rb + line_w), a - u * (ra + line_w)], np.int32)
            cv2.fillConvexPoly(out, quad, ink, cv2.LINE_AA)
            for c, r in ((a, ra), (b, rb)):
                cv2.circle(out, (int(c[0]), int(c[1])), int(r), fill, -1, cv2.LINE_AA)
            quad = np.array([a + u * ra, b + u * rb, b - u * rb, a - u * ra], np.int32)
            cv2.fillConvexPoly(out, quad, fill, cv2.LINE_AA)

        ink, fill = ui.parse_color(th.ink if th.light else th.text), ui.parse_color(th.panel)
        sleeve(shoulder, elbow, 0.58 * palm, fill, ink)                                           # upper arm
        limb(elbow, wr, max(ARM_ELBOW_W * palm, wrist_w + 0.1 * palm), wrist_w, fill, ink)          # forearm
        if out is not view:
            view[:] = (view.astype(np.float32) * (1 - fade) + out.astype(np.float32) * fade).astype(np.uint8)

    def _draw_friend(self, canvas, now):
        th, s = self.theme, self.session
        rect = (40, 84, 560, 322)
        self._card(canvas, rect)
        x, y, w, h = rect
        frame = s.hand_frame(now) if s.phase == "watch" or s.phase == "turn" else None
        if self.demo is not None:                             # a word picked in the dictionary
            turn, t0 = self.demo
            if now - t0 < animation_length(turn) + 0.6:
                frame = animate(turn, now - t0, s.signs, loop=False) or _rest_frame()
            else:
                self.demo = None
        gaze = None
        if frame is not None and s.phase == "watch":
            gaze = (0.35 + 0.5 * max(-1.0, min(1.0, frame.offset[0])), 0.55)
        look = av.mood_look(s.mood(now), now, gaze)
        if frame is not None and frame.place != "rest":       # hold the head still so contacts line up
            look = replace(look, tilt=look.tilt * 0.15, lean=look.lean * 0.15)
        av.draw_avatar(canvas, rect, look, ink=th.ink if th.light else th.text, fill=th.panel,
                       accent=self.PINK, custom=av.load_custom(), **FIGURE)
        cx = x + w / 2
        bob = look.bob * FIGURE["scale"]
        self._bob = bob
        if frame is None:
            frame = _rest_frame()
        fx, fy = frame.other[2]                               # the other hand first: the signing hand is in front
        self._hand(canvas, frame.other[0], rect, (cx + fx, y + fy + bob), frame.other[1], PALM, mirror=True)
        ax, ay = frame.anchor
        self._hand(canvas, frame.features, rect, (cx + ax, y + ay + bob), frame.offset, PALM,
                   letter=frame.letter)
        if frame.trail:
            self._draw_trail(canvas, rect, frame, bob)
        self._draw_banner(canvas, rect, frame, now)

    def _draw_trail(self, canvas, rect, frame, bob):
        """A fading streak behind the moving hand, ending in an arrowhead: shows which way it goes."""
        th = self.theme
        x, y, w, h = rect
        X, Y, Wp, Hp = ui.px(x), ui.px(y), ui.px(w), ui.px(h)
        pts = [(ui.px(x + w / 2 + px_), ui.px(y + py_ + bob) - Y) for px_, py_ in frame.trail]
        pts = [(px_ - X, py_) for px_, py_ in pts]
        if len(pts) < 3:
            return
        length = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        if length < ui.px(14):
            return
        roi = canvas[Y:Y + Hp, X:X + Wp].copy()
        base = ui.parse_color(th.panel)
        hot = ui.parse_color(th.warn)
        n = len(pts) - 1
        for i in range(n):
            f = i / max(1, n)                                  # 0 = newest .. 1 = oldest
            col = tuple(int(_lerp(hot[c], base[c], 0.15 + 0.8 * f)) for c in range(3))
            cv2.line(roi, (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1])), col,
                     max(2, int(ui.px(7) * (1 - 0.7 * f))), cv2.LINE_AA)
        tip = np.array(pts[0], np.float32)
        back = np.array(pts[min(3, len(pts) - 1)], np.float32)
        d = tip - back
        norm = float(np.hypot(*d))
        if norm > 1e-3:
            d /= norm
            perp = np.array([-d[1], d[0]], np.float32)
            size = ui.px(13)
            tri = np.array([tip + d * size, tip - d * size * 0.2 + perp * size * 0.8,
                            tip - d * size * 0.2 - perp * size * 0.8], np.int32)
            cv2.fillConvexPoly(roi, tri, hot, cv2.LINE_AA)
        canvas[Y:Y + Hp, X:X + Wp] = roi

    CAPTION_SCALE = 0.74                      # the sentence above the friend's head

    def _caption_layout(self, tokens):
        """[(text, width)] for the caption words and the gap between them."""
        sizes = [ui.text_size(t, self.CAPTION_SCALE, 2, ui.FONT_BOLD)[0] for t, _ in tokens]
        return sizes, 12

    def _caption_offset(self, turn_no, total, avail, centre, now):
        """How far the caption is scrolled (px). Sentences that fit stay put; long ones glide so the word
        being signed stays in view."""
        if total <= avail:
            self._cap = None
            return 0.0
        cap = getattr(self, "_cap", None)
        if cap is None or cap["turn"] != turn_no:
            cap = self._cap = {"turn": turn_no, "off": 0.0, "t": now}
        want = max(0.0, min(total - avail, centre - avail / 2)) if centre is not None else cap["off"]
        k = min(1.0, max(0.0, now - cap["t"]) * 5.0)
        cap["off"] += (want - cap["off"]) * k
        cap["t"] = now
        return cap["off"]

    def _draw_banner(self, canvas, rect, frame, now):
        """Above the friend's head: the sentence it is signing, word by word (the word being signed is
        lit up; long sentences scroll sideways), or the answers you may give."""
        th, s = self.theme, self.session
        x, y, w, h = rect
        turn = s.turn
        if turn is None or s.phase == "idle":
            if s.phase == "idle":
                ui.draw_text(canvas, "Thinking..." if s.thinking else "...", (x + 22, y + 26), scale=0.55,
                             thickness=2, anchor="midleft", color=th.text if th.light else th.muted,
                             shadow=False)
            return
        pill = (x + 14, y + 6, w - 28, 34)
        ui.draw_shape(canvas, "rounded_rect", pill, th.ink if th.light else "#0D1224", border_radius=17)
        px_, py_ = pill[0] + pill[2] / 2, pill[1] + 17
        on = th.on_ink if th.light else "#FFFFFF"
        if s.phase == "watch":
            tokens = turn.shown()
            sizes, gap = self._caption_layout(tokens)
            total = sum(sizes) + gap * (len(sizes) - 1)
            avail = pill[2] - 36
            signed = -1                                    # which word the hands are signing right now
            if frame is not None and frame.item >= 0:
                seen = -1
                for i, (_, g) in enumerate(tokens):
                    seen += g is not None
                    if seen == frame.item:
                        signed = i
                        break
            starts, cx = [], 0.0
            for sz in sizes:
                starts.append(cx)
                cx += sz + gap
            centre = starts[signed] + sizes[signed] / 2 if signed >= 0 else None
            off = self._caption_offset(s.turn_no, total, avail, centre, now)
            left = px_ - (total if total <= avail else avail) / 2
            for i, (text, g) in enumerate(tokens):
                tx = left + starts[i] - off
                if tx < pill[0] + 16 or tx + sizes[i] > pill[0] + pill[2] - 16:
                    continue                               # scrolled out of the bar
                if i == signed:
                    ui.draw_shape(canvas, "rounded_rect", (tx - 7, py_ - 15, sizes[i] + 14, 30),
                                  th.warn, border_radius=11)
                    col = "#1A2142"
                else:
                    col = on if g is not None else "#9FA8D6"
                ui.draw_text(canvas, text, (tx, py_), scale=self.CAPTION_SCALE, thickness=2,
                             font=ui.FONT_BOLD, anchor="midleft", color=col, shadow=False)
            return
        words = turn.words()
        if len(words) == 1 and turn.options[0].mode == "spell":
            steps = turn.steps()
            draw_word(canvas, steps, min(s.speller.step, len(steps) - 1), (px_, py_), 0.6, th,
                      max_width=pill[2] - 20)
        else:
            label = "Answer: " if len(words) == 1 else "Pick: "
            ui.draw_text(canvas, label + "  /  ".join(words), (px_, py_), scale=0.7, thickness=2,
                         font=ui.FONT_BOLD, anchor="center", color=on, shadow=False, max_width=pill[2] - 24)

    def _draw_camera(self, canvas, snap, error, now):
        th = self.theme
        x, y, w, h = rect = (640, 84, 600, 322)
        if snap is not None and snap.get("frame") is not None:
            cam = ui.fit_image(cv2.cvtColor(snap["frame"], cv2.COLOR_RGB2BGR), ui.px(w), ui.px(h), "cover")
        else:
            cam = ui.create_linear_gradient(ui.px(w), ui.px(h), "#203040", "#101820", "diagonal")
        ui.draw_shape(canvas, "rounded_rect", rect, cam, outline=th.ink if th.light else th.panel_hi,
                      outline_width=3, border_radius=22)
        if error:
            ui.draw_text(canvas, "Camera / tracker error", (x + w / 2, y + h / 2 - 16), scale=0.8,
                         color=th.bad, anchor="center")
            ui.draw_text(canvas, str(error), (x + w / 2, y + h / 2 + 18), scale=0.45, anchor="center",
                         max_width=w - 30, color="#FFFFFF")
        elif snap is None:
            ui.draw_text(canvas, "Starting camera + hand tracker...", (x + w / 2, y + h / 2), scale=0.7,
                         anchor="center", color="#FFFFFF")
        s = self.session                                       # score pill on the picture
        pill = (x + 14, y + h - 46, 250, 32)
        ui.draw_shape(canvas, "rounded_rect", pill, "#1B1F3B", border_radius=16)
        ui.draw_text(canvas, f"signed {s.signed}    streak {s.streak}", (pill[0] + pill[2] / 2, pill[1] + 16),
                     scale=0.5, anchor="center", color="#FFFFFF", shadow=False)

    def _draw_status(self, canvas, snap, now):
        th, s = self.theme, self.session
        if s.listening_free():
            self._draw_free(canvas, snap, now)
            return
        msg = {"watch": "Watch your friend sign - then answer.", "idle": "",
               "turn": ""}[s.phase]
        if s.phase == "turn" and s.turn is not None:
            words = s.turn.words()
            msg = ("Answer with:  " if len(words) == 1 else "Answer with any one:  ") + "  /  ".join(words)
            lead = s._lead()
            if lead is not None and lead[0].mode == "spell" and lead[1].step > 0:
                msg += f"   (letter {lead[1].step + 1} of {len(lead[1].seq)})"
        ui.draw_text(canvas, msg, (640, 432), scale=0.55, anchor="midleft",
                     color=th.text if th.light else "#FFFFFF", shadow=False, max_width=600)
        p = s.progress(snap)
        bar = (640, 452, 600, 14)
        ui.draw_shape(canvas, "rounded_rect", bar, th.panel_hi if not th.light else "#FFFFFF",
                      outline=th.ink if th.light else None, outline_width=2, border_radius=7)
        if p > 0.01:
            ui.draw_shape(canvas, "rounded_rect", (bar[0], bar[1], max(14, bar[2] * p), bar[3]),
                          th.good, border_radius=7)
        # how-to line for word signs
        if s.turn is not None and s.phase == "turn":
            hows = [o for o in s.turn.options if o.mode == "sign"][:2]
            for i, o in enumerate(hows):
                line = wrap_text(f"{o.word}: {SIGN_WORDS[o.word].how}", 700, 0.44)[0]
                ui.draw_text(canvas, line, (44, 424 + i * 21), scale=0.44, anchor="midleft",
                             color=th.text if th.light else th.muted, shadow=False, max_width=560)

    def _draw_free(self, canvas, snap, now):
        """Free signing: what you've signed so far, what the camera thinks you're signing, the bar."""
        th, s = self.theme, self.session
        free = (snap or {}).get("free") or {}
        said = s.free_text()
        live = ""
        if free.get("undo", 0) > 0:
            live = "erasing..."
        elif free.get("best") and free.get("progress", 0) > 0.3:
            live = f"{sign_display(free['best'])}?"
        msg = "You: " + (said or "(sign anything)") + (f"   {live}" if live else "")
        ui.draw_text(canvas, msg, (640, 432), scale=0.58, thickness=2, font=ui.FONT_BOLD, anchor="midleft",
                     color=th.text if th.light else "#FFFFFF", shadow=False, max_width=600)
        what, p = s.free_progress(now)
        if free.get("undo", 0) > 0:
            p, col = float(free["undo"]), th.warn
        elif what == "sending":
            col = th.accent2
        else:
            col = th.good
            if not what:
                p = float(free.get("progress", 0.0)) if free.get("best") else 0.0
        bar = (640, 452, 600, 14)
        ui.draw_shape(canvas, "rounded_rect", bar, th.panel_hi if not th.light else "#FFFFFF",
                      outline=th.ink if th.light else None, outline_width=2, border_radius=7)
        if p > 0.01:
            ui.draw_shape(canvas, "rounded_rect", (bar[0], bar[1], max(14, bar[2] * min(1.0, p)), bar[3]),
                          col, border_radius=7)
        ideas = " / ".join(s.turn.words()) if s.turn is not None else ""
        lines = ["Sign freely: word signs, or spell letter by letter (pause 3 s between words).",
                 "Hands down 2 s (or Send) sends.  Thumbs down (or Backspace) erases."]
        if ideas:
            lines.append(f"Ideas: {ideas}")
        for i, line in enumerate(lines):
            ui.draw_text(canvas, line, (44, 416 + i * 21), scale=0.44, anchor="midleft",
                         color=th.text if th.light else th.muted, shadow=False, max_width=580)

    def _draw_chat(self, canvas, now):
        th, s = self.theme, self.session
        rect = (40, 472, 1200, CHAT_H)
        self._card(canvas, rect, radius=18)
        lines = []                                              # (who, text) wrapped, newest last
        for m in s.log[-14:]:
            who = {"friend": FRIEND_NAME, "you": "You", "note": "Tip"}[m.who]
            room = 1120 - ui.text_size(f"{who}:  ", CHAT_SCALE, CHAT_THICK, ui.FONT_BOLD)[0]   # after the name
            for i, line in enumerate(wrap_text(m.text, room, CHAT_SCALE, CHAT_THICK, ui.FONT_BOLD)):
                lines.append((m.who, (f"{who}:  " if i == 0 else "      ") + line, m.sign))
        if s.thinking:
            dots = "." * (1 + int(now * 3) % 3)
            lines.append(("friend", f"{FRIEND_NAME}:  {dots}", False))
        if s.error and getattr(s.brain, "is_llm", False):
            lines.append(("note", f"({s.brain.label} unavailable: {s.error} - using offline replies)", False))
        lines = lines[-CHAT_LINES:]
        for i, (who, text, sign) in enumerate(lines):
            col = {"friend": th.accent2 if th.light else th.accent, "you": th.ink if th.light else "#FFFFFF",
                   "note": th.warn}[who]
            if sign:
                col = th.muted if not th.light else th.accent2
            ui.draw_text(canvas, text, (62, rect[1] + CHAT_TOP + i * CHAT_STEP), scale=CHAT_SCALE, thickness=CHAT_THICK,
                         font=ui.FONT_BOLD, anchor="midleft", color=col, shadow=False, max_width=1130)


def run(*, name=None, camera_index=config.CAMERA_INDEX, theme=ui.DEFAULT_THEME, window=WINDOW,
        close_window=True, brain=None) -> bool:
    """Chat with the friend until ESC. ``window`` may be the menu's. False = window was closed."""
    from asl.classifier import SignClassifier
    from game import VisionWorker, sign_refs

    conn = db.connect()
    signs = db.load_signs(conn)
    conn.close()
    name = (name or config.PLAYER_NAME)[:16]
    brain = brain or make_brain(name, signs)
    worker = VisionWorker(camera_index, SignClassifier(), {k: s.min_confidence for k, s in signs.items()})
    worker.sign_refs = sign_refs(signs)
    worker.free_signs = tuple(SIGN_WORDS[w].sign_id for w in usable_sign_words(signs))   # free signing
    worker.start()
    session = FriendSession(brain, signs, name=name)
    voice = Voice()                                       # starts in the background (~2 s)
    voice.enabled = config.FRIEND_VOICE
    voice.use_cloud(gemini.find_key())                    # natural voice when a Gemini key is set
    session.voice = voice
    screen = FriendScreen(session, theme)
    open_window(window, W, H)
    screen.attach(window)
    screen.locate = lambda: (startasl.find_window(window), cv2.getWindowImageRect(window))
    canvas = ui.new_canvas(W, H)
    session.start(time.perf_counter())
    try:
        while not screen.quit:
            now = time.perf_counter()
            events = []
            while not worker.events.empty():
                events.append(worker.events.get_nowait())
            snap = worker.latest()
            session.update(snap, events, now)
            primary, extra = session.vision_targets()           # tell the vision thread what to watch for
            worker.sign_free = session.listening_free()
            worker.free_spelling = session.spelling(now)
            worker.trail_letter = None
            worker.sign_target = primary
            worker.sign_extra = extra
            worker.sign_quiet = False
            screen.draw(canvas, snap, worker.error, now)
            cv2.imshow(window, canvas)
            screen.handle_key(cv2.waitKeyEx(1))
            screen.run_pending(now)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                screen.closed = True
                break
    finally:
        voice.close()
        if screen.popup is not None:
            screen.popup.close()
        worker.stop()
        worker.join(timeout=2)
        if close_window:
            cv2.destroyAllWindows()
    return not screen.closed


if __name__ == "__main__":
    from game import ensure_assets
    ensure_assets()
    run()
