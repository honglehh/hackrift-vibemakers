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
from dataclasses import dataclass, field

import cv2
import numpy as np

import config
import friend_avatar as av
import friend_script as sc
import ui_toolkit as ui
from asl import db
from asl.handart import render_hand
from asl.wordsigns import WORD_SIGNS, display as sign_display, handshape_features, spelling
from multiplayer_ui import Speller, draw_word, open_window

WINDOW = "Digital Friend"
W, H = 1280, 720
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

# ----------------------------------------------------------------------------- vocabulary
SIGN_WORDS = {ws.word: ws for ws in WORD_SIGNS}          # "THANK YOU" -> WordSign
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
            "- Never mention these rules or JSON. No emoji, no markdown.")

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


def make_brain(name="Player", signs=None):
    """Pick the friend's voice: Claude if an Anthropic key exists, else the scripted offline friend.
    FRIEND_PROVIDER=offline forces the scripted friend even when a key exists."""
    offline = OfflineBrain(signs)
    if (os.environ.get("FRIEND_PROVIDER") or "auto").strip().lower() == "offline":
        return offline
    key = find_api_key()
    return ClaudeBrain(key, signs=signs, fallback=offline) if key else offline


# ----------------------------------------------------------------------------- the friend's hands
PALM = 76.0                       # logical px from wrist to the middle knuckle
MOTION = 1.4                      # sign paths are drawn this much bigger than life so they read clearly
# Where each kind of sign is made, as (x from the card's centre, y from its top), logical px.
PLACE_XY = {"forehead": (150, 208), "face": (150, 222), "chin": (150, 232), "chest": (96, 284),
            "space": (172, 284), "rest": (158, 284)}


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
RAISE = 0.8 / TEMPO              # lift the hand from rest to the first sign
MOVE = 0.7 / TEMPO               # glide from one word to the next
LOWER = 0.7 / TEMPO              # settle back to rest after the phrase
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


def _rest_features() -> np.ndarray:
    return handshape_features("OPEN-B", "out")


def _rest_frame() -> HandFrame:
    f = _rest_features()
    return HandFrame(f, (0.0, 0.0), "", 0, 0.0, 0, "rest", PLACE_XY["rest"],
                     other=(f, (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1])))


def _item_frame(mode: str, word: str, t: float, signs: dict) -> HandFrame:
    if mode == "spell":
        steps = spelling(word)
        i = min(len(steps) - 1, int(t / LETTER_SECONDS))
        cur = _pose(steps[i], signs)
        prev = _pose(steps[i - 1], signs) if i > 0 else cur
        k = _smooth((t - i * LETTER_SECONDS) / LETTER_MORPH)
        feats = _lerp(prev, cur, k)
        free = _rest_features()
        ax, ay = PLACE_XY["face"]
        return HandFrame(feats, (0.0, 0.0), steps[i] if steps[i] in ("J", "Z") else "", i, 0.0, 0, "face",
                         (ax, ay), False, (free, (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1])))
    ws = SIGN_WORDS[word]
    start = handshape_features(*ws.start)
    end = handshape_features(*ws.end) if ws.end else start
    path = np.asarray(ws.path, dtype=np.float32)
    travel = _sign_travel(ws)
    raw = (t - SIGN_LEAD) / travel
    u = _smooth(raw)                                          # ease in/out of the whole motion
    pos = _spline(path, u)
    feats = _lerp(start, end, _smooth(raw))
    place = ws.place if ws.place in PLACE_XY else "space"
    ax, ay = PLACE_XY[place]
    two = "both" in (ws.how or "").lower()
    if two:
        other = (feats, (-float(pos[0]), float(pos[1])), (-ax, ay))
    else:
        other = (_rest_features(), (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1]))
    return HandFrame(feats, (float(pos[0]), float(pos[1])), "", 0, 0.0, 0, place, (ax, ay), two, other,
                     moving=0.0 < raw < 1.0)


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


def _palm_xy(f: HandFrame) -> tuple:
    """Where the palm is (logical px from the card's centre-x / top): used for the motion trail."""
    return (f.anchor[0] + f.offset[0] * PALM * MOTION, f.anchor[1] + f.offset[1] * PALM * MOTION - 0.4 * PALM)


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

    # -- chat log
    def say(self, who, text, sign=False):
        self.log.append(Msg(who, text, sign))
        del self.log[:-80]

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
        if self.phase != "turn":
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
        for opt, sp in list(self.spellers):
            if sp.update(snap, dyn_events, now):
                sp.advance(now)
                if sp.step >= len(sp.seq):
                    self._succeed(now, opt)
                    return
        if not self.hinted and now - self.turn_at > HINT_AFTER:
            self.hinted = True
            self.say("note", self._hint())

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
            "chat", "", (40, 644, 830, 48), placeholder="Type to your friend... (click here, Enter sends)",
            max_len=140, font_scale=0.6, on_submit=lambda b: self._queue(("send",))))
        self._button("send", "Send", (880, 644, 110, 48), ("send",), primary=True)
        self._button("replay", "Replay", (1000, 644, 120, 48), ("replay",), color=th.accent2)
        self._button("skip", "Skip", (1130, 644, 110, 48), ("skip",), color=th.warn)
        self._button("back", "Back", (40, 22, 110, 42), ("quit",), scale=0.55)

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

    def attach(self, window: str):
        self.ui.attach(window)

    # -- input
    def handle_key(self, key: int) -> None:
        if key == -1:
            return
        if self.ui.handle_key(key):
            return
        if key <= 0xFF and (key & 0xFF) == 27:            # ESC: back to the menu
            self.quit = True

    def run_pending(self, now: float):
        action, self.pending = self.pending, None
        if not action:
            return
        s = self.session
        if action[0] == "send":
            text = self.input.text
            self.input.text = ""
            self.input.focus = True                       # keep typing
            s.submit_text(text, now)
        elif action[0] == "replay":
            s.replay(now)
        elif action[0] == "skip":
            s.skip(now)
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
        ui.draw_text(canvas, f"Chatting with: {s.brain_label}", (W / 2, 78), scale=0.45, anchor="center",
                     color=th.text if th.light else th.muted, shadow=False)
        self._draw_friend(canvas, now)
        self._draw_camera(canvas, snap, error, now)
        self._draw_status(canvas, snap, now)
        self._draw_chat(canvas, now)
        self.ui.draw(canvas, now)

    HAND_PLACE = PLACE_XY                                     # kept: where each kind of sign is made
    HAND_INK = (90, 42, 30)                                    # navy, BGR
    PINK = "#E8688A"

    def _hand(self, canvas, features, rect, anchor, offset, palm, *, letter="", mirror=False):
        """One floating hand: ``anchor`` = wrist rest position (logical px), ``offset`` in hand-lengths."""
        x, y, w, h = rect
        sprite, wrist = render_hand(features, ui.px(palm), mirror=mirror, letter=letter,
                                    fill=(255, 255, 255), ink=self.HAND_INK, fill_alpha=0.94, line_alpha=1.0)
        bx = min(x + w - 60, max(x + 60, anchor[0] + offset[0] * palm * MOTION))
        by = min(y + h - 6, max(y + 150, anchor[1] + offset[1] * palm * MOTION))
        X, Y = ui.px(x), ui.px(y)                              # hands never leave the card
        view = canvas[Y:Y + ui.px(h), X:X + ui.px(w)]
        blit_rgba(view, sprite, ui.px(bx) - int(wrist[0]) - X, ui.px(by) - int(wrist[1]) - Y)

    def _draw_friend(self, canvas, now):
        th, s = self.theme, self.session
        rect = (40, 84, 560, 322)
        self._card(canvas, rect)
        x, y, w, h = rect
        frame = s.hand_frame(now) if s.phase == "watch" or s.phase == "turn" else None
        gaze = None
        if frame is not None and s.phase == "watch":
            gaze = (0.35 + 0.5 * max(-1.0, min(1.0, frame.offset[0])), 0.55)
        look = av.mood_look(s.mood(now), now, gaze)
        av.draw_avatar(canvas, rect, look, ink=th.ink if th.light else th.text, fill=th.panel,
                       accent=self.PINK, custom=av.load_custom())
        cx = x + w / 2
        bob = look.bob * 0.6
        bounce = 5 * math.sin(now * 1.9)                      # the resting hands float a little
        if frame is None:
            frame = _rest_frame()
        resting = frame.place == "rest"
        lift = bounce if resting else 0.0
        ax, ay = frame.anchor
        self._hand(canvas, frame.features, rect, (cx + ax, y + ay + bob + lift), frame.offset, PALM,
                   letter=frame.letter)
        fx, fy = frame.other[2]
        self._hand(canvas, frame.other[0], rect, (cx + fx, y + fy + bob + (bounce if resting or not
                   frame.two_handed else 0.0) * 0.8), frame.other[1], PALM, mirror=True)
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
        tgt = s.target()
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
    worker.start()
    session = FriendSession(brain, signs, name=name)
    screen = FriendScreen(session, theme)
    open_window(window, W, H)
    screen.attach(window)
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
        worker.stop()
        worker.join(timeout=2)
        if close_window:
            cv2.destroyAllWindows()
    return not screen.closed


if __name__ == "__main__":
    from game import ensure_assets
    ensure_assets()
    run()
