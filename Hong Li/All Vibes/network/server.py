"""Localhost Battle Royale server for the ASL game.

    python network/server.py                 # ws://0.0.0.0:8765, humans only
    python network/server.py --bots 5        # add 5 simulated opponents (0-9)
    python network/server.py --bots 9 --difficulty hard # easy | medium (default) | hard bots
    python network/server.py --name "Ana's room"        # name shown to players who join

    python network/server.py --mode sprint --minutes 3  # most words in 3 minutes

Two match modes (picked by the host):

SURVIVAL (default) - last one standing
  * You have HEALTH (100) and a WORD TIMER. Each letter adds 1.5 s to the timer;
    finishing a word refills it. The refill shrinks as the match goes on:
    10 s for the first 2 minutes, then 7 s, then 5 s, then 4 s (announced 10 s ahead).
  * An empty timer never kills you outright: you lose 8 health per second
    ("overtime") until you sign your next letter.
  * Finishing a word attacks your target (-8 health) and heals you (+5).
  * PRESSURE: every 20 s (first at 0:30) whoever is in last place - fewest
    words, then fewest letters - takes 15 damage. Everyone sees who is last.
  * 0 health = K.O. (ko_rank = your final placing); the last survivor wins.

SPRINT - most words in N minutes
  * Nobody is knocked out. Each word scores; the leaderboard is live and
    overtakes are announced. Highest word count at the buzzer wins
    (ties: more letters, then who got there first).

Target modes: random | lowest (HP) | attackers (whoever hit you recently) |
player (an explicit target_id). All players race through the SAME words,
queried from asl_game.db once per match (prompts + prompt_sequence).

Protocol (JSON text frames)
  client -> server
    {"type": "hello", "name": "Ana"}
    {"type": "start"}                                  start / restart the match
    {"type": "telemetry", "detected_sign": "A", "thumb": "<b64 jpeg>", "name": ...}
    {"type": "letter", "word_index": 3, "step_index": 1}   letter validated locally
    {"type": "target", "mode": "random|lowest|attackers|player", "target_id": "p2"}
  server -> client
    {"type": "welcome", "player_id": "p1"}
    {"type": "room", ...snapshot..., "events": [...]}     ~12 times a second

Joining: there is no network scanning. The host shows a ROOM CODE (e.g. R2M0-256A)
that encodes its LAN address (network_client.room_code); friends type it in and
connect straight to ws://<that address>:8765. A client may first send
{"type": "info"} to get the room's name and state without joining.
Only the host needs inbound firewall access (TCP 8765).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import argparse
import asyncio
import json
import math
import random
import socket
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field

import config

SURVIVAL, SPRINT = "survival", "sprint"
MATCH_MODES = (SURVIVAL, SPRINT)
HP_START = 100.0                 # health
WORD_TIME_PHASES = ((0.0, 10.0), (120.0, 7.0), (240.0, 5.0), (360.0, 4.0))  # (from s, refill)
PHASE_WARNING = 10.0             # announce the next refill this many seconds ahead
LETTER_TIME = 1.5                # each letter adds this to the word timer (up to the refill)
OVERTIME_DPS = 8.0               # health lost per second while the word timer is empty
ATTACK_DAMAGE = 8.0
WORD_HEAL = 5.0
PRESSURE_FIRST = 30.0            # first "last place takes damage" tick
PRESSURE_EVERY = 20.0
PRESSURE_DAMAGE = 15.0
SPRINT_SECONDS = 120.0
# Bot skill = letters-per-second multiplier (a letter takes 1.0-1.8 s / speed, plus fumbles).
BOT_SPEEDS = {"easy": 0.45, "medium": 0.7, "hard": 1.0}
COUNTDOWN_SECONDS = 3.0
ATTACKER_MEMORY_SECONDS = 10.0
BROADCAST_HZ = 12
TARGET_MODES = ("random", "lowest", "attackers", "player")
BOT_NAMES = ["Ada", "Byte", "Cleo", "Dot", "Echo", "Fizz", "Gizmo", "Hex", "Ion"]

WAITING, ACTIVE, FINISHED = "WAITING", "ACTIVE", "FINISHED"
DEFAULT_PORT = 8765
MAX_PLAYERS = 10


# ----------------------------------------------------------------------------- data
@dataclass
class Player:
    id: str
    name: str
    is_bot: bool = False
    hp: float = HP_START
    fuse: float = 0.0              # word timer (survival)
    fuse_max: float = 0.0          # its value at the last refill (for the ring)
    place: int = 1                 # live standing
    last_word_at: float = 0.0      # sprint tie-break
    score: int = 0
    word_index: int = 0
    step_index: int = 0
    alive: bool = True
    ko_rank: int | None = None
    target_mode: str = "random"
    target_id: str | None = None
    detected_sign: str | None = None
    thumb: str | None = None
    skeleton: list | None = None
    attackers: dict = field(default_factory=dict)    # attacker id -> time of last hit
    letters_done: int = 0
    words_done: int = 0
    kos: int = 0
    connected: bool = True
    # bot-only
    next_action_at: float = 0.0
    bot_letter_time: tuple = (1.0, 1.8)
    pose_from: list | None = None
    pose_changed_at: float = 0.0


# ----------------------------------------------------------------------------- DB
WORD_STYLES = ("spell", "sign", "both")


def load_match_words(db_path=config.DB_PATH, limit=40, rng=None, style="spell") -> list:
    """One query per match: random words with their ordered sign sequences.
    style: "spell" = fingerspell (letters), "sign" = the word's ASL sign,
    "both" = spell it OR make its sign (only words that have a sign; "sign" key)."""
    conn = sqlite3.connect(db_path)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(prompts)")}
        if "sign_id" not in cols:
            style = "spell"                             # old database: letters only
        sign_col = "p.sign_id" if "sign_id" in cols else "NULL"
        only_signed = " AND p.sign_id IS NOT NULL" if style in ("sign", "both") else ""
        rows = conn.execute(
            f"SELECT p.prompt_id, p.prompt_text, {sign_col} FROM prompts p WHERE p.prompt_type = 'word'"
            f"{only_signed} ORDER BY RANDOM() LIMIT ?", (limit,)).fetchall()
        seqs: dict = {}
        if rows:
            ids = [r[0] for r in rows]
            q = ("SELECT prompt_id, sign_id FROM prompt_sequence WHERE prompt_id IN (%s) "
                 "ORDER BY prompt_id, step_index" % ",".join("?" * len(ids)))
            for pid, sign in conn.execute(q, ids):
                seqs.setdefault(pid, []).append(sign)
        from asl.db import alt_sign, word_sequence
        return [{"text": text, "seq": word_sequence(seqs.get(pid, list(text)), sid, style),
                 "sign": alt_sign(sid, style)} for pid, text, sid in rows]
    finally:
        conn.close()


def load_canonical_poses(db_path=config.DB_PATH) -> dict:
    """sign_id -> 21 (x, y) points from signs.canonical_landmarks (for bot hands)."""
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT sign_id, canonical_landmarks FROM signs").fetchall()
        conn.close()
    except sqlite3.Error:
        return {}
    out = {}
    for sid, js in rows:
        pts = json.loads(js)
        out[sid] = [[pts[i * 3], pts[i * 3 + 1]] for i in range(21)]
    return out


# ----------------------------------------------------------------------------- rules
class LetterCheck:
    """A plausibility check on letters sent over the network (the server only, not offline play).

    A client says "I signed this letter"; the server can't see the camera, but it does get the
    client's live classifier result (telemetry ``detected_sign``, 12 times a second). A plain
    letter counts only if that letter was seen in the last EVIDENCE seconds, and letters can't come
    faster than MIN_GAP apart. Steps the classifier can't confirm (J / Z, word signs) only get the
    speed limit; a finished word sign may send the word's remaining letters at once (BURST).
    This stops a script from scoring without signing; a deliberately rewritten client that fakes
    its telemetry too could still get past it."""

    EVIDENCE = 2.5       # seconds a seen letter stays valid
    MIN_GAP = 0.3        # fastest believable pace between two letters (s)
    BURST = 1.5          # after a word sign: the rest of the word may arrive within this

    def __init__(self):
        self.seen: dict = {}        # pid -> {label: last time seen}
        self.last: dict = {}        # pid -> time of the last accepted letter
        self.burst: dict = {}       # pid -> (word_index, until)

    def saw(self, pid, label, now) -> None:
        if isinstance(label, str) and 0 < len(label) <= MAX_LABEL:
            self.seen.setdefault(pid, {})[label] = now

    def allows(self, pid, step: str, word: dict, word_index: int, now: float, signed=None) -> bool:
        """May player ``pid`` validate ``step`` of ``word`` now? ``signed``: the word sign the client
        says it just finished (word signs aren't in the letter classifier's telemetry)."""
        burst = self.burst.get(pid)
        if burst and burst[0] == word_index and now <= burst[1]:
            return True                                    # the rest of a word finished by its sign
        if now - self.last.get(pid, -1e9) < self.MIN_GAP:
            return False                                   # faster than anyone signs
        if signed is not None and signed in (word.get("sign"), step):
            if signed == word.get("sign"):
                self.burst[pid] = (word_index, now + self.BURST)
            return True
        if len(step) > 1:
            return False                                   # a word-sign step needs its sign
        if step in ("J", "Z"):
            return True                                    # moving letters: the pace limit only
        return self.seen.get(pid, {}).get(step, -1e9) >= now - self.EVIDENCE

    def accepted(self, pid, now) -> None:
        self.last[pid] = now

    def forget(self, pid) -> None:
        for d in (self.seen, self.last, self.burst):
            d.pop(pid, None)


MAX_LABEL = 24          # longest detected-sign label a client may report


class Room:
    """All match rules. Pure logic: every method takes ``now`` (seconds), so tests
    can drive time deterministically. Not thread-safe - the server calls it from
    one asyncio task."""

    def __init__(self, words_provider=load_match_words, poses=None, bots=0, bot_speed=0.7,
                 rng=None, countdown=COUNTDOWN_SECONDS, mode=SURVIVAL, duration=SPRINT_SECONDS,
                 word_style="spell"):
        self.mode = mode if mode in MATCH_MODES else SURVIVAL
        self.word_style = word_style if word_style in WORD_STYLES else "spell"
        self.duration = float(duration)
        self.next_pressure_at = 0.0
        self.phase_index = 0
        self._announced: set = set()
        self.words_provider = words_provider
        self.poses = poses if poses is not None else {}
        self.rng = rng or random.Random()
        self.countdown = countdown
        self.state = WAITING
        self.players: dict[str, Player] = {}
        self.words: list = []
        self.started_at = 0.0
        self.countdown_until = 0.0
        self.finished_at = 0.0
        self.winner_id: str | None = None
        self.match_no = 0
        self.events: list = []
        self._event_seq = 0
        self._next_id = 1
        self.bot_speed = bot_speed
        for i in range(max(0, min(9, bots))):
            self.add_player(f"Bot {BOT_NAMES[i]}", is_bot=True)

    # -- players
    def add_player(self, name: str, is_bot=False) -> Player:
        pid = f"p{self._next_id}"
        self._next_id += 1
        p = Player(pid, (name or pid)[:16], is_bot=is_bot)
        if is_bot:
            lo, hi = 1.0 / self.bot_speed, 1.8 / self.bot_speed
            p.bot_letter_time = (lo, hi)
            p.target_mode = self.rng.choice(("random", "lowest", "attackers"))
        if self.state == ACTIVE:          # late joiners spectate until the next match
            p.alive, p.hp = False, 0.0
        self.players[pid] = p
        return p

    def remove_player(self, pid: str, now: float) -> None:
        p = self.players.get(pid)
        if p is None:
            return
        p.connected = False
        if self.state == ACTIVE and p.alive:
            self._ko(p, now, by=None)
        if self.state != ACTIVE:
            del self.players[pid]

    def humans(self) -> list:
        return [p for p in self.players.values() if not p.is_bot and p.connected]

    def alive_players(self) -> list:
        return [p for p in self.players.values() if p.alive]

    # -- events
    def _event(self, **ev) -> None:
        self._event_seq += 1
        ev["seq"] = self._event_seq
        self.events.append(ev)
        if len(self.events) > 64:
            self.events = self.events[-64:]

    # -- settings
    def configure(self, mode=None, duration=None, word_style=None) -> bool:
        """Change the match mode between matches (not while one is running)."""
        if self.state == ACTIVE:
            return False
        if mode in MATCH_MODES:
            self.mode = mode
        if word_style in WORD_STYLES:
            self.word_style = word_style
        if duration:
            self.duration = float(max(30.0, min(600.0, duration)))
        return True

    def settings_label(self) -> str:
        words = {"spell": "", "sign": "  |  ASL signs", "both": "  |  spell or sign"}[self.word_style]
        if self.mode == SPRINT:
            m = self.duration / 60
            return f"Sprint {m:g} min{words}"
        return f"Survival{words}"

    def _load_words(self) -> list:
        try:
            return self.words_provider(style=self.word_style)
        except TypeError:                     # a provider that takes no style (tests)
            return self.words_provider()

    # -- clocks
    def elapsed(self, now: float) -> float:
        """Seconds since GO (0 during the countdown)."""
        return max(0.0, now - self.countdown_until) if self.state != WAITING else 0.0

    def word_time(self, now: float) -> float:
        t, cur = self.elapsed(now), WORD_TIME_PHASES[0][1]
        for start, refill in WORD_TIME_PHASES:
            if t >= start:
                cur = refill
        return cur

    def next_phase(self, now: float):
        """(seconds until the refill shrinks, new refill) or None in the last phase."""
        t = self.elapsed(now)
        for start, refill in WORD_TIME_PHASES:
            if start > t:
                return start - t, refill
        return None

    def time_left(self, now: float) -> float:
        if self.mode != SPRINT or self.state == WAITING:
            return 0.0
        end = self.finished_at if self.state == FINISHED else now
        return max(0.0, self.duration - max(0.0, end - self.countdown_until))

    def standings(self, players=None) -> list:
        """Best first. Survival: alive first, then words, letters, health.
        Sprint: words, letters, who got there first."""
        ps = list(players if players is not None else self.players.values())
        if self.mode == SPRINT:
            return sorted(ps, key=lambda p: (-p.words_done, -p.letters_done, p.last_word_at, p.id))
        return sorted(ps, key=lambda p: (not p.alive, p.ko_rank or 0, -p.words_done,
                                         -p.letters_done, -p.hp, p.id))

    def last_place(self) -> list:
        """Alive players tied for last (empty if everyone is level)."""
        alive = self.alive_players()
        if len(alive) < 2:
            return []
        key = lambda p: (p.words_done, p.letters_done)   # noqa: E731
        low = min(key(p) for p in alive)
        lows = [p for p in alive if key(p) == low]
        return [] if len(lows) == len(alive) else lows

    # -- match flow
    def start(self, now: float) -> bool:
        if self.state == ACTIVE:
            return False
        self.players = {k: p for k, p in self.players.items() if p.connected}
        self.words = self._load_words() or [{"text": "ASL", "seq": ["A", "S", "L"]}]
        self.match_no += 1
        self.state = ACTIVE
        self.started_at = now
        self.countdown_until = now + self.countdown
        self.winner_id = None
        self.next_pressure_at = self.countdown_until + PRESSURE_FIRST
        self.phase_index = 0
        self._announced = set()
        for p in self.players.values():
            p.hp, p.score, p.word_index, p.step_index = HP_START, 0, 0, 0
            p.fuse = p.fuse_max = WORD_TIME_PHASES[0][1]
            p.place, p.last_word_at = 1, 0.0
            p.alive, p.ko_rank, p.target_id = True, None, None
            p.attackers.clear()
            p.letters_done = p.words_done = p.kos = 0
            if p.is_bot:
                p.next_action_at = self.countdown_until + self.rng.uniform(*p.bot_letter_time)
        for p in self.players.values():
            p.target_id = self.resolve_target(p, now)
        self._event(type="start", match=self.match_no, countdown=self.countdown, mode=self.mode)
        return True

    def in_countdown(self, now) -> bool:
        return self.state == ACTIVE and now < self.countdown_until

    def word_for(self, p: Player) -> dict:
        return self.words[p.word_index % len(self.words)] if self.words else {"text": "", "seq": []}

    def submit_letter(self, pid: str, word_index: int, step_index: int, now: float) -> bool:
        """A player validated a letter. Rejected unless it is exactly the expected one."""
        p = self.players.get(pid)
        if (p is None or self.state != ACTIVE or not p.alive or self.in_countdown(now)
                or word_index != p.word_index or step_index != p.step_index):
            return False
        word = self.word_for(p)
        refill = self.word_time(now)
        p.step_index += 1
        p.letters_done += 1
        p.score += 10
        if self.mode == SURVIVAL:
            p.fuse = min(max(p.fuse, 0.0) + LETTER_TIME, max(p.fuse, refill))
        if p.step_index >= len(word["seq"]):
            p.score += 50 + 10 * len(word["seq"])
            p.words_done += 1
            p.word_index += 1
            p.step_index = 0
            p.last_word_at = now
            self._event(type="word", player=p.id, words=p.words_done)
            if self.mode == SURVIVAL:
                p.fuse = p.fuse_max = refill
                p.hp = min(HP_START, p.hp + WORD_HEAL)
                self._attack(p, now)
        self._update_places(now)
        return True

    def _attack(self, attacker: Player, now: float) -> None:
        target = self.players.get(self.resolve_target(attacker, now) or "")
        if target is None or not target.alive:
            return
        target.attackers[attacker.id] = now
        self._event(type="attack", **{"from": attacker.id}, to=target.id, damage=ATTACK_DAMAGE)
        self._damage(target, ATTACK_DAMAGE, now, by=attacker)
        if attacker.target_mode == "random":      # Tetris 99: random re-rolls after an attack
            attacker.target_id = None
        attacker.target_id = self.resolve_target(attacker, now)

    def set_target(self, pid: str, mode: str | None = None, target_id: str | None = None,
                   now: float = 0.0) -> None:
        p = self.players.get(pid)
        if p is None:
            return
        if target_id:
            mode = "player"
        if mode in TARGET_MODES:
            p.target_mode = mode
        p.target_id = target_id if mode == "player" else None
        p.target_id = self.resolve_target(p, now)

    def resolve_target(self, p: Player, now: float) -> str | None:
        others = [o for o in self.players.values() if o.alive and o.id != p.id]
        if not others:
            return None
        ids = {o.id for o in others}
        if p.target_mode == "player" and p.target_id in ids:
            return p.target_id
        if p.target_mode == "lowest":
            return min(others, key=lambda o: (o.hp, o.id)).id
        if p.target_mode == "attackers":
            recent = [(t, a) for a, t in p.attackers.items()
                      if a in ids and now - t <= ATTACKER_MEMORY_SECONDS]
            if recent:
                return max(recent)[1]
        if p.target_id in ids:                     # random: sticky until it dies
            return p.target_id
        return self.rng.choice(sorted(ids))

    def _update_places(self, now: float) -> None:
        """Recompute live standings; announce when someone climbs past others."""
        before = {p.id: p.place for p in self.players.values()}
        # live places: level players share a place (1 + how many are strictly ahead)
        key = (lambda p: (p.words_done, p.letters_done)) if self.mode == SPRINT else             (lambda p: (p.alive, -(p.ko_rank or 0), p.words_done, p.letters_done))
        keys = {p.id: key(p) for p in self.players.values()}
        for p in self.players.values():
            p.place = 1 + sum(1 for k in keys.values() if k > keys[p.id])
        for p in self.players.values():
            if not p.alive or p.id not in before:
                continue
            # passed = was ahead of p (or level with p, once both had started) and is now behind
            passed = [o.id for o in self.players.values()
                      if o.id != p.id and o.alive and o.id in before and o.place > p.place
                      and (before[o.id] < before[p.id]
                           or (before[o.id] == before[p.id] and o.letters_done > 0))]
            if passed:
                self._event(type="overtake", player=p.id, place=p.place, passed=passed)

    def _damage(self, p: Player, amount: float, now: float, by: Player | None = None) -> None:
        p.hp -= amount
        if p.hp <= 0:
            self._ko(p, now, by)

    def _ko(self, p: Player, now: float, by: Player | None) -> None:
        if not p.alive:
            return
        p.ko_rank = len(self.alive_players())       # placing = survivors incl. this one
        p.alive, p.hp = False, 0.0
        if by is not None:
            by.kos += 1
            by.score += 100
        self._event(type="ko", player=p.id, by=by.id if by else None, rank=p.ko_rank)

    def tick(self, now: float, dt: float) -> None:
        """Advance the match by dt seconds (timers, pressure, bots, KOs, end of match)."""
        if self.state != ACTIVE:
            return
        for p in self.players.values():
            if p.is_bot:
                self._animate_bot(p, now)
        if self.in_countdown(now):
            return
        if self.mode == SURVIVAL:
            self._tick_survival(now, dt)
        for p in list(self.players.values()):
            if p.is_bot and p.alive and now >= p.next_action_at and self.state == ACTIVE:
                self._bot_act(p, now)
        for p in self.alive_players():
            p.target_id = self.resolve_target(p, now)
        self._update_places(now)
        if self.mode == SPRINT:
            if self.elapsed(now) >= self.duration:
                self._finish(now)
            return
        alive = self.alive_players()
        if len(alive) <= 1 and (len(self.players) > 1 or not alive):
            self._finish(now)

    def _tick_survival(self, now: float, dt: float) -> None:
        # refill shrinks: announce ahead, then when it happens
        nxt = self.next_phase(now)
        idx = sum(1 for start, _ in WORD_TIME_PHASES if self.elapsed(now) >= start) - 1
        if idx != self.phase_index:
            self.phase_index = idx
            self._event(type="phase", word_time=self.word_time(now))
        elif nxt and nxt[0] <= PHASE_WARNING and (idx + 1) not in self._announced:
            self._announced.add(idx + 1)
            self._event(type="phase_soon", phase=idx + 1, word_time=nxt[1], seconds=PHASE_WARNING)
        for p in self.alive_players():
            if p.fuse > 0:
                p.fuse = max(0.0, p.fuse - dt)
            else:                                   # overtime: bleed, never instant death
                self._damage(p, OVERTIME_DPS * dt, now)
        if now >= self.next_pressure_at:
            self.next_pressure_at += PRESSURE_EVERY
            losers = self.last_place()
            if losers:
                self._event(type="pressure", players=[p.id for p in losers], damage=PRESSURE_DAMAGE)
                for p in losers:
                    self._damage(p, PRESSURE_DAMAGE, now)

    def _finish(self, now: float) -> None:
        self.state = FINISHED
        self.finished_at = now
        ranked = self.standings()
        if self.mode == SPRINT:
            for i, p in enumerate(ranked, start=1):
                p.ko_rank = p.place = i
            self.winner_id = ranked[0].id if ranked else None
        else:
            alive = self.alive_players()
            if alive:
                alive[0].ko_rank = alive[0].place = 1
                self.winner_id = alive[0].id
        self._event(type="finish", winner=self.winner_id)

    # -- bots
    def _bot_act(self, p: Player, now: float) -> None:
        self.submit_letter(p.id, p.word_index, p.step_index, now)
        delay = self.rng.uniform(*p.bot_letter_time)
        if self.rng.random() < 0.12:              # occasional fumble
            delay += self.rng.uniform(1.0, 2.5)
        p.next_action_at = now + delay
        p.pose_changed_at = now

    def _animate_bot(self, p: Player, now: float) -> None:
        """21-point skeleton morphing into the bot's current target letter."""
        if not p.alive:
            return
        seq = self.word_for(p)["seq"]
        letter = seq[p.step_index] if seq and p.step_index < len(seq) else "A"
        target = self.poses.get(letter)
        if target is None:
            p.skeleton = None
            return
        if p.pose_from is None:
            p.pose_from = target
        k = min(1.0, (now - p.pose_changed_at) / 0.35)
        k = k * k * (3 - 2 * k)                    # smoothstep
        wob = 0.03 * math.sin(now * 3.1 + hash(p.id) % 7)
        pts = [[(1 - k) * a[0] + k * b[0] + wob, (1 - k) * a[1] + k * b[1] + 0.5 * wob]
               for a, b in zip(p.pose_from, target)]
        if k >= 1.0:
            p.pose_from = target
        p.skeleton = [[round(x, 3), round(y, 3)] for x, y in pts]
        p.detected_sign = letter if k > 0.8 else None

    # -- snapshot
    def snapshot(self, now: float, include_thumbs=True) -> dict:
        players = []
        for p in self.players.values():
            word = self.word_for(p) if self.words else {"text": "", "seq": []}
            players.append({
                "player_id": p.id, "name": p.name, "is_bot": p.is_bot,
                "hp": round(max(p.hp, 0.0), 2), "score": p.score, "alive": p.alive,
                "fuse": round(p.fuse, 2), "fuse_max": p.fuse_max, "place": p.place,
                "letters_done": p.letters_done,
                "ko_rank": p.ko_rank, "word_index": p.word_index, "step_index": p.step_index,
                "current_word": word["text"], "sequence": word["seq"], "sign": word.get("sign"),
                "detected_sign": p.detected_sign, "target_id": p.target_id,
                "target_mode": p.target_mode, "kos": p.kos, "words_done": p.words_done,
                "thumb": p.thumb if include_thumbs else None, "skeleton": p.skeleton,
                "connected": p.connected,
            })
        nxt = self.next_phase(now) if self.state == ACTIVE else None
        active = self.state == ACTIVE and not self.in_countdown(now)
        return {"type": "room", "state": self.state, "match": self.match_no,
                "mode": self.mode, "duration": self.duration, "label": self.settings_label(),
                "word_style": self.word_style,
                "elapsed": round(self.elapsed(now), 2), "time_left": round(self.time_left(now), 2),
                "word_time": self.word_time(now),
                "next_phase": [round(nxt[0], 2), nxt[1]] if nxt else None,
                "pressure_in": round(max(0.0, self.next_pressure_at - now), 2)
                if active and self.mode == SURVIVAL else None,
                "last_place": [p.id for p in self.last_place()] if self.mode == SURVIVAL else [],
                "countdown": round(max(0.0, self.countdown_until - now), 2) if self.state == ACTIVE else 0,
                "winner_id": self.winner_id, "alive_count": len(self.alive_players()),
                "total": len(self.players), "players": players, "events": list(self.events),
                "rules": {"hp_start": HP_START, "letter_time": LETTER_TIME, "overtime": OVERTIME_DPS,
                          "attack": ATTACK_DAMAGE, "heal": WORD_HEAL, "pressure": PRESSURE_DAMAGE,
                          "pressure_every": PRESSURE_EVERY}}


# ----------------------------------------------------------------------------- network
class GameServer:
    def __init__(self, room: Room, host="0.0.0.0", port=DEFAULT_PORT, verbose=True,
                 name=None, check_letters=True):
        self.room, self.host, self.port, self.verbose = room, host, port, verbose
        self.name = (name or f"{socket.gethostname()}'s game")[:32]
        self.server_id = uuid.uuid4().hex[:12]
        self.clients: dict = {}            # websocket -> player_id
        self.check = LetterCheck() if check_letters else None
        self._server = None

    def describe(self) -> dict:
        r = self.room
        return {"game": "signoff", "v": 1, "id": self.server_id, "name": self.name,
                "port": self.port, "state": r.state, "humans": len(r.humans()),
                "bots": sum(p.is_bot for p in r.players.values()),
                "total": len(r.players), "max": MAX_PLAYERS, "mode": r.mode,
                "label": r.settings_label()}

    def log(self, *a):
        if self.verbose:
            print("[server]", *a, flush=True)

    async def handler(self, ws):
        pid = None
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                now = time.monotonic()
                kind = msg.get("type")
                if kind == "hello" and pid is None:
                    p = self.room.add_player(str(msg.get("name", "")))
                    pid = p.id
                    self.clients[ws] = pid
                    await ws.send(json.dumps({"type": "welcome", "player_id": pid}))
                    self.log(f"{p.name} joined as {pid} ({len(self.room.humans())} human(s))")
                elif kind == "info":               # LAN-scan probe: describe this server, join nothing
                    await ws.send(json.dumps({"type": "info", **self.describe()}))
                elif pid is None:
                    continue
                elif kind == "telemetry":
                    p = self.room.players.get(pid)
                    if p:
                        label = msg.get("detected_sign")
                        p.detected_sign = label if isinstance(label, str) and len(label) <= MAX_LABEL else None
                        if self.check is not None:
                            self.check.saw(pid, p.detected_sign, now)
                        if isinstance(msg.get("thumb"), str) and len(msg["thumb"]) < 200_000:
                            p.thumb = msg["thumb"]
                        if msg.get("name"):
                            p.name = str(msg["name"])[:16]
                elif kind == "letter":
                    self.letter(pid, msg, now)
                elif kind == "target":
                    self.room.set_target(pid, msg.get("mode"), msg.get("target_id"), now)
                elif kind == "start":
                    if self.room.start(now):
                        self.log(f"match {self.room.match_no} started with {len(self.room.players)} players")
        except Exception as exc:  # noqa: BLE001 - one bad client must not stop the server
            self.log(f"client error: {exc!r}")
        finally:
            self.clients.pop(ws, None)
            if pid and self.check is not None:
                self.check.forget(pid)
            if pid:
                self.room.remove_player(pid, time.monotonic())
                self.log(f"{pid} left")

    def letter(self, pid, msg: dict, now: float) -> bool:
        """A client validated a letter: checked (LetterCheck) before the room scores it."""
        try:
            w, i = int(msg.get("word_index", -1)), int(msg.get("step_index", -1))
        except (TypeError, ValueError):
            return False
        p = self.room.players.get(pid)
        if p is None or w != p.word_index or i != p.step_index:
            return False
        if self.check is not None:
            word = self.room.word_for(p)
            seq = word.get("seq") or []
            step = str(seq[i]) if 0 <= i < len(seq) else ""
            signed = msg.get("signed") if isinstance(msg.get("signed"), str) else None
            if not self.check.allows(pid, step, word, w, now, signed):
                return False
        ok = self.room.submit_letter(pid, w, i, now)
        if ok and self.check is not None:
            self.check.accepted(pid, now)
        return ok

    async def game_loop(self):
        last = time.monotonic()
        tick = 0
        while True:
            await asyncio.sleep(1.0 / BROADCAST_HZ)
            tick += 1
            now = time.monotonic()
            prev_state = self.room.state
            self.room.tick(now, now - last)
            last = now
            if prev_state == ACTIVE and self.room.state == FINISHED:
                w = self.room.players.get(self.room.winner_id or "")
                self.log(f"match {self.room.match_no} finished - winner: {w.name if w else 'nobody'}")
            if not self.clients:
                continue
            # Thumbnails are by far the biggest part of a snapshot, so they ride along on
            # every other tick (6 Hz); network_client keeps the last one in between.
            data = json.dumps(self.room.snapshot(now, include_thumbs=(tick % 2 == 0)))
            await asyncio.gather(*(self._send(ws, data) for ws in list(self.clients)),
                                 return_exceptions=True)

    @staticmethod
    async def _send(ws, data):
        try:
            await ws.send(data)
        except Exception:  # noqa: BLE001 - disconnects are handled in handler()
            pass

    async def serve(self, ready: asyncio.Event | None = None):
        from websockets.asyncio.server import serve
        async with serve(self.handler, self.host, self.port, max_size=2 ** 22) as server:
            self._server = server
            self.port = server.sockets[0].getsockname()[1]
            self.log(f"listening on ws://{self.host}:{self.port}  "
                     f"(bots: {sum(p.is_bot for p in self.room.players.values())})")
            if ready is not None:
                ready.set()
            await self.game_loop()


def room_code() -> str:
    """The code friends type to join a server on this machine."""
    from network.client import room_code as encode
    return encode(lan_ip())


def lan_ip() -> str:
    """This machine's LAN address (what the room code encodes); 127.0.0.1 if offline."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))      # no packet is sent; just picks the route
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class BackgroundServer:
    """Run a GameServer in a daemon thread (used by the menu's "Host game").

        srv = BackgroundServer(bots=3, name="Ana's room").start()
        url = srv.url            # ws://127.0.0.1:8765 for the host's own client
        ...
        srv.stop()
    """

    def __init__(self, bots=0, bot_speed=None, port=DEFAULT_PORT, name=None, host="0.0.0.0",
                 verbose=True, room=None, mode=SURVIVAL, duration=SPRINT_SECONDS, word_style="spell"):
        bot_speed = BOT_SPEEDS["medium"] if bot_speed is None else bot_speed
        self.room = room or Room(bots=bots, bot_speed=bot_speed, poses=load_canonical_poses(),
                                 mode=mode, duration=duration, word_style=word_style)
        self.gs = GameServer(self.room, host, port, verbose=verbose, name=name)
        self.error: str | None = None
        self._ready = threading.Event()
        self._loop = None
        self._task = None
        self._thread = None

    @property
    def port(self) -> int:
        return self.gs.port

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.gs.port}"

    def start(self, timeout=10.0) -> "BackgroundServer":
        def runner():
            self._loop = asyncio.new_event_loop()

            async def go():
                ev = asyncio.Event()
                self._task = asyncio.create_task(self.gs.serve(ev))
                waiter = asyncio.create_task(ev.wait())
                await asyncio.wait({self._task, waiter}, return_when=asyncio.FIRST_COMPLETED)
                waiter.cancel()
                self._ready.set()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            try:
                self._loop.run_until_complete(go())
            except Exception as exc:  # noqa: BLE001 - e.g. port already in use
                self.error = str(exc)
            finally:
                self._ready.set()
                self._loop.close()

        self._thread = threading.Thread(target=runner, daemon=True, name="game-server")
        self._thread.start()
        self._ready.wait(timeout)
        if self._task is not None and self._task.done() and not self._task.cancelled():
            exc = self._task.exception()
            self.error = self.error or (str(exc) if exc else None)
        return self

    def stop(self, timeout=3.0) -> None:
        if self._loop is not None and self._task is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._task.cancel)
            except RuntimeError:
                pass
        if self._thread:
            self._thread.join(timeout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--name", default=None, help="room name shown to players")
    ap.add_argument("--bots", type=int, default=0, choices=range(0, 10), metavar="0-9")
    ap.add_argument("--difficulty", choices=list(BOT_SPEEDS), default="medium", help="bot skill")
    ap.add_argument("--bot-speed", type=float, default=None, help="override: >1 = faster bots")
    ap.add_argument("--mode", choices=MATCH_MODES, default=SURVIVAL,
                    help="survival: last one standing | sprint: most words in --minutes")
    ap.add_argument("--minutes", type=float, default=SPRINT_SECONDS / 60, help="sprint length")
    ap.add_argument("--words", choices=WORD_STYLES, default="spell",
                    help="spell: fingerspell words | sign: make each word's ASL sign | "
                         "both: spell it or sign it")
    args = ap.parse_args()
    from asl import init_db
    if not config.DB_PATH.exists():
        init_db.create()
    else:
        conn = sqlite3.connect(config.DB_PATH)
        if not init_db.is_current(conn):
            init_db.create(quiet=True)
        conn.close()
    speed = args.bot_speed if args.bot_speed is not None else BOT_SPEEDS[args.difficulty]
    room = Room(bots=args.bots, bot_speed=speed, poses=load_canonical_poses(),
                mode=args.mode, duration=args.minutes * 60, word_style=args.words)
    try:
        code = room_code()
        print(f"Room code: {code}   (friends: Play Multiplayer > Join a game > type {code})")
        if args.port != DEFAULT_PORT:
            print(f"Non-default port: friends join with ws://{lan_ip()}:{args.port} instead")
        asyncio.run(GameServer(room, args.host, args.port, name=args.name).serve())
    except KeyboardInterrupt:
        print("\nserver stopped")


if __name__ == "__main__":
    main()
