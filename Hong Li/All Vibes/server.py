"""Localhost Battle Royale server for the ASL game.

    python server.py                 # ws://0.0.0.0:8765, humans only
    python server.py --bots 5        # add 5 simulated opponents (0-9)
    python server.py --bots 9 --bot-speed 1.5   # faster bots
    python server.py --name "Ana's room"        # name shown in the LAN server browser

Rules (Tetris 99 style, survival time = HP):
  * everyone starts with 20.0 s of HP, draining 1.0 s every second;
  * each validated letter +0.5 s; each completed word +4.0 s AND a 2.5 s
    attack on your current target;
  * at 0.0 s you are KO'd (alive=False, ko_rank = your final placing);
    the last survivor wins (rank 1).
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

LAN discovery (UDP, port 8766): a client broadcasts DISCOVERY_QUERY; every server
on the network replies with a small JSON description (name, port, players, state)
so the menu can list open games. Only the host needs inbound firewall access.
"""
from __future__ import annotations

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

HP_START = 20.0
HP_DRAIN_PER_SEC = 1.0
LETTER_BONUS = 0.5
WORD_BONUS = 4.0
ATTACK_DAMAGE = 2.5
COUNTDOWN_SECONDS = 3.0
ATTACKER_MEMORY_SECONDS = 10.0
BROADCAST_HZ = 12
TARGET_MODES = ("random", "lowest", "attackers", "player")
BOT_NAMES = ["Ada", "Byte", "Cleo", "Dot", "Echo", "Fizz", "Gizmo", "Hex", "Ion"]

WAITING, ACTIVE, FINISHED = "WAITING", "ACTIVE", "FINISHED"
DEFAULT_PORT = 8765
DISCOVERY_PORT = 8766
DISCOVERY_QUERY = b"SIGNOFF_DISCOVER_V1"
MAX_PLAYERS = 10


# ----------------------------------------------------------------------------- data
@dataclass
class Player:
    id: str
    name: str
    is_bot: bool = False
    hp: float = HP_START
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
def load_match_words(db_path=config.DB_PATH, limit=40, rng=None) -> list:
    """One query per match: random words with their ordered sign sequences."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT p.prompt_id, p.prompt_text FROM prompts p WHERE p.prompt_type = 'word' "
            "ORDER BY RANDOM() LIMIT ?", (limit,)).fetchall()
        seqs: dict = {}
        if rows:
            ids = [r[0] for r in rows]
            q = ("SELECT prompt_id, sign_id FROM prompt_sequence WHERE prompt_id IN (%s) "
                 "ORDER BY prompt_id, step_index" % ",".join("?" * len(ids)))
            for pid, sign in conn.execute(q, ids):
                seqs.setdefault(pid, []).append(sign)
        return [{"text": text, "seq": seqs.get(pid, list(text))} for pid, text in rows]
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
class Room:
    """All match rules. Pure logic: every method takes ``now`` (seconds), so tests
    can drive time deterministically. Not thread-safe - the server calls it from
    one asyncio task."""

    def __init__(self, words_provider=load_match_words, poses=None, bots=0, bot_speed=1.0,
                 rng=None, countdown=COUNTDOWN_SECONDS):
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

    # -- match flow
    def start(self, now: float) -> bool:
        if self.state == ACTIVE:
            return False
        self.players = {k: p for k, p in self.players.items() if p.connected}
        self.words = self.words_provider() or [{"text": "ASL", "seq": ["A", "S", "L"]}]
        self.match_no += 1
        self.state = ACTIVE
        self.started_at = now
        self.countdown_until = now + self.countdown
        self.winner_id = None
        for p in self.players.values():
            p.hp, p.score, p.word_index, p.step_index = HP_START, 0, 0, 0
            p.alive, p.ko_rank, p.target_id = True, None, None
            p.attackers.clear()
            p.letters_done = p.words_done = p.kos = 0
            if p.is_bot:
                p.next_action_at = self.countdown_until + self.rng.uniform(*p.bot_letter_time)
        for p in self.players.values():
            p.target_id = self.resolve_target(p, now)
        self._event(type="start", match=self.match_no, countdown=self.countdown)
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
        p.step_index += 1
        p.letters_done += 1
        p.hp += LETTER_BONUS
        p.score += 10
        if p.step_index >= len(word["seq"]):
            p.hp += WORD_BONUS
            p.score += 50 + 10 * len(word["seq"])
            p.words_done += 1
            p.word_index += 1
            p.step_index = 0
            self._attack(p, now)
        return True

    def _attack(self, attacker: Player, now: float) -> None:
        target = self.players.get(self.resolve_target(attacker, now) or "")
        if target is None or not target.alive:
            return
        target.hp -= ATTACK_DAMAGE
        target.attackers[attacker.id] = now
        self._event(type="attack", **{"from": attacker.id}, to=target.id, damage=ATTACK_DAMAGE)
        if target.hp <= 0:
            self._ko(target, now, by=attacker)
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
        """Advance the match by dt seconds (HP drain, bots, KOs, end of match)."""
        if self.state != ACTIVE:
            return
        for p in self.players.values():
            if p.is_bot:
                self._animate_bot(p, now)
        if self.in_countdown(now):
            return
        for p in self.players.values():
            if p.alive:
                p.hp -= HP_DRAIN_PER_SEC * dt
        for p in sorted(self.alive_players(), key=lambda p: p.hp):
            if p.hp <= 0:
                self._ko(p, now, by=None)
        for p in list(self.players.values()):
            if p.is_bot and p.alive and now >= p.next_action_at:
                self._bot_act(p, now)
        for p in self.alive_players():
            p.target_id = self.resolve_target(p, now)
        alive = self.alive_players()
        if len(alive) <= 1 and (len(self.players) > 1 or not alive):
            if alive:
                alive[0].ko_rank = 1
                self.winner_id = alive[0].id
            self.state = FINISHED
            self.finished_at = now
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
                "ko_rank": p.ko_rank, "word_index": p.word_index, "step_index": p.step_index,
                "current_word": word["text"], "sequence": word["seq"],
                "detected_sign": p.detected_sign, "target_id": p.target_id,
                "target_mode": p.target_mode, "kos": p.kos, "words_done": p.words_done,
                "thumb": p.thumb if include_thumbs else None, "skeleton": p.skeleton,
                "connected": p.connected,
            })
        return {"type": "room", "state": self.state, "match": self.match_no,
                "countdown": round(max(0.0, self.countdown_until - now), 2) if self.state == ACTIVE else 0,
                "winner_id": self.winner_id, "alive_count": len(self.alive_players()),
                "total": len(self.players), "players": players, "events": list(self.events),
                "rules": {"hp_start": HP_START, "drain": HP_DRAIN_PER_SEC, "letter": LETTER_BONUS,
                          "word": WORD_BONUS, "attack": ATTACK_DAMAGE}}


# ----------------------------------------------------------------------------- network
class _DiscoveryProtocol(asyncio.DatagramProtocol):
    """Answers LAN discovery broadcasts with this server's description."""

    def __init__(self, server: "GameServer"):
        self.server = server
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        if data.strip() == DISCOVERY_QUERY and self.transport is not None:
            self.transport.sendto(json.dumps(self.server.describe()).encode(), addr)


class GameServer:
    def __init__(self, room: Room, host="0.0.0.0", port=DEFAULT_PORT, verbose=True,
                 name=None, discovery_port: int | None = DISCOVERY_PORT):
        self.room, self.host, self.port, self.verbose = room, host, port, verbose
        self.name = (name or f"{socket.gethostname()}'s game")[:32]
        self.server_id = uuid.uuid4().hex[:12]
        self.discovery_port = discovery_port      # None = don't answer discovery
        self.clients: dict = {}            # websocket -> player_id
        self._server = None
        self._discovery = None

    def describe(self) -> dict:
        r = self.room
        return {"game": "signoff", "v": 1, "id": self.server_id, "name": self.name,
                "port": self.port, "state": r.state, "humans": len(r.humans()),
                "bots": sum(p.is_bot for p in r.players.values()),
                "total": len(r.players), "max": MAX_PLAYERS}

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
                elif pid is None:
                    continue
                elif kind == "telemetry":
                    p = self.room.players.get(pid)
                    if p:
                        p.detected_sign = msg.get("detected_sign")
                        if isinstance(msg.get("thumb"), str) and len(msg["thumb"]) < 200_000:
                            p.thumb = msg["thumb"]
                        if msg.get("name"):
                            p.name = str(msg["name"])[:16]
                elif kind == "letter":
                    self.room.submit_letter(pid, int(msg.get("word_index", -1)),
                                            int(msg.get("step_index", -1)), now)
                elif kind == "target":
                    self.room.set_target(pid, msg.get("mode"), msg.get("target_id"), now)
                elif kind == "start":
                    if self.room.start(now):
                        self.log(f"match {self.room.match_no} started with {len(self.room.players)} players")
        except Exception as exc:  # noqa: BLE001 - one bad client must not stop the server
            self.log(f"client error: {exc!r}")
        finally:
            self.clients.pop(ws, None)
            if pid:
                self.room.remove_player(pid, time.monotonic())
                self.log(f"{pid} left")

    async def game_loop(self):
        last = time.monotonic()
        while True:
            await asyncio.sleep(1.0 / BROADCAST_HZ)
            now = time.monotonic()
            prev_state = self.room.state
            self.room.tick(now, now - last)
            last = now
            if prev_state == ACTIVE and self.room.state == FINISHED:
                w = self.room.players.get(self.room.winner_id or "")
                self.log(f"match {self.room.match_no} finished - winner: {w.name if w else 'nobody'}")
            if not self.clients:
                continue
            data = json.dumps(self.room.snapshot(now))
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
            if self.discovery_port is not None:
                try:
                    transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                        lambda: _DiscoveryProtocol(self), local_addr=("0.0.0.0", self.discovery_port),
                        allow_broadcast=True)
                    self._discovery = transport
                    self.discovery_port = transport.get_extra_info("sockname")[1]
                    self.log(f"LAN discovery on udp/{self.discovery_port} as \"{self.name}\"")
                except OSError as exc:
                    self.log(f"LAN discovery unavailable ({exc}); players can still join by IP")
            if ready is not None:
                ready.set()
            try:
                await self.game_loop()
            finally:
                if self._discovery is not None:
                    self._discovery.close()


def lan_ip() -> str:
    """This machine's LAN address (what friends type to join); 127.0.0.1 if offline."""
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

    def __init__(self, bots=0, bot_speed=1.0, port=DEFAULT_PORT, name=None, host="0.0.0.0",
                 discovery_port=DISCOVERY_PORT, verbose=True, room=None):
        self.room = room or Room(bots=bots, bot_speed=bot_speed, poses=load_canonical_poses())
        self.gs = GameServer(self.room, host, port, verbose=verbose, name=name,
                             discovery_port=discovery_port)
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
    ap.add_argument("--name", default=None, help="room name shown in the LAN server list")
    ap.add_argument("--no-discovery", action="store_true", help="don't answer LAN discovery")
    ap.add_argument("--bots", type=int, default=0, choices=range(0, 10), metavar="0-9")
    ap.add_argument("--bot-speed", type=float, default=1.0, help=">1 = faster bots")
    args = ap.parse_args()
    if not config.DB_PATH.exists():
        import init_db
        init_db.create()
    room = Room(bots=args.bots, bot_speed=args.bot_speed, poses=load_canonical_poses())
    try:
        print(f"Friends on your network can join at ws://{lan_ip()}:{args.port}")
        asyncio.run(GameServer(room, args.host, args.port, name=args.name,
                               discovery_port=None if args.no_discovery else DISCOVERY_PORT).serve())
    except KeyboardInterrupt:
        print("\nserver stopped")


if __name__ == "__main__":
    main()
