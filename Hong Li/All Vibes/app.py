"""Sign Off web server: the website, multiplayer rooms and letter-model retraining, on one port.

    python app.py                    # http://localhost:8000  (camera works on localhost)
    python app.py --port 9000
    PORT=10000 python app.py         # hosts (Render, Railway, Fly.io) set PORT and give you HTTPS

Everything that sees your camera runs in the browser (web/js). This server only:
  * serves web/ (and the MediaPipe model files from models/),
  * runs Battle Royale rooms over a WebSocket at /ws - any number of rooms, each with a code,
  * retrains the letter classifier from letters you record in dev mode (also over /ws).

WebSocket protocol (JSON), on top of the room messages in network/server.py:
  client -> server
    {"type": "create", "name": "Ana", "room": "Ana's room", "bots": 3, "difficulty": "medium",
     "mode": "survival|sprint", "minutes": 2, "words": "spell|sign|both"}
    {"type": "join", "code": "K7QF", "name": "Ben"}
    {"type": "info", "code": "K7QF"}                      room name + state, without joining
    {"type": "configure", "mode": ..., "minutes": ..., "words": ...}   host only, between matches
    {"type": "train", "samples": {"A": [[63 floats], ...], "NONE": [...]}}
    {"type": "publish", "samples": {...}}     developer only (a browser on this computer): your recordings become
                                              the built-in letter model everyone gets (asl_game.db + web/data)
  server -> client
    {"type": "created", "code": "K7QF"} / {"type": "welcome", "player_id": "p1", "code": ..., "host": bool}
    {"type": "info", ...} / {"type": "error", "message": ...}
    {"type": "trained", "model": {...classifier.json...}, "report": "..."}
    {"type": "published", "report": "..."}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import config
from network.server import (ACTIVE, BOT_SPEEDS, BROADCAST_HZ, FINISHED, MATCH_MODES, MAX_PLAYERS,
                            SPRINT_SECONDS, SURVIVAL, WORD_STYLES, LetterCheck, Room, load_canonical_poses)

WEB_DIR = config.ROOT / "web"
STATIC_ROOTS = {"/models/": config.MODELS_DIR, "/fonts/": config.ASSETS_DIR / "fonts"}   # served next to web/
CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"            # no 0/O or 1/I
EMPTY_ROOM_SECONDS = 120.0                                 # close a room this long after the last human leaves
MAX_ROOMS = 200
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html",
         ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
         ".ico": "image/x-icon", ".task": "application/octet-stream", ".tflite": "application/octet-stream",
         ".wasm": "application/wasm", ".ttf": "font/ttf", ".woff2": "font/woff2", ".webp": "image/webp"}


def log(*a):
    print("[signoff]", *a, flush=True)


# ---- static files ------------------------------------------------------------------------------
def resolve(path: str) -> Path | None:
    """URL path -> a file inside web/ (or models/), never outside them."""
    path = path.split("?", 1)[0].split("#", 1)[0]
    for prefix, root in STATIC_ROOTS.items():
        if path.startswith(prefix):
            return _inside(root, path[len(prefix):])
    if path.endswith("/"):
        path += "index.html"
    return _inside(WEB_DIR, path.lstrip("/"))


def _inside(root: Path, rel: str) -> Path | None:
    from urllib.parse import unquote
    root = root.resolve()
    p = (root / unquote(rel)).resolve()
    if root != p and root not in p.parents:
        return None
    return p if p.is_file() else None


def http_response(connection, request):
    """websockets process_request hook: /ws becomes a WebSocket, anything else is a file."""
    from websockets.datastructures import Headers
    from websockets.http11 import Response
    if request.path.split("?", 1)[0] == "/ws":
        return None
    if request.path in ("/healthz", "/health"):
        return connection.respond(200, "ok\n")
    f = resolve(request.path)
    if f is None:
        return connection.respond(404, "Not found\n")
    body = f.read_bytes()
    ctype = TYPES.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    cache = "public, max-age=86400" if f.suffix in (".task", ".tflite", ".ttf", ".woff2") else "no-cache"
    headers = Headers([("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", cache),
                       ("X-Content-Type-Options", "nosniff")])
    return Response(200, "OK", headers, body)


# ---- rooms -------------------------------------------------------------------------------------
@dataclass
class Lobby:
    code: str
    name: str
    room: Room
    check: LetterCheck = field(default_factory=LetterCheck)
    clients: dict = field(default_factory=dict)         # websocket -> player id
    host: str | None = None                              # player id of whoever made the room
    empty_since: float | None = None
    tick: int = 0
    last: float = field(default_factory=time.monotonic)

    def describe(self) -> dict:
        r = self.room
        return {"game": "signoff", "v": 2, "code": self.code, "name": self.name, "state": r.state,
                "humans": len(r.humans()), "bots": sum(p.is_bot for p in r.players.values()),
                "total": len(r.players), "max": MAX_PLAYERS, "mode": r.mode, "label": r.settings_label()}


class Hub:
    def __init__(self, rng=None):
        self.lobbies: dict[str, Lobby] = {}
        self.poses = load_canonical_poses()
        self.rng = rng or random.Random()
        self.train_lock = asyncio.Lock()

    def new_code(self) -> str:
        while True:
            code = "".join(self.rng.choice(CODE_CHARS) for _ in range(4))
            if code not in self.lobbies:
                return code

    def create(self, msg: dict) -> Lobby:
        bots = _int(msg.get("bots"), 0, 0, 9)
        speed = BOT_SPEEDS.get(str(msg.get("difficulty", "medium")), BOT_SPEEDS["medium"])
        mode = msg.get("mode") if msg.get("mode") in MATCH_MODES else SURVIVAL
        minutes = _float(msg.get("minutes"), SPRINT_SECONDS / 60, 0.5, 15)
        words = msg.get("words") if msg.get("words") in WORD_STYLES else "spell"
        room = Room(bots=bots, bot_speed=speed, poses=self.poses, mode=mode, duration=minutes * 60, word_style=words)
        code = self.new_code()
        name = str(msg.get("room") or f"{str(msg.get('name') or 'Player')[:16]}'s room")[:32]
        lobby = self.lobbies[code] = Lobby(code, name, room)
        log(f"room {code} created ({name}, {bots} bots, {mode}, {words})")
        return lobby

    async def handler(self, ws):
        lobby: Lobby | None = None
        pid = None
        try:
            async for raw in ws:
                if isinstance(raw, bytes) or len(raw) > 4_000_000:
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                kind = msg.get("type")
                now = time.monotonic()
                if kind == "train":
                    asyncio.create_task(self.train(ws, msg.get("samples")))
                elif kind == "publish":
                    asyncio.create_task(self.publish(ws, msg.get("samples")))
                elif kind == "info":
                    lb = self.lobbies.get(str(msg.get("code", "")).upper().strip())
                    await ws.send(json.dumps({"type": "info", **lb.describe()} if lb else
                                             {"type": "error", "message": "No room with that code"}))
                elif kind in ("create", "join") and pid is None:
                    if kind == "create":
                        if len(self.lobbies) >= MAX_ROOMS:
                            await ws.send(json.dumps({"type": "error", "message": "The server is full - try later"}))
                            continue
                        lobby = self.create(msg)
                    else:
                        lobby = self.lobbies.get(str(msg.get("code", "")).upper().strip())
                        if lobby is None:
                            await ws.send(json.dumps({"type": "error", "message": "No room with that code"}))
                            continue
                        if len(lobby.room.players) >= MAX_PLAYERS:
                            await ws.send(json.dumps({"type": "error", "message": "That room is full"}))
                            lobby = None
                            continue
                    p = lobby.room.add_player(str(msg.get("name") or "Player")[:16])
                    pid = p.id
                    lobby.clients[ws] = pid
                    lobby.host = lobby.host or pid
                    lobby.empty_since = None
                    if kind == "create":
                        await ws.send(json.dumps({"type": "created", "code": lobby.code}))
                    await ws.send(json.dumps({"type": "welcome", "player_id": pid, "code": lobby.code,
                                              "name": lobby.name, "host": lobby.host == pid}))
                    log(f"{p.name} joined room {lobby.code} as {pid}")
                elif pid is None or lobby is None:
                    continue
                elif kind == "telemetry":
                    self.telemetry(lobby, pid, msg, now)
                elif kind == "letter":
                    self.letter(lobby, pid, msg, now)
                elif kind == "target":
                    lobby.room.set_target(pid, msg.get("mode"), msg.get("target_id"), now)
                elif kind == "start":
                    if lobby.room.start(now):
                        log(f"room {lobby.code}: match {lobby.room.match_no} started ({len(lobby.room.players)} players)")
                elif kind == "configure" and pid == lobby.host and lobby.room.state != ACTIVE:
                    minutes = msg.get("minutes")
                    lobby.room.configure(mode=msg.get("mode"),
                                         duration=None if minutes is None else _float(minutes, 2, 0.5, 15) * 60,
                                         word_style=msg.get("words"))
        except Exception as exc:  # noqa: BLE001 - one bad client must not stop the server
            if "ConnectionClosed" not in type(exc).__name__:
                log(f"client error: {exc!r}")
        finally:
            if lobby is not None and pid is not None:
                lobby.clients.pop(ws, None)
                lobby.check.forget(pid)
                lobby.room.remove_player(pid, time.monotonic())
                if lobby.host == pid:                        # hand the host role on
                    lobby.host = next(iter(lobby.clients.values()), None)
                if not lobby.clients:
                    lobby.empty_since = time.monotonic()
                log(f"{pid} left room {lobby.code}")

    @staticmethod
    def telemetry(lobby: Lobby, pid, msg, now):
        p = lobby.room.players.get(pid)
        if not p:
            return
        label = msg.get("detected_sign")
        p.detected_sign = label if isinstance(label, str) and len(label) <= 24 else None
        lobby.check.saw(pid, p.detected_sign, now)
        if isinstance(msg.get("thumb"), str) and len(msg["thumb"]) < 200_000:
            p.thumb = msg["thumb"]
        if msg.get("name"):
            p.name = str(msg["name"])[:16]

    @staticmethod
    def letter(lobby: Lobby, pid, msg, now) -> bool:
        try:
            w, i = int(msg.get("word_index", -1)), int(msg.get("step_index", -1))
        except (TypeError, ValueError):
            return False
        p = lobby.room.players.get(pid)
        if p is None or w != p.word_index or i != p.step_index:
            return False
        word = lobby.room.word_for(p)
        seq = word.get("seq") or []
        step = str(seq[i]) if 0 <= i < len(seq) else ""
        signed = msg.get("signed") if isinstance(msg.get("signed"), str) else None
        if not lobby.check.allows(pid, step, word, w, now, signed):
            return False
        ok = lobby.room.submit_letter(pid, w, i, now)
        if ok:
            lobby.check.accepted(pid, now)
        return ok

    async def loop(self):
        """Tick every room 12 times a second and send each its snapshot."""
        while True:
            await asyncio.sleep(1.0 / BROADCAST_HZ)
            now = time.monotonic()
            for code, lb in list(self.lobbies.items()):
                if lb.empty_since is not None and now - lb.empty_since > EMPTY_ROOM_SECONDS:
                    del self.lobbies[code]
                    log(f"room {code} closed (empty)")
                    continue
                prev = lb.room.state
                lb.room.tick(now, now - lb.last)
                lb.last = now
                lb.tick += 1
                if prev == ACTIVE and lb.room.state == FINISHED:
                    w = lb.room.players.get(lb.room.winner_id or "")
                    log(f"room {code}: match {lb.room.match_no} finished - winner: {w.name if w else 'nobody'}")
                if not lb.clients:
                    continue
                snap = lb.room.snapshot(now, include_thumbs=(lb.tick % 2 == 0))
                snap.update(code=lb.code, name=lb.name, host=lb.host)
                data = json.dumps(snap)
                await asyncio.gather(*(_send(ws, data) for ws in list(lb.clients)), return_exceptions=True)

    # ---- retraining --------------------------------------------------------------------------
    async def train(self, ws, samples):
        if not isinstance(samples, dict) or not samples:
            await _send(ws, json.dumps({"type": "error", "message": "No recordings to train on"}))
            return
        if self.train_lock.locked():
            await _send(ws, json.dumps({"type": "training", "message": "Waiting for another training to finish..."}))
        async with self.train_lock:
            await _send(ws, json.dumps({"type": "training", "message": "Training the letter model..."}))
            try:
                model, report = await asyncio.to_thread(train_model, samples)
            except Exception as exc:  # noqa: BLE001
                await _send(ws, json.dumps({"type": "error", "message": f"Training failed: {exc}"}))
                return
            await _send(ws, json.dumps({"type": "trained", "model": model, "report": report}))


    async def publish(self, ws, samples):
        """Developer only: store these recordings as the shared ones and retrain the built-in model."""
        if not is_local(ws):
            await _send(ws, json.dumps({"type": "error", "message": "Only the developer's own computer can change the built-in model"}))
            return
        if not isinstance(samples, dict) or not samples:
            await _send(ws, json.dumps({"type": "error", "message": "No recordings to publish"}))
            return
        async with self.train_lock:
            await _send(ws, json.dumps({"type": "training", "message": "Training the built-in letter model..."}))
            try:
                report = await asyncio.to_thread(publish_model, samples)
            except Exception as exc:  # noqa: BLE001
                await _send(ws, json.dumps({"type": "error", "message": f"Publishing failed: {exc}"}))
                return
            await _send(ws, json.dumps({"type": "published", "report": report}))


def is_local(ws) -> bool:
    """A browser on the machine running the server (not a visitor, not through a hosting proxy)."""
    try:
        host = ws.remote_address[0]
        headers = ws.request.headers
    except (AttributeError, IndexError, TypeError):
        return False
    proxied = any(h in headers for h in ("X-Forwarded-For", "X-Real-IP", "Forwarded", "Fly-Client-IP"))
    return not proxied and host in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


async def _send(ws, data):
    try:
        await ws.send(data)
    except Exception:  # noqa: BLE001 - disconnects are handled in the handler
        pass


def _int(v, default, lo, hi):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def _float(v, default, lo, hi):
    try:
        f = float(v)
        return max(lo, min(hi, f)) if f == f else default
    except (TypeError, ValueError):
        return default


def model_json(model) -> dict:
    scaler, mlp = model.steps[0][1], model.steps[-1][1]
    r = lambda a: [round(float(x), 6) for x in a]  # noqa: E731
    return {"classes": [str(c) for c in mlp.classes_], "mean": r(scaler.mean_), "scale": r(scaler.scale_),
            "weights": [[r(row) for row in w] for w in mlp.coefs_], "biases": [r(b) for b in mlp.intercepts_],
            "activation": mlp.activation, "out": mlp.out_activation_}


MAX_SAMPLES = 400                  # per letter, from one player


def train_model(samples: dict):
    """Synthetic data + the player's recordings -> classifier JSON (same recipe as tools/train_model.py)."""
    model, report = fit_model(samples)
    return model_json(model), report


def clean_samples(samples: dict, limit: int = MAX_SAMPLES) -> dict:
    """Only known labels and well-formed 63-float rows, at most `limit` per label."""
    from asl.datasets import STATIC_LETTERS
    labels = set(STATIC_LETTERS) | {config.NONE_LABEL}
    out = {}
    for label, rows in samples.items():
        if label not in labels or not isinstance(rows, list):
            continue
        for row in rows[:limit]:
            if isinstance(row, list) and len(row) == 63:
                try:
                    v = [float(x) for x in row]
                except (TypeError, ValueError):
                    continue
                if all(abs(x) <= 5 for x in v):
                    out.setdefault(label, []).append(v)
    return out


def publish_model(samples: dict) -> str:
    """Developer recordings -> the shared asl_game.db samples (replacing those letters), the desktop model file
    and web/data/classifier.json, which every visitor loads."""
    import joblib
    from asl import db
    clean = clean_samples(samples, limit=2000)
    if not clean:
        raise ValueError("no usable recordings")
    conn = db.connect()
    try:
        for label, rows in clean.items():
            db.delete_samples(conn, label)
            db.add_samples(conn, label, rows)
    finally:
        conn.close()
    return rebuild_builtin()


def rebuild_builtin() -> str:
    """Retrain the built-in letter model on every recording in asl_game.db and save it for everyone
    (models/asl_classifier.joblib + web/data/classifier.json):  python -c "import app; print(app.rebuild_builtin())" """
    import joblib
    from asl import db
    conn = db.connect()
    try:
        feats, labels = db.load_samples(conn)
    finally:
        conn.close()
    shared = {}
    for f, label in zip(feats, labels):
        shared.setdefault(label, []).append(f)
    model, report = fit_model(shared, limit=2000)
    config.CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": {"classes": [str(c) for c in model.classes_], "synthetic": True,
                                          "trained_at": time.strftime("%Y-%m-%d %H:%M"), "source": "web publish"}},
                config.CLASSIFIER_PATH)
    out = WEB_DIR / "data" / "classifier.json"
    tmp = out.with_suffix(".json.part")
    tmp.write_text(json.dumps(model_json(model), separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)
    return report.replace("Your recordings", "Recordings")


AUG_COPIES = 5          # tilted copies of each recording added to training
AUG_DEGREES = 15        # up to this many degrees each way (turn, tip, tilt)
AUG_JITTER = 0.01       # tracker noise, in palm-normalised units


def _rot(yaw, pitch, roll):
    """Rotation (degrees) about y, then x, then z - as asl/signsim.py rot()."""
    import numpy as np
    def axis(a, deg):
        r = np.radians(deg); c, s = np.cos(r), np.sin(r)
        if a == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if a == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return axis("y", yaw) @ axis("x", pitch) @ axis("z", roll)


def augment(X, rng, copies=AUG_COPIES, deg=AUG_DEGREES, jitter=AUG_JITTER):
    """Recordings (n x 63 normalised features) -> `copies` randomly tilted, jittered versions of each.
    One take of a letter is one angle; the camera sees your hand a little turned every time, and a model
    trained on the take alone missed ~25% of letters at a 10 degree turn (none with these copies)."""
    import numpy as np
    from asl.features import normalize_landmarks
    out = []
    for _ in range(copies):
        for f in X:
            q = np.asarray(f, float).reshape(21, 3) @ _rot(*rng.uniform(-deg, deg, 3)).T
            out.append(normalize_landmarks(q + rng.normal(0, jitter, q.shape), "Right"))
    return np.asarray(out, np.float32)


def fit_model(samples: dict, limit: int = MAX_SAMPLES):
    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from asl.datasets import synthetic_dataset

    Xr, yr = [], []
    for label, rows in clean_samples(samples, limit).items():
        Xr += rows
        yr += [label] * len(rows)
    if not yr:
        raise ValueError("no usable recordings")
    Xr, yr = np.asarray(Xr, np.float32), np.asarray(yr)
    own = {k: int((yr == k).sum()) for k in set(yr.tolist())}
    override = {k for k, n in own.items() if k != config.NONE_LABEL and n >= 30}
    Xs, ys = synthetic_dataset(400, 5000, 7, override)
    letters = Xr[yr != config.NONE_LABEL]
    if len(letters):                     # drop synthetic NONE poses that sit on your letters
        none_idx = np.where(ys == config.NONE_LABEL)[0]
        keep = np.ones(len(ys), bool)
        for chunk in np.array_split(none_idx, max(1, len(none_idx) // 1000)):
            d = np.linalg.norm(Xs[chunk, None, :] - letters[None, :, :], axis=2).min(axis=1)
            keep[chunk[d < 0.25]] = False
        Xs, ys = Xs[keep], ys[keep]
    rng = np.random.default_rng(1)
    X = np.concatenate([Xs, Xr, augment(Xr, rng)])
    y = np.concatenate([ys, yr, np.tile(yr, AUG_COPIES)])
    model = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=60,
        early_stopping=True, n_iter_no_change=8, random_state=7))
    t = time.time()
    model.fit(X, y)
    report = (f"Trained on {len(y)} samples in {time.time() - t:.0f}s. Your recordings: "
              + ", ".join(f"{k} {n}" for k, n in sorted(own.items()))
              + (f". Defined by you only: {''.join(sorted(override))}" if override else ""))
    return model, report


# ---- start-up ----------------------------------------------------------------------------------
def ensure_models():
    """The browser's MediaPipe models (served from /models/): fetched from Google once if missing."""
    import urllib.request
    for path, url in ((config.HAND_MODEL_PATH, config.HAND_MODEL_URL), (config.FACE_MODEL_PATH, config.FACE_MODEL_URL)):
        if path.exists() and path.stat().st_size > 0:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading {path.name} ...")
        try:
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(path)
        except OSError as exc:
            log(f"could not download {path.name} ({exc}): the camera pages will not work until it is in {path.parent}")


def ensure_db():
    from asl import init_db
    if not config.DB_PATH.exists():
        init_db.create()
        return
    conn = sqlite3.connect(config.DB_PATH)
    current = init_db.is_current(conn)
    conn.close()
    if not current:
        init_db.create(quiet=True)


async def serve(host: str, port: int):
    from websockets.asyncio.server import serve as ws_serve
    hub = Hub()
    async with ws_serve(hub.handler, host, port, process_request=http_response, max_size=2 ** 23,
                        ping_interval=20, ping_timeout=40) as server:
        bound = server.sockets[0].getsockname()[1]
        log(f"serving on http://localhost:{bound}  (open it in Chrome / Edge / Firefox)")
        await hub.loop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    ensure_db()
    ensure_models()
    try:
        asyncio.run(serve(args.host, args.port))
    except KeyboardInterrupt:
        print("\nserver stopped")
    except OSError as exc:
        if getattr(exc, "errno", None) in (98, 48, 10048):          # address already in use (Linux / macOS / Windows)
            print(f"Port {args.port} is already in use: Sign Off (or another program) is already running on it.\n"
                  f"Open http://localhost:{args.port}, stop the other server, or pick another port: "
                  f"python app.py --port {args.port + 1}")
            raise SystemExit(1)
        raise


if __name__ == "__main__":
    main()
