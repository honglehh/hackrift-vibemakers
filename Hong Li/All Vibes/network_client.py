"""Thread-safe WebSocket client for the Battle Royale server.

The OpenCV render loop must never wait on the network, so the client runs its
own asyncio loop in a ``daemon=True`` thread and talks to the render loop only
through lock-protected OVERWRITE slots:

  * outbound telemetry: ``update_telemetry(...)`` replaces the latest values;
    the network thread samples that slot ~12 times a second, shrinks the camera
    frame to a 256x192 JPEG (quality 65, base64) and sends it. Old frames are
    simply overwritten - never queued.
  * inbound room state: every server snapshot replaces the previous one;
    ``room()`` returns the newest (opponent thumbnails already decoded).
  * one-off commands (letter validated, start, target) and server events
    (attacks, KOs) are small and must not be lost, so they use *bounded*
    deques (maxlen 64) - they can never grow without limit.

    client = NetworkClient("ws://localhost:8765", name="Ana").start()
    ...each frame:
        client.update_telemetry(frame=bgr, detected_sign="A", hp=..., ...)
        room = client.room()            # dict or None
        for ev in client.pop_events(): ...
    client.stop()
"""
from __future__ import annotations

import asyncio
import base64
import json
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np

THUMB_SIZE = (256, 192)      # opponent camera tiles (was 160x120, q45: blocky)
JPEG_QUALITY = 65
SEND_HZ = 12


def encode_thumb(frame_bgr: np.ndarray, size=THUMB_SIZE, quality=JPEG_QUALITY) -> str:
    """BGR frame -> base64 JPEG thumbnail string."""
    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def decode_thumb(b64: str) -> np.ndarray | None:
    try:
        data = np.frombuffer(base64.b64decode(b64), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (ValueError, TypeError):
        return None


class NetworkClient:
    def __init__(self, url="ws://localhost:8765", name="Player", send_hz=SEND_HZ,
                 reconnect_seconds=2.0):
        self.url, self.name, self.send_hz = url, name, send_hz
        self.reconnect_seconds = reconnect_seconds
        self.player_id: str | None = None
        self.status = "idle"
        self._lock = threading.Lock()
        self._telemetry: dict = {}           # overwrite slot (render -> net)
        self._frame: np.ndarray | None = None
        self._room: dict | None = None       # overwrite slot (net -> render)
        self._commands: deque = deque(maxlen=64)
        self._events: deque = deque(maxlen=64)
        self._thumb_cache: dict = {}         # player_id -> (b64, decoded image)
        self._last_event_seq = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self.sent_packets = 0

    # ------------------------------------------------------------------ render-loop API
    def start(self) -> "NetworkClient":
        self._running = True
        self._thread = threading.Thread(target=self._thread_main, daemon=True, name="net")
        self._thread.start()
        return self

    def stop(self, timeout=2.0) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout)

    def update_telemetry(self, frame: np.ndarray | None = None, **fields) -> None:
        """Overwrite the outbound slot. Cheap: no encoding happens here."""
        with self._lock:
            self._telemetry.update(fields)
            if frame is not None:
                self._frame = frame

    def send_letter(self, word_index: int, step_index: int, signed: str | None = None) -> None:
        """``signed``: the word sign that finished this step (the server checks it is this word's)."""
        msg = {"type": "letter", "word_index": word_index, "step_index": step_index}
        if signed:
            msg["signed"] = signed
        self._command(msg)

    def request_start(self) -> None:
        self._command({"type": "start"})

    def set_target(self, mode: str | None = None, target_id: str | None = None) -> None:
        self._command({"type": "target", "mode": mode, "target_id": target_id})

    def room(self) -> dict | None:
        """Newest server snapshot (do not mutate). Each player dict has 'thumb_img'."""
        with self._lock:
            return self._room

    def pop_events(self) -> list:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    @property
    def connected(self) -> bool:
        return self.status == "connected"

    def _command(self, msg: dict) -> None:
        with self._lock:
            self._commands.append(msg)

    # ------------------------------------------------------------------ network thread
    def _thread_main(self):
        asyncio.run(self._main())

    async def _main(self):
        from websockets.asyncio.client import connect
        while self._running:
            self.status = "connecting"
            try:
                async with connect(self.url, max_size=2 ** 24, open_timeout=3) as ws:
                    await ws.send(json.dumps({"type": "hello", "name": self.name}))
                    self.status = "connected"
                    tasks = [asyncio.create_task(self._sender(ws)),
                             asyncio.create_task(self._receiver(ws))]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for t in pending:
                        t.cancel()
                    for t in done:
                        if t.exception():
                            raise t.exception()
            except Exception as exc:  # noqa: BLE001 - keep retrying
                self.status = f"disconnected ({type(exc).__name__})"
            if self._running:
                await asyncio.sleep(self.reconnect_seconds)
        self.status = "stopped"

    async def _sender(self, ws):
        period = 1.0 / self.send_hz
        next_t = time.perf_counter()
        while self._running:
            with self._lock:
                cmds = list(self._commands)
                self._commands.clear()
            for c in cmds:
                await ws.send(json.dumps(c))
            now = time.perf_counter()
            if now >= next_t:
                next_t = now + period
                with self._lock:          # take the newest frame only when actually sending
                    telemetry = dict(self._telemetry)
                    frame, self._frame = self._frame, None
                msg = {"type": "telemetry", **telemetry}
                if frame is not None:
                    # JPEG encoding happens here, off the render thread.
                    msg["thumb"] = await asyncio.to_thread(encode_thumb, frame)
                await ws.send(json.dumps(msg))
                self.sent_packets += 1
            await asyncio.sleep(min(0.02, max(0.0, next_t - time.perf_counter())))
        await ws.close()

    async def _receiver(self, ws):
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            kind = msg.get("type")
            if kind == "welcome":
                self.player_id = msg.get("player_id")
            elif kind == "room":
                self._ingest_room(msg)

    def _ingest_room(self, msg: dict) -> None:
        for p in msg.get("players", []):
            b64 = p.pop("thumb", None)
            pid = p.get("player_id")
            cached = self._thumb_cache.get(pid)
            if b64 and pid != self.player_id:
                if cached is None or cached[0] != b64:           # decode only on change
                    cached = (b64, decode_thumb(b64))
                    self._thumb_cache[pid] = cached
                p["thumb_img"] = cached[1]
            else:
                p["thumb_img"] = cached[1] if cached else None
        new_events = [e for e in msg.get("events", []) if e.get("seq", 0) > self._last_event_seq]
        if msg.get("events"):
            self._last_event_seq = max(self._last_event_seq,
                                       max(e.get("seq", 0) for e in msg["events"]))
        msg["_recv_t"] = time.perf_counter()
        with self._lock:
            self._room = msg
            self._events.extend(new_events)


# ----------------------------------------------------------------------------- room codes
# No network scanning: the host's room code IS its address. A code is 8 characters
# (shown as ABCD-EFGH) packing the host's IPv4 address (32 bits) plus a CRC-8, so
# any single mistyped character is rejected instead of connecting somewhere else. The alphabet is Crockford base32 - no I, L, O
# or U, and those letters are read as 1, 1, 0 and V when typed.
GAME_PORT = 8765
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CODE_FIX = str.maketrans({"O": "0", "I": "1", "L": "1", "U": "V"})


def _checksum(b: bytes) -> int:
    """CRC-8 (polynomial 0x07)."""
    crc = 0
    for byte in b:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def room_code(ip: str) -> str:
    """'192.168.1.20' -> 'R2M0-256A'."""
    b = bytes(int(x) for x in ip.split("."))
    if len(b) != 4:
        raise ValueError(f"not an IPv4 address: {ip}")
    v = (int.from_bytes(b, "big") << 8) | _checksum(b)
    chars = []
    for _ in range(8):
        chars.append(CODE_ALPHABET[v & 31])
        v >>= 5
    code = "".join(reversed(chars))
    return f"{code[:4]}-{code[4:]}"


def parse_code(text: str) -> str | None:
    """Room code -> the host's IPv4 address, or None if it isn't a valid code."""
    t = "".join(ch for ch in str(text).upper() if ch.isalnum()).translate(_CODE_FIX)
    if len(t) != 8 or any(ch not in CODE_ALPHABET for ch in t):
        return None
    v = 0
    for ch in t:
        v = (v << 5) | CODE_ALPHABET.index(ch)
    b = (v >> 8).to_bytes(4, "big")
    if _checksum(b) != (v & 0xFF):
        return None
    return ".".join(str(x) for x in b)


def join_url(text: str, port: int = GAME_PORT) -> str | None:
    """What the player typed in the Join box -> ws:// URL. A room code is the normal
    case; a raw IP (or ip:port / ws:// URL) still works, e.g. over Tailscale."""
    t = str(text).strip()
    if not t:
        return None
    ip = parse_code(t)
    if ip is not None:
        return f"ws://{ip}:{port}"
    if t.startswith(("ws://", "wss://")):
        return t
    host = t.split(":")[0]
    parts = host.split(".")
    if len(parts) == 4 and all(x.isdigit() and int(x) < 256 for x in parts):
        return "ws://" + (t if ":" in t else f"{t}:{port}")
    return None


def probe_server(url: str, timeout: float = 2.5) -> dict | None:
    """Ask the server at ``url`` to describe itself (joins nothing). Returns its info
    dict ({} for an older server that doesn't answer), or None if nothing is there."""
    from urllib.parse import urlparse
    u = urlparse(url)
    host, port = u.hostname, u.port or GAME_PORT
    try:
        socket.create_connection((host, port), timeout=timeout).close()
    except OSError:
        return None
    try:
        from websockets.sync.client import connect as ws_connect
        try:        # websockets >= 15 would send LAN traffic through a system proxy
            conn = ws_connect(url, open_timeout=timeout, close_timeout=0.5, proxy=None)
        except TypeError:                            # older websockets: no proxy support
            conn = ws_connect(url, open_timeout=timeout, close_timeout=0.5)
        with conn as ws:
            ws.send(json.dumps({"type": "info"}))
            try:
                reply = json.loads(ws.recv(timeout=timeout))
                return reply if isinstance(reply, dict) and reply.get("game") == "signoff" else {}
            except (TimeoutError, ValueError):
                return {}
    except Exception:  # noqa: BLE001 - some other program is using that port
        return None
