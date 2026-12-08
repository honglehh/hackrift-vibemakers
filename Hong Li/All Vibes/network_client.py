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

    def send_letter(self, word_index: int, step_index: int) -> None:
        self._command({"type": "letter", "word_index": word_index, "step_index": step_index})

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


# ----------------------------------------------------------------------------- LAN discovery
DISCOVERY_PORT = 8766
DISCOVERY_QUERY = b"SIGNOFF_DISCOVER_V1"


def _local_ipv4s() -> list:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))          # picks the default route; sends nothing
        ips.add(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def discovery_targets() -> list:
    """Limited broadcast + a /24 directed broadcast per local adapter (Windows only
    sends 255.255.255.255 out of one adapter) + localhost (a server on this PC)."""
    targets = ["255.255.255.255", "127.0.0.1"]
    for ip in _local_ipv4s():
        targets.append(".".join(ip.split(".")[:3] + ["255"]))
    return list(dict.fromkeys(targets))


def discover_servers(timeout=0.8, port=DISCOVERY_PORT, targets=None) -> list:
    """Ask the local network for Sign Off servers. Returns a list of dicts:
    {"name", "host", "port", "url", "state", "humans", "bots", "total", "max", "id"}.

    One UDP socket per local adapter sends the broadcast out of that adapter
    (Windows otherwise uses only one), whatever the subnet size (e.g. phone
    hotspots use /28)."""
    import selectors
    socks = []
    sources = ["0.0.0.0"] + ([] if targets else _local_ipv4s())
    for src in sources:
        try:
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sk.bind((src, 0))
            sk.setblocking(False)
            socks.append(sk)
        except OSError:
            pass
    found: dict = {}
    own_ips = set(_local_ipv4s())
    sel = selectors.DefaultSelector()
    try:
        for i, sk in enumerate(socks):
            dests = (targets or discovery_targets()) if i == 0 else ["255.255.255.255"]
            for t in dests:
                try:
                    sk.sendto(DISCOVERY_QUERY, (t, port))
                except OSError:
                    pass
            sel.register(sk, selectors.EVENT_READ)
        end = time.perf_counter() + timeout
        while socks:
            left = end - time.perf_counter()
            if left <= 0:
                break
            for key, _ in sel.select(left):
                try:
                    data, (ip, _) = key.fileobj.recvfrom(4096)
                except OSError:      # e.g. ICMP port unreachable on Windows - keep listening
                    continue
                try:
                    info = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(info, dict) or info.get("game") != "signoff":
                    continue
                k = info.get("id") or (ip, info.get("port"))
                local = ip.startswith("127.") or ip in own_ips      # hosted on this PC
                if local:
                    ip = "127.0.0.1"
                prev = found.get(k)
                if prev is not None and not (prev["local"] and not local):
                    continue
                info.update(host=ip, local=local, url=f"ws://{ip}:{info.get('port', 8765)}")
                found[k] = info
    finally:
        sel.close()
        for sk in socks:
            sk.close()
    return sorted(found.values(), key=lambda s: (s.get("state") != "WAITING", s.get("name", "")))


# ----------------------------------------------------------------------------- TCP fallback
# UDP broadcast is often dropped (school / office Wi-Fi, some hotspots, firewalls) even
# though ordinary connections work fine. So when the broadcast finds nobody, the scanner
# also knocks on the game port of every neighbour on its subnet. Servers answer a
# {"type": "info"} message with their description (see server.py), so the list looks
# the same as for UDP discovery.
GAME_PORT = 8765


def _subnet_hosts(ip: str, blocks: int = 1) -> list:
    """Other addresses around this adapter: its own /24 (blocks=1), the aligned /22
    (blocks=4) or the aligned /20 (blocks=16, ~4000 addresses)
    or the whole /16 (blocks=256, ~65000 addresses)."""
    a, b, c, d = (int(x) for x in ip.split("."))
    start = c - c % blocks
    return [f"{a}.{b}.{blk}.{h}" for blk in range(start, min(start + blocks, 256))
            for h in range(1, 255) if not (blk == c and h == d)]


def _probe_server(host: str, port: int, connect_timeout: float):
    """If a Sign Off server listens at host:port return its info dict ({} for an older
    server that does not answer "info"), else None."""
    try:
        socket.create_connection((host, port), timeout=connect_timeout).close()
    except OSError:
        return None                                  # nothing listening (the usual case)
    info: dict = {}
    try:
        from websockets.sync.client import connect as ws_connect
        try:        # websockets >= 15 would send LAN traffic through a system proxy
            conn = ws_connect(f"ws://{host}:{port}", open_timeout=1.5, close_timeout=0.5, proxy=None)
        except TypeError:                            # older websockets: no proxy support at all
            conn = ws_connect(f"ws://{host}:{port}", open_timeout=1.5, close_timeout=0.5)
        with conn as ws:
            ws.send(json.dumps({"type": "info"}))
            try:
                reply = json.loads(ws.recv(timeout=1.0))
                if isinstance(reply, dict) and reply.get("game") == "signoff":
                    info = reply
            except (TimeoutError, ValueError):
                pass                                 # older server: it just ignores "info"
    except Exception:  # noqa: BLE001 - some other program is using that port
        return None
    return info


def scan_tcp(port=GAME_PORT, connect_timeout=0.4, blocks=1) -> list:
    """Find servers by trying the game port on this PC and every neighbour on the subnet.
    Returns the same dicts as discover_servers()."""
    from concurrent.futures import ThreadPoolExecutor
    own = set(_local_ipv4s())
    hosts = ["127.0.0.1"]
    for ip in sorted(own):
        hosts += _subnet_hosts(ip, blocks)
    hosts = [h for h in dict.fromkeys(hosts) if h not in own]
    with ThreadPoolExecutor(max_workers=512 if blocks > 4 else 256) as pool:
        results = list(pool.map(lambda h: _probe_server(h, port, connect_timeout), hosts))
    found = []
    for host, info in zip(hosts, results):
        if info is None:
            continue
        entry = {"game": "signoff", "id": f"{host}:{port}", "name": f"Game at {host}",
                 "state": "WAITING", "humans": 0, "bots": 0, "total": 0, "max": 10,
                 "mode": "survival", "label": ""}
        entry.update(info)
        entry.update(port=info.get("port", port), host=host, local=host.startswith("127."))
        entry["url"] = f"ws://{host}:{entry['port']}"
        found.append(entry)
    return sorted(found, key=lambda s: (s.get("state") != "WAITING", s.get("name", "")))


class LanScanner:
    """Background thread that keeps a fresh list of LAN servers for the menu.

    UDP broadcast first. If that finds nobody, a rate-limited TCP scan of the local
    subnet is the fallback (every `tcp_every` seconds, and at once on refresh())."""

    def __init__(self, interval=2.0, port=DISCOVERY_PORT, targets=None,
                 tcp_fallback=True, tcp_every=6.0):
        self.interval, self.port, self.targets = interval, port, targets
        self.tcp_fallback, self.tcp_every = tcp_fallback, tcp_every
        self._lock = threading.Lock()
        self._servers: list = []
        self._running = False
        self._thread = None
        self.scans = 0
        self.tcp_scans = 0
        self._tcp_found: list = []
        self._tcp_at = 0.0
        self._tcp_force = False
        self._tcp_level = 0                 # 0: own /24, 1: /22, 2: /20, 3: whole /16 (widens while nothing is found)
        self._kick = threading.Event()

    def start(self) -> "LanScanner":
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="lan-scan")
        self._thread.start()
        return self

    def refresh(self) -> None:
        self._tcp_force = True              # a manual refresh may scan again straight away
        self._kick.set()

    def stop(self) -> None:
        self._running = False
        self._kick.set()

    def servers(self) -> list:
        with self._lock:
            return list(self._servers)

    def _run(self):
        while self._running:
            found = discover_servers(0.8, self.port, self.targets)
            if not found and self.tcp_fallback:
                if self._tcp_force or time.monotonic() - self._tcp_at >= self.tcp_every:
                    self._tcp_force = False
                    # school Wi-Fi often puts PCs on different /24s: widen until something answers
                    blocks = (1, 4, 16, 256)[self._tcp_level]
                    self._tcp_found = scan_tcp(blocks=blocks, connect_timeout=0.4 if blocks < 256 else 0.3)
                    self._tcp_at = time.monotonic()
                    self.tcp_scans += 1
                    if not self._tcp_found:
                        self._tcp_level = min(self._tcp_level + 1, 3)
                found = list(self._tcp_found)
            with self._lock:
                self._servers = found
                self.scans += 1
            self._kick.wait(self.interval)
            self._kick.clear()
