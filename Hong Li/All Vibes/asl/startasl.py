"""Start ASL reference videos for the word signs, shown in a small pop-up on hover.

Every word sign has a clip from Start ASL's free online dictionary
(https://www.startasl.com/asl-dictionary/, the "Start ASL" YouTube channel).
Hovering the "Start ASL" tile in Learn mode or the match HUD shows a small
always-on-top window above the tile that plays the clip (muted, looping).

How it plays
- YouTube's embedded player refuses to run without a referring page (error 153),
  so a tiny local web server on 127.0.0.1 serves the player page.
- The window is Microsoft Edge in app mode (``--app``) with its own throw-away
  profile, so it is a separate process we can move and close. Edge ships with
  Windows 10/11, so nothing extra is installed. Elsewhere (or without Edge) the
  tile is not shown.
- YouTube covers a clip with its title and a big pause button for ~4 s after
  any start, seek or loop. The page hides that with a two-player relay (see
  PLAYER_HTML), and the window is kept warm *off-screen*: it loads the current
  word's clip as soon as the word comes up, so hovering just slides an
  already-playing, overlay-free window on-screen. One window serves the whole
  session; a new word just swaps the video (the page polls the server).
- Win32 calls (ctypes) keep the window on top, out of the taskbar and from
  taking keyboard focus, and read the global cursor so hovering works even over
  the pop-up itself.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# sign_id -> YouTube video id from the Start ASL dictionary. Two signs have no
# stand-alone clip there (I LOVE YOU, ME); they get no tile.
VIDEOS: dict[str, str] = {
    "HELLO": "MbggypBmHGw", "THANK-YOU": "bT5i7wnxE0U", "PLEASE": "K0mD_RcESHI",
    "SORRY": "kFCHRYDApmY", "YES": "DAWUn-AliYE", "NO": "I1USnQaJoIc",
    "HELP": "c05MRgIknrI", "MORE": "wJXgkXBCrgY", "EAT": "kI7EQIAm-tE",
    "DRINK": "FAN-FyuC2Ag", "WATER": "TbSmrS98qls", "MOTHER": "a91pdNQLaQQ",
    "FATHER": "s9oGrlC7fTQ", "LOVE": "acuLIieGEQ0", "FRIEND": "QuEmlb18B5U",
    "FAMILY": "Eq8J2ScFCXA", "HOME": "8uT5gJsmn_k", "SCHOOL": "ZcSnzlIWLjo",
    "WORK": "r_YNkj6ATJ8", "NAME": "yT-tvthXGO8", "WHAT": "Gm0CzJ0ao-E",
    "WHERE": "4T2BfSwTIl8", "WHO": "YtdyNWX9i38", "WHY": "Yoryobv213E",
    "HOW": "9GMloNPSwXE", "WHEN": "jqETPcWlF9M", "GOOD": "-BtJYY-DjxE",
    "BAD": "rkN0jIYVboc", "HAPPY": "b6qujuJcoCc", "SAD": "JZh5zwHXcX4",
    "WANT": "dZw1yl5Q31I", "NEED": "LuXVnZowKec", "LIKE": "LglPEe3z6jE",
    "KNOW": "qiWTCOA6WNs", "UNDERSTAND": "plJHFy1RcMI", "FINISH": "wvcnrqDEIko",
    "AGAIN": "IYkQDfqwMRM", "STOP": "wKz60If6hdY", "GO": "it8ALZu5oqs",
    "COME": "H56ab4aMK00", "BATHROOM": "asMlP8vqzHU", "MILK": "b8X9rzVXn-Q",
    "BOOK": "yFh2FpyHFbs", "PLAY": "6xs4I00DPNc", "SLEEP": "HYuzCocLjLU",
    "YOU": "rD8FdcFrj4A", "DEAF": "a3qC7RTkDFo", "FINE": "rZSdQbE7Uyw",
}

_ID = re.compile(r"^[\w-]{11}$")

POPUP_W = 480                        # pop-up width at 100 % Windows scaling (16:9 video + title bar)
TITLE_H = 32                         # Edge app-window title bar at 100 %
OPEN_DELAY = 0.15                    # hover this long before it opens
CLOSE_DELAY = 0.35                   # ...and away this long before it hides
IDLE_CLOSE = 60.0                    # no word sign for this long: close Edge
REVEAL_MS = 4500                     # YouTube's overlays last ~4 s after a clip starts
OFFSCREEN = -20000                   # parking spot for the warm window (-32000 means minimized)

# YouTube covers a clip with its title, a big pause button and "More videos" for
# ~4 s after *any* start, seek or loop, then fades them out. A paused frame or a
# playback-rate change doesn't bring them back. So the page runs two players as
# a relay: while one plays on screen, the other "pre-rolls" hidden from the start
# at 0.25x speed until its overlays are gone (the clip only advances ~1 s, the
# signer's rest pose), then they swap at the end of the clip. The overlays are
# never on screen and the loop is seamless. A "loading" card covers the very
# first pre-roll. The page polls the local server for which clip to show, and
# the mouse can't reach the players (no hover overlays, no accidental pause).
PLAYER_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="referrer" content="strict-origin-when-cross-origin"><title>Start ASL</title>
<style>html,body{{margin:0;height:100%;background:#1e2a5a;overflow:hidden;font-family:Segoe UI,sans-serif}}
.w{{position:absolute;left:50%;top:50%;width:max(100vw,177.78vh);height:max(100vh,56.25vw);transform:translate(-50%,-50%);pointer-events:none;visibility:hidden}}
.w.on{{visibility:visible}} .w iframe{{border:0;width:100%;height:100%}}
#shield{{position:absolute;inset:0}}
#wait{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
color:#fff8e7;font-size:20px;letter-spacing:.5px}}</style></head><body>
<div id="wait">Loading...</div>
<div class="w" id="w0"><div id="yt0"></div></div><div class="w" id="w1"><div id="yt1"></div></div>
<div id="shield"></div>
<script>
var P = "{token}", PREP = {reveal}, SLOW = 0.25, api = false, cur = null,
    pl = [null, null], ok = [false, false], live = -1, prep = -1, prepAt = 0,
    prepFrom = 0, heldAt = 0, stuckAt = 0;
function $(i) {{ return document.getElementById(i); }}
function card(t) {{ $("wait").textContent = t; $("wait").style.display = t ? "flex" : "none"; }}
function show(k) {{ for (var i = 0; i < 2; i++) $("w" + i).className = i === k ? "w on" : "w"; }}
function make(k) {{
  pl[k] = new YT.Player("yt" + k, {{
    videoId: cur, host: "https://www.youtube.com",
    playerVars: {{autoplay: 0, mute: 1, controls: 0, disablekb: 1, fs: 0, rel: 0, iv_load_policy: 3,
                 playsinline: 1, modestbranding: 1, origin: location.origin}},
    events: {{
      onReady: function (e) {{ e.target.mute(); ok[k] = true; if (live < 0 && prep < 0) preroll(k); }},
      onStateChange: function (e) {{
        if (k === prep && e.data === YT.PlayerState.PLAYING) {{
          e.target.setPlaybackRate(SLOW); if (!prepAt) prepAt = Date.now();
        }}
      }}
    }}
  }});
}}
function preroll(k) {{                        // hidden, from the start, slowly
  var p = pl[k]; if (!p || !ok[k]) return;
  prep = k; prepAt = 0; prepFrom = Date.now(); p.mute(); p.setPlaybackRate(SLOW); p.seekTo(0, true); p.playVideo();
}}
function golive(k) {{
  pl[k].setPlaybackRate(1);
  if (live >= 0 && live !== k) pl[live].pauseVideo();
  live = k; prep = -1; prepAt = 0; heldAt = 0; stuckAt = 0; show(k); card("");
}}
function onYouTubeIframeAPIReady() {{ api = true; if (cur) {{ make(0); make(1); }} }}
function poll() {{
  fetch("/state?p=" + P + "&ready=" + (live >= 0 ? cur : ""), {{cache: "no-store"}})
    .then(function (r) {{ return r.json(); }}).then(function (st) {{
      if (!st.vid || st.vid === cur) return;
      cur = st.vid; live = -1; prep = -1; prepAt = 0; show(-1);
      card("Loading " + st.label + "...");
      document.title = "Start ASL - " + st.label;
      if (!api) return;
      for (var i = 0; i < 2; i++) {{                  // fresh players for the new clip
        if (pl[i]) pl[i].destroy();
        $("w" + i).innerHTML = '<div id="yt' + i + '"></div>'; pl[i] = null; ok[i] = false;
      }}
      make(0); make(1);
    }}).catch(function () {{}});
}}
setInterval(poll, 150);
setInterval(function () {{
  var now = Date.now(), ready = prep >= 0 && prepAt && now - prepAt >= PREP;
  // watchdog: a pre-roll that never got going (buffering, a hiccup) is started again
  if (prep >= 0 && !prepAt && prepFrom && now - prepFrom > 5000) preroll(prep);
  if (live < 0) {{ if (ready) golive(prep); return; }}
  var L = pl[live], d = L.getDuration(), t = L.getCurrentTime(), st = L.getPlayerState(),
      ended = st === YT.PlayerState.ENDED;
  if (!(d > 0)) return;
  if (prep < 0 && (d - t <= PREP / 1000 + 1.5 || ended)) preroll(1 - live);   // get the next one going
  if (t >= d - 0.3 || ended) {{
    if (ready) golive(prep);
    else {{
      if (!ended && st === YT.PlayerState.PLAYING) L.pauseVideo();  // hold the last frame
      heldAt = heldAt || now;
      if (now - heldAt > PREP + 6000) {{          // the relay is stuck: just replay this player
        heldAt = 0; prep = -1; L.seekTo(0, true); L.playVideo();
      }}
    }}
  }} else if (st !== YT.PlayerState.PLAYING && st !== YT.PlayerState.BUFFERING) {{
    stuckAt = stuckAt || now;                    // paused mid-clip (the window was hidden...): resume
    if (now - stuckAt > 800) {{ stuckAt = 0; L.playVideo(); }}
  }} else stuckAt = 0;
}}, 100);
</script>
<script src="https://www.youtube.com/iframe_api"></script>
</body></html>"""


def video_id(sign_id) -> str | None:
    return VIDEOS.get(sign_id) if sign_id else None


def sign_for_word(word) -> str | None:
    """Sign id for a word's text ("thank you" -> "THANK-YOU"), if it is a word sign."""
    if not word:
        return None
    key = "-".join(str(word).upper().split())
    return key if key in VIDEOS else None


def video_sign(target, alt=None, word=None) -> str | None:
    """Which clip goes with the current step: the word sign being made, else the
    "spell or sign" shortcut, else the sign of the word being spelled."""
    for s in (target, alt, sign_for_word(word)):
        if s in VIDEOS:
            return s
    return None


def tile_label(sign_label: str, state: str) -> str:
    """Text on the hover tile (sign_label: the word, shown once the clip plays)."""
    return {"loading": "Start ASL: loading...",
            "playing": f"Start ASL: {sign_label}"}.get(state, "Start ASL video")


def to_screen(rect, view, layout_size):
    """Layout rect (x, y, w, h) -> screen pixels, given where the whole layout
    (layout_size) is shown on screen: view = (x, y, w, h)."""
    if rect is None or view is None:
        return None
    kx, ky = view[2] / layout_size[0], view[3] / layout_size[1]
    return (int(view[0] + rect[0] * kx), int(view[1] + rect[1] * ky),
            max(1, int(rect[2] * kx)), max(1, int(rect[3] * ky)))


def watch_url(sign_id) -> str | None:
    vid = video_id(sign_id)
    return f"https://www.youtube.com/watch?v={vid}" if vid else None


# ---------------------------------------------------------------- local player page
# token -> what its page should show: {"vid", "label", "ready" (vid the page shows)}
_channels: dict[str, dict] = {}
_lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        url = urlparse(self.path)
        q = parse_qs(url.query)
        token = (q.get("p") or [""])[0]
        with _lock:
            ch = _channels.get(token)
            if ch is not None and url.path == "/state":
                got = (q.get("ready") or [""])[0]
                ch["ready"] = got if _ID.match(got) else None
                body = json.dumps({"vid": ch["vid"], "label": ch["label"]}).encode()
                return self._send(body, "application/json")
        if ch is not None and url.path == "/player":
            return self._send(PLAYER_HTML.format(token=token, reveal=REVEAL_MS).encode(), "text/html")
        self.send_error(404)

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):    # keep the console quiet
        pass


_server: ThreadingHTTPServer | None = None


def _port() -> int:
    global _server
    with _lock:
        if _server is None:
            _server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            _server.daemon_threads = True
            threading.Thread(target=_server.serve_forever, daemon=True, name="startasl-http").start()
        return _server.server_address[1]


def open_channel() -> str:
    token = secrets.token_hex(8)
    with _lock:
        _channels[token] = {"vid": None, "label": "", "ready": None}
    return token


def set_clip(token, sign_id, label=None) -> None:
    """Point a player page at a sign's clip (no-op if it already shows it)."""
    vid = video_id(sign_id)
    with _lock:
        ch = _channels.get(token)
        if ch is not None and vid and ch["vid"] != vid:
            ch.update(vid=vid, label=re.sub(r"[^\w -]", "", label or sign_id.replace("-", " "))[:30],
                      ready=None)


def is_ready(token) -> bool:
    """True once the page shows the current clip with YouTube's overlays gone."""
    with _lock:
        ch = _channels.get(token)
        return bool(ch and ch["vid"] and ch["ready"] == ch["vid"])


def close_channel(token) -> None:
    with _lock:
        _channels.pop(token, None)


def player_url(token) -> str:
    return f"http://127.0.0.1:{_port()}/player?p={token}"


# ---------------------------------------------------------------- Win32 helpers
_IS_WIN = sys.platform == "win32"
if _IS_WIN:
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _user32.SetFocus.argtypes = [wintypes.HWND]
    _user32.GetDpiForWindow.argtypes = [wintypes.HWND]
    _user32.WindowFromPoint.argtypes = [wintypes.POINT]
    _user32.WindowFromPoint.restype = wintypes.HWND
    _user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
    _user32.GetAncestor.restype = wintypes.HWND
    _user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    _user32.FindWindowW.restype = wintypes.HWND
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [_EnumProc, wintypes.LPARAM]
    _HWND_TOPMOST = wintypes.HWND(-1)
    _SWP_NOACTIVATE, _SWP_SHOWWINDOW = 0x0010, 0x0040
    _SW_HIDE, _SW_SHOWNOACTIVATE = 0, 4
    _SWP_NOSIZE, _SWP_FRAMECHANGED = 0x0001, 0x0020
    _GWL_EXSTYLE, _WS_EX_TOOLWINDOW, _WS_EX_NOACTIVATE, _WS_EX_APPWINDOW = -20, 0x80, 0x08000000, 0x40000
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]


def cursor_pos():
    """Global cursor position in screen pixels, or None off Windows."""
    if not _IS_WIN:
        return None
    pt = wintypes.POINT()
    return (pt.x, pt.y) if _user32.GetCursorPos(ctypes.byref(pt)) else None


def root_window_at(x, y):
    if not _IS_WIN:
        return None
    h = _user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    return _user32.GetAncestor(h, 2) if h else None          # GA_ROOT


def find_window(title: str):
    """HWND of a top-level window by exact title (e.g. the OpenCV window), or None."""
    return _user32.FindWindowW(None, title) or None if _IS_WIN else None


def client_rect_on_screen(hwnd):
    """(x, y, w, h) of a window's client area in screen pixels, or None."""
    if not _IS_WIN or not hwnd or not _user32.IsWindow(hwnd):
        return None
    rc = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    pt = wintypes.POINT(0, 0)
    _user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, rc.right - rc.left, rc.bottom - rc.top


def _window_rect(hwnd):
    rc = wintypes.RECT()
    if not hwnd or not _user32.GetWindowRect(hwnd, ctypes.byref(rc)):
        return None
    return rc.left, rc.top, rc.right, rc.bottom


def _windows_of(pid: int) -> list:
    found = []

    def cb(hwnd, _):
        p = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and _user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(64)
            _user32.GetClassNameW(hwnd, buf, 64)
            if buf.value.startswith("Chrome_WidgetWin"):
                found.append(hwnd)
        return True
    _user32.EnumWindows(_EnumProc(cb), 0)
    return found


def find_edge() -> str | None:
    if not _IS_WIN:
        return None
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            p = os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
            if os.path.isfile(p):
                return p
    return shutil.which("msedge")


def available() -> bool:
    return find_edge() is not None


# ---------------------------------------------------------------- the pop-up
EDGE_FLAGS = [
    "--no-first-run", "--no-default-browser-check", "--disable-sync",
    "--autoplay-policy=no-user-gesture-required",
    # keep playing while parked off-screen
    "--disable-features=CalculateNativeWinOcclusion,Translate",
    "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling", "--disable-background-media-suspend",
]


class VideoPopup:
    """One small Edge window that plays Start ASL clips while a tile is hovered.

    Each frame the host calls ``update(sign_id, tile_screen_rect, host_hwnd, now)``:
    sign_id is the current word sign (None: no tile), tile_screen_rect the tile's
    (x, y, w, h) in screen pixels. The window starts (off-screen) as soon as a
    sign with a clip comes up, shows just above the tile after a short hover,
    stays while the cursor is on the tile or the pop-up, and goes back off-screen
    shortly after it leaves. Returns the tile state: "idle", "loading" or "playing".
    """

    def __init__(self, edge: str | None = None):
        self.edge = edge if edge is not None else find_edge()
        self.proc: subprocess.Popen | None = None
        self.hwnd = None
        self.token = None
        self.sign = None                  # clip the page is showing
        self.shown = False
        self.shown_at = 0.0
        self.hover_since = None
        self.away_since = None
        self.idle_since = None
        self.host = None
        self.area = None                  # screen rect the video must sit in (None: just above the tile)
        self.fixed = None                 # pinned: the screen rect (x, y, w, h) the video fills
        self._settled_at = 0.0
        self._profile = os.path.join(tempfile.gettempdir(), "signoff-startasl-popup")

    @property
    def supported(self) -> bool:
        return _IS_WIN and self.edge is not None

    # -- per-frame
    def hovering(self, tile, cur) -> bool:
        if cur is None or tile is None:
            return False
        x, y, w, h = tile
        if x <= cur[0] < x + w and y <= cur[1] < y + h:
            under = root_window_at(*cur)              # our window, not something covering it
            return self.host is None or under in (None, self.host, self.hwnd)
        if self.shown and self.hwnd is not None:
            r = _window_rect(self.hwnd)
            if r and r[0] <= cur[0] < r[2] and r[1] <= cur[1] < r[3]:
                return True
        return False

    def update(self, sign_id, tile, host_hwnd, now, area=None, pinned=False) -> str:
        """``area`` (screen x, y, w, h): where the video goes - it is sized to fit inside and placed at
        its top, e.g. over a side panel so it never covers the camera. None: just above the tile.

        ``pinned``: no hovering - the video fills ``tile`` (a screen rect) and stays there, looping,
        for as long as the game window is the active one (it hides while you're in another app)."""
        if not self.supported:
            return "idle"
        self.host = host_hwnd
        self.area = area
        if not pinned and self.fixed is not None:     # back to the hover tile
            self._hide()
            self.fixed = None
        if self.proc is not None and self.proc.poll() is not None:
            self._forget()                            # the user closed the window
        if sign_id is None or video_id(sign_id) is None or tile is None:
            self.hover_since = None
            self._hide()
            self.idle_since = self.idle_since or now
            if self.proc is not None and now - self.idle_since > IDLE_CLOSE:
                self.close()
            return "idle"
        self.idle_since = None
        self._warm(sign_id)
        if self.proc is not None and self.hwnd is None:
            self._find_window()
        if self.shown and self.hwnd is not None and _user32.IsIconic(self.hwnd):
            self.shown = False                           # minimized by hand: show it again on hover
        if pinned:
            return self._pinned(tile, now)
        if self.hovering(tile, cursor_pos()):
            self.away_since = None
            self.hover_since = self.hover_since or now
            if now - self.hover_since >= OPEN_DELAY and self.hwnd is not None:
                if not self.shown:
                    self._show(tile)
                elif time.perf_counter() - self.shown_at < 2.0:
                    self._settle(tile)
        else:
            self.hover_since = None
            if self.shown:
                self.away_since = self.away_since or now
                if now - self.away_since >= CLOSE_DELAY:
                    self._hide()
        if self.shown:
            return "playing" if is_ready(self.token) else "loading"
        return "loading" if self.hover_since is not None else "idle"

    def _pinned(self, rect, now) -> str:
        self.hover_since = self.away_since = None
        rect = tuple(int(v) for v in rect)
        if rect != self.fixed:
            self.fixed, self._settled_at = rect, -1e9
        if self.hwnd is None:
            return "loading"
        if not self._host_active():
            self._hide()                                 # you're in another app: don't float over it
            return "idle"
        if not self.shown:
            self._show(rect)
            self._settled_at = now
        elif now - self._settled_at >= 0.25:             # the game window moved / Edge nudged it
            self._settle(rect)
            self._settled_at = now
        return "playing" if is_ready(self.token) else "loading"

    def _host_active(self) -> bool:
        if not self.host:
            return True
        if _user32.IsIconic(self.host):
            return False
        return _user32.GetForegroundWindow() in (self.host, self.hwnd)

    # -- internals
    def size(self):
        """Pop-up (w, h) in screen pixels, scaled like the game window."""
        dpi = 96
        if _IS_WIN and self.host:
            try:
                dpi = _user32.GetDpiForWindow(self.host) or 96
            except (AttributeError, OSError):
                pass
        if self.fixed is not None:
            return self.fixed[2], self.fixed[3]
        k = dpi / 96
        w = int(POPUP_W * k)
        if self.area is not None:                     # fit the area (width and height)
            ax, ay, aw, ah = self.area
            w = min(w, int(aw), int((ah - TITLE_H * k) * 16 / 9))
        return w, int(w * 9 / 16 + TITLE_H * k)

    def _place(self, tile):
        if self.fixed is not None:
            return self.fixed
        x, y, w, h = tile
        pw, ph = self.size()
        if self.area is not None:                     # centred at the top of its area
            ax, ay, aw, ah = self.area
            return int(ax + (aw - pw) / 2), int(ay), pw, ph
        px = x + w - pw
        py = y - ph - 8
        if py < 0:                                       # no room above: sit beside it
            py, px = max(0, y + h - ph), x - pw - 8
        return int(px), int(py), pw, ph

    def _warm(self, sign_id):
        """Make sure Edge runs (off-screen) and its page shows this sign's clip."""
        if self.proc is None:
            self.token = open_channel()
            set_clip(self.token, sign_id)
            pw, ph = self.size()
            args = [self.edge, f"--app={player_url(self.token)}", f"--user-data-dir={self._profile}",
                    *EDGE_FLAGS, f"--window-position={OFFSCREEN},{OFFSCREEN}",
                    f"--window-size={pw},{ph}"]
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = _SW_SHOWNOACTIVATE
            try:
                self.proc = subprocess.Popen(args, startupinfo=si, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
            except OSError:
                self.edge = None
                close_channel(self.token)
                self.token = None
                return
            self.sign = sign_id
        elif sign_id != self.sign:
            set_clip(self.token, sign_id)
            self.sign = sign_id

    def _find_window(self):
        wins = _windows_of(self.proc.pid)
        if not wins:
            return
        self.hwnd = wins[0]
        # no taskbar button, never takes focus when clicked
        ex = _user32.GetWindowLongW(self.hwnd, _GWL_EXSTYLE)
        _user32.SetWindowLongW(self.hwnd, _GWL_EXSTYLE,
                               (ex | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE) & ~_WS_EX_APPWINDOW)
        self._park()
        self._give_back_focus()

    def _unminimize(self):
        if _user32.IsIconic(self.hwnd):                  # someone clicked its minimize button
            _user32.ShowWindow(self.hwnd, _SW_SHOWNOACTIVATE)

    def _park(self):
        self._unminimize()                               # keep it playing while parked
        pw, ph = self.size()
        _user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, OFFSCREEN, OFFSCREEN, pw, ph,
                             _SWP_NOACTIVATE | _SWP_SHOWWINDOW | _SWP_FRAMECHANGED)

    def _show(self, tile):
        self._unminimize()
        px, py, pw, ph = self._place(tile)
        _user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, px, py, pw, ph,
                             _SWP_NOACTIVATE | _SWP_SHOWWINDOW)
        self.shown, self.shown_at = True, time.perf_counter()
        self._give_back_focus()

    def _settle(self, tile):
        """Re-place the pop-up if Edge moved it, and keep the keyboard on the game."""
        px, py, pw, ph = self._place(tile)
        if _window_rect(self.hwnd) != (px, py, px + pw, py + ph):
            _user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, px, py, pw, ph,
                                 _SWP_NOACTIVATE | _SWP_SHOWWINDOW)
        self._give_back_focus()

    def _hide(self):
        self.away_since = None
        if self.shown and self.hwnd is not None:
            self._park()
            self._give_back_focus()
        self.shown = False

    def _give_back_focus(self):
        """Edge activates its window when it starts; hand the keyboard back to the game.
        Windows only lets the foreground thread change the foreground window, so join
        its input queue for the call (a no-op when the game already has focus)."""
        fg = _user32.GetForegroundWindow()
        if not self.host or fg == self.host or (fg and fg != self.hwnd):
            return
        me = _kernel32.GetCurrentThreadId()
        theirs = _user32.GetWindowThreadProcessId(fg, None)
        attached = theirs and theirs != me and _user32.AttachThreadInput(me, theirs, True)
        try:
            _user32.SetForegroundWindow(self.host)
            _user32.SetFocus(self.host)
        finally:
            if attached:
                _user32.AttachThreadInput(me, theirs, False)

    def _forget(self):
        if self.token:
            close_channel(self.token)
        self.proc, self.hwnd, self.token, self.sign = None, None, None, None
        self.shown, self.hover_since, self.away_since = False, None, None

    def close(self):
        p = self.proc
        self._forget()
        if p is not None and p.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError):
                p.kill()
