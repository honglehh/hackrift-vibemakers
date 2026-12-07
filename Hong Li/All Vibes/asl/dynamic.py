"""Motion recognition for the two dynamic letters, J and Z.

Each letter has its own little state machine:

    idle --(handshape held still for DYNAMIC_ARM_SECONDS)--> arming --> drawing
      ^                                                                   |
      +---- handshape / hand lost for > DYNAMIC_GRACE_SECONDS, or match <-+

* Z's handshape is the index finger pointing (ring and pinky curled); J's is
  the pinky up (index and middle curled). A clenched fist, or the motion of
  raising your hand into view, therefore never starts a stroke.
* While drawing, the tracked fingertip (index tip for Z, pinky tip for J) is
  recorded from the moment of arming, for up to DYNAMIC_MAX_STROKE_SECONDS,
  so slow strokes are fine. Short tracking drop-outs are tolerated.
* The path is smoothed, resampled and compared with a template stroke.

Trajectories are converted to the SIGNER's point of view before matching, so
you draw letters as you would write them facing the camera:
  * when the camera image is not mirrored (config.FLIP_CAMERA = False) the
    camera sees your strokes reversed, so x is flipped back;
  * left hands mirror their strokes (standard for left-handed signing).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import config
from .features import finger_extension


def _resample(path: np.ndarray, n: int = 64) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = seg.sum()
    if total < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    cum = np.concatenate([[0], np.cumsum(seg)])
    targets = np.linspace(0, total, n)
    return np.stack([np.interp(targets, cum, path[:, k]) for k in range(2)], axis=1)


def _smooth(path: np.ndarray, k: int = 3) -> np.ndarray:
    """Moving average: removes tracking jitter, which slow strokes have more of."""
    if len(path) <= k:
        return path
    kernel = np.ones(k) / k
    pad = np.pad(path, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, d], kernel, mode="valid") for d in range(2)], axis=1)


def _normalize_shape(path: np.ndarray) -> np.ndarray:
    """Centre and scale into a unit box, each axis separately.

    Per-axis scaling lets a wide or tall Z match the square template. The
    smaller axis is never stretched by more than 3x, so a nearly straight
    line stays a line instead of having its jitter blown up.
    """
    p = path - path.mean(axis=0)
    span = p.max(axis=0) - p.min(axis=0)
    big = float(span.max())
    if big < 1e-9:
        return p
    return p / np.maximum(span, big / 3.0)


def _template(points) -> np.ndarray:
    return _normalize_shape(_resample(np.array(points, dtype=float)))


# Signer's view, x to the signer's right, y down.
# J: straight down, then hook toward the body (left for a right hand) and up.
_J_POINTS = [(0, 0), (0, 0.45), (0, 0.8)] + [
    (-0.25 + 0.25 * np.cos(a), 0.8 + 0.25 * np.sin(a)) for a in np.linspace(0, np.pi, 8)
]
# Z: right, diagonal down-left, right.
_Z_POINTS = [(0, 0), (1, 0), (0, 1), (1, 1)]

TEMPLATES = {"J": _template(_J_POINTS), "Z": _template(_Z_POINTS)}
TRACKED_TIP = {"J": 20, "Z": 8}
SCORE_SCALE = 0.40   # mean template distance that maps to a score of 0


def handshape_ok(letter: str, ext) -> bool:
    """ext = extended flags for (index, middle, ring, pinky).

    The middle finger (Z) and ring finger (J) are ignored because they often
    look half-open while the hand is moving.
    """
    index, middle, ring, pinky = ext
    if letter == "Z":
        return index and not ring and not pinky
    if letter == "J":
        return pinky and not index and not middle
    return False


@dataclass
class DynamicResult:
    letter: str
    score: float


@dataclass
class _Track:
    """Per-letter arming + stroke state."""
    arming: list = field(default_factory=list)   # (t, tip/scale) while handshape held
    armed_at: float | None = None
    frames: list = field(default_factory=list)   # stroke frames since arming
    lost_since: float | None = None

    def disarm(self):
        self.arming.clear()
        self.frames.clear()
        self.armed_at = None
        self.lost_since = None


class DynamicRecognizer:
    def __init__(self):
        self.tracks = {k: _Track() for k in TRACKED_TIP}

    def reset(self) -> None:
        for tr in self.tracks.values():
            tr.disarm()

    @staticmethod
    def _signer_mirror(handedness: str) -> bool:
        left = handedness.lower().startswith("l")
        unmirrored = not config.FLIP_CAMERA
        if config.REVERSE_STROKES:      # camera driver already mirrors (see config.py)
            unmirrored = not unmirrored
        return unmirrored != left

    def update(self, raw_points: np.ndarray, features: np.ndarray, handedness: str,
               t: float | None = None, pixels: np.ndarray | None = None) -> None:
        """raw_points: (21,3) aspect-corrected image coords; features: normalised 63."""
        t = time.perf_counter() if t is None else t
        pts = np.asarray(raw_points, dtype=float)[:, :2].copy()
        scale = float(np.max(np.linalg.norm(pts - pts[0], axis=1))) or 1.0
        if self._signer_mirror(handedness):
            pts[:, 0] *= -1.0
        ext = tuple(finger_extension(features))
        for letter, tr in self.tracks.items():
            i = TRACKED_TIP[letter]
            ok = handshape_ok(letter, ext)
            frame = {"t": t, "tip": pts[i], "scale": scale,
                     "px": None if pixels is None else tuple(pixels[i])}
            if tr.armed_at is None:
                self._update_arming(tr, ok, frame)
            elif ok:
                tr.lost_since = None
                tr.frames.append(frame)
            else:
                self._lost(tr, t)
                if tr.armed_at is not None:      # still within grace: keep the path going
                    tr.frames.append(frame)
            # Keep only the most recent part of a very long stroke.
            while tr.frames and t - tr.frames[0]["t"] > config.DYNAMIC_MAX_STROKE_SECONDS:
                tr.frames.pop(0)

    @staticmethod
    def _update_arming(tr: _Track, ok: bool, frame: dict) -> None:
        if not ok:
            tr.arming.clear()
            return
        tr.arming.append((frame["t"], frame["tip"] / frame["scale"], frame))
        # Look only at the last DYNAMIC_ARM_SECONDS of the held handshape.
        while tr.arming and frame["t"] - tr.arming[0][0] > config.DYNAMIC_ARM_SECONDS:
            tr.arming.pop(0)
        held = frame["t"] - tr.arming[0][0]
        tips = np.array([a[1] for a in tr.arming])
        drift = float(np.max(np.linalg.norm(tips - tips.mean(axis=0), axis=1))) if len(tips) else 0.0
        if drift > config.DYNAMIC_ARM_STILLNESS:
            # Still moving into position: restart the hold from this frame.
            tr.arming = tr.arming[-1:]
            return
        if held >= config.DYNAMIC_ARM_SECONDS * 0.95:
            tr.armed_at = frame["t"]
            tr.frames = [frame]
            tr.arming.clear()

    @staticmethod
    def _lost(tr: _Track, t: float) -> None:
        if tr.armed_at is None:
            tr.arming.clear()
            return
        tr.lost_since = tr.lost_since or t
        if t - tr.lost_since > config.DYNAMIC_GRACE_SECONDS:
            tr.disarm()

    def mark_gap(self, t: float | None = None) -> None:
        """No hand this frame: tolerated briefly while drawing, else disarm."""
        t = time.perf_counter() if t is None else t
        for tr in self.tracks.values():
            self._lost(tr, t)

    # ---- matching -------------------------------------------------------------
    def _match(self, letter: str) -> float:
        frames = self.tracks[letter].frames
        n = len(frames)
        if n < config.DYNAMIC_MIN_FRAMES:
            return 0.0
        scale = float(np.median([f["scale"] for f in frames]))      # stable hand size
        full = np.array([f["tip"] for f in frames]) / scale
        best = 0.0
        step = max(1, n // 15)         # also try later starts, in case of a false start
        for start in range(0, n - config.DYNAMIC_MIN_FRAMES + 1, step):
            path = full[start:]
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            if length < config.DYNAMIC_MIN_PATH:
                break                   # later starts are only shorter
            cand = _normalize_shape(_resample(_smooth(path)))
            dist = float(np.mean(np.linalg.norm(cand - TEMPLATES[letter], axis=1)))
            best = max(best, 1.0 - dist / SCORE_SCALE)
        return float(np.clip(best, 0.0, 1.0))

    def detect(self) -> DynamicResult | None:
        scores = self.scores()
        letter = max(scores, key=scores.get)
        if scores[letter] >= config.DYNAMIC_MATCH_THRESHOLD:
            self.reset()
            return DynamicResult(letter, scores[letter])
        return None

    def scores(self) -> dict[str, float]:
        return {k: self._match(k) for k in TEMPLATES}

    # ---- UI helpers -----------------------------------------------------------
    def state(self, letter: str) -> tuple[str, float]:
        """('idle'|'arming'|'drawing', progress 0..1 of arming)."""
        tr = self.tracks[letter]
        if tr.armed_at is not None:
            return "drawing", 1.0
        if tr.arming:
            held = tr.arming[-1][0] - tr.arming[0][0]
            return "arming", min(1.0, held / config.DYNAMIC_ARM_SECONDS)
        return "idle", 0.0

    def trail(self, letter: str) -> list:
        """Pixel positions of the fingertip since drawing started (for drawing)."""
        return [f["px"] for f in self.tracks[letter].frames if f["px"] is not None]
