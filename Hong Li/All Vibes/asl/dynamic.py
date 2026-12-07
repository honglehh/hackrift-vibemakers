"""Motion recognition for the two dynamic letters, J and Z.

A rolling buffer stores the pinky tip (landmark 20, for J) and index tip
(landmark 8, for Z) in hand-size units. Each frame, recent windows of the
buffer are resampled and compared with a template stroke; a letter fires
only if the stroke matches, is long enough, and was made with the right
handshape (pinky-only for J, index-only for Z) for most of the window.

Coordinates are the mirrored selfie view (x right, y down), so the signer
draws letters as they see them on screen. Left hands are mirrored in x.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

import config
from .features import finger_extension


def _resample(path: np.ndarray, n: int = 16) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = seg.sum()
    if total < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    cum = np.concatenate([[0], np.cumsum(seg)])
    targets = np.linspace(0, total, n)
    return np.stack([np.interp(targets, cum, path[:, k]) for k in range(2)], axis=1)


def _normalize_shape(path: np.ndarray) -> np.ndarray:
    p = path - path.mean(axis=0)
    span = np.max(p.max(axis=0) - p.min(axis=0))
    return p / span if span > 1e-9 else p


def _template(points) -> np.ndarray:
    return _normalize_shape(_resample(np.array(points, dtype=float), 64))


# J: straight down, then hook to the left (toward the body) and up.
_J_POINTS = [(0, 0), (0, 0.45), (0, 0.8)] + [
    (-0.25 + 0.25 * np.cos(a), 0.8 + 0.25 * np.sin(a)) for a in np.linspace(0, np.pi, 8)
]
# Z: right, diagonal down-left, right.
_Z_POINTS = [(0, 0), (1, 0), (0, 1), (1, 1)]

TEMPLATES = {"J": _template(_J_POINTS), "Z": _template(_Z_POINTS)}
TRACKED_TIP = {"J": 20, "Z": 8}
HANDSHAPE = {  # index, middle, ring, pinky extended?
    "J": (False, False, False, True),
    "Z": (True, False, False, False),
}


@dataclass
class DynamicResult:
    letter: str
    score: float


class DynamicRecognizer:
    def __init__(self, maxlen: int = config.DYNAMIC_BUFFER_FRAMES):
        self.frames: deque = deque(maxlen=maxlen)

    def reset(self) -> None:
        self.frames.clear()

    def update(self, raw_points: np.ndarray, features: np.ndarray, handedness: str) -> None:
        """raw_points: (21,3) aspect-corrected image coords; features: normalised 63."""
        pts = np.asarray(raw_points, dtype=float)[:, :2].copy()
        scale = float(np.max(np.linalg.norm(pts - pts[0], axis=1))) or 1.0
        if handedness.lower().startswith("l"):
            pts[:, 0] *= -1.0
        self.frames.append({
            "tips": {k: pts[i] / scale for k, i in TRACKED_TIP.items()},
            "shape": tuple(finger_extension(features)),
        })

    def mark_gap(self) -> None:
        """Hand lost: a stroke cannot continue across missing frames."""
        self.frames.clear()

    def _match(self, letter: str) -> float:
        n = len(self.frames)
        if n < config.DYNAMIC_MIN_FRAMES:
            return 0.0
        frames = list(self.frames)
        best = 0.0
        for start in range(0, n - config.DYNAMIC_MIN_FRAMES + 1, 2):
            window = frames[start:]
            shape_ok = np.mean([f["shape"] == HANDSHAPE[letter] for f in window])
            if shape_ok < config.DYNAMIC_HANDSHAPE_RATIO:
                continue
            path = np.array([f["tips"][letter] for f in window])
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            if length < config.DYNAMIC_MIN_PATH:
                continue
            cand = _normalize_shape(_resample(path, 64))
            dist = float(np.mean(np.linalg.norm(cand - TEMPLATES[letter], axis=1)))
            # mean point distance 0 -> 1.0; 0.35 (shape-normalised units) -> 0.0.
            # A plain downward line scores ~0.45 vs J, an unfinished "7" < 0 vs Z.
            best = max(best, 1.0 - dist / 0.35)
        return float(np.clip(best, 0.0, 1.0))

    def detect(self) -> DynamicResult | None:
        scores = {k: self._match(k) for k in TEMPLATES}
        letter = max(scores, key=scores.get)
        if scores[letter] >= config.DYNAMIC_MATCH_THRESHOLD:
            self.reset()
            return DynamicResult(letter, scores[letter])
        return None

    def scores(self) -> dict[str, float]:
        return {k: self._match(k) for k in TEMPLATES}
