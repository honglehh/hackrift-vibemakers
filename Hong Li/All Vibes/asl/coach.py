"""Sign coach: compares the player's hand with a letter's reference hand and says
what to fix, in one short instruction ("Curl your ring finger", "Tuck your thumb in").

Everything works on normalised features (wrist at the origin, unit size, left
hands mirrored), so it runs offline, per frame, in well under a millisecond.

    coach = Coach()
    hint = coach.update(live_features, reference_features, "P", pred, now)
"""
from __future__ import annotations

import math

import numpy as np

from asl.features import FINGERS, THUMB

FINGER_NAMES = ("index", "middle", "ring", "pinky")
STRAIGHT_GAP = 0.22        # straightness difference that counts as wrong
TURN_DEGREES = 55.0        # hand direction difference that counts as wrong
THUMB_GAP = 0.3            # thumb position difference (palm widths) that counts as wrong


def _pts(features) -> np.ndarray:
    return np.asarray(features, dtype=np.float32).reshape(21, 3)


def straightness(p: np.ndarray, chain) -> float:
    """1.0 = finger fully straight, ~0.3-0.5 = curled (end-to-end / bone length)."""
    bones = sum(float(np.linalg.norm(p[a] - p[b])) for a, b in zip(chain, chain[1:]))
    return float(np.linalg.norm(p[chain[-1]] - p[chain[0]])) / max(bones, 1e-6)


def _direction(p: np.ndarray) -> np.ndarray:
    """2D unit vector from the wrist to the middle knuckle (where the hand points)."""
    v = p[9, :2] - p[0, :2]
    return v / max(float(np.linalg.norm(v)), 1e-6)


def _describe(v: np.ndarray) -> str:
    ang = math.degrees(math.atan2(-v[1], v[0]))           # screen y points down
    if 45 <= ang <= 135:
        return "up"
    if -135 <= ang <= -45:
        return "down"
    return "sideways"


def _thumb_across(p: np.ndarray) -> float:
    """Where the thumb tip sits across the palm, in palm widths from the index
    knuckle: < 0 out to the side (L, Y), ~0 beside the index (A), > 0.3 across
    the fingers or palm (S, B, M)."""
    palm = max(float(np.linalg.norm(p[17] - p[5])), 1e-6)
    u = (p[17] - p[5]) / palm
    return float(np.dot(p[THUMB[-1]] - p[5], u)) / palm


def _spread(p: np.ndarray) -> float:
    """Angle in degrees between the index and middle fingers."""
    a = p[8, :2] - p[5, :2]
    b = p[12, :2] - p[9, :2]
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def advice(live, ref, target: str = "", guess: str | None = None) -> list[str]:
    """Instructions, most important first (empty = the shape already matches)."""
    p, r = _pts(live), _pts(ref)
    out: list[str] = []
    # 1. which way the hand points
    dl, dr = _direction(p), _direction(r)
    turn = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(dl, dr))))))
    if turn > TURN_DEGREES and _describe(dl) != _describe(dr):
        out.append(f"Point your fingers {_describe(dr)}")
    # 2. finger curl, biggest mistake first
    errs = []
    for name, chain in zip(FINGER_NAMES, FINGERS):
        d = straightness(p, chain) - straightness(r, chain)
        if abs(d) > STRAIGHT_GAP:
            errs.append((abs(d), name, d))
    errs.sort(reverse=True)
    if errs:
        order = {n: i for i, n in enumerate(FINGER_NAMES)}
        bent = sorted((n for _, n, d in errs if d > 0), key=order.get)   # straighter than it should be
        straight = sorted((n for _, n, d in errs if d < 0), key=order.get)
        if bent and (not straight or errs[0][2] > 0):
            out.append(f"Curl {_fingers(bent)}")
        if straight:
            out.append(f"Straighten {_fingers(straight)}")
    # 3. thumb
    tl, tr = _thumb_across(p), _thumb_across(r)
    if tl < tr - THUMB_GAP:
        out.append("Bring your thumb in across your palm" if tr > 0.15 else
                   "Bring your thumb in beside your index finger")
    elif tl > tr + THUMB_GAP:
        out.append("Move your thumb out to the side" if tr < -0.3 else
                   "Move your thumb back beside your index finger")
    # 4. index / middle spread (V vs U, K vs H...)
    if straightness(r, FINGERS[0]) > 0.85 and straightness(r, FINGERS[1]) > 0.85:
        sl, sr = _spread(p), _spread(r)
        if sr > 20 and sl < sr - 14:
            out.append("Spread your index and middle fingers apart")
        elif sr < 10 and sl > sr + 16:
            out.append("Press your index and middle fingers together")
    if guess and guess != target and out:
        out[0] = f"That looks like {guess}. {out[0]}"
    return out


def _fingers(names: list[str]) -> str:
    """["ring"] -> "your ring finger"; all four -> "all four fingers"."""
    if len(names) == 4:
        return "all four fingers"
    return f"your {_join(names)} finger{'s' if len(names) > 1 else ''}"


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


class Coach:
    """Per-frame advice that doesn't flicker: a new hint must win for a short
    while before it replaces the one on screen, and stays at least ``hold`` s."""

    def __init__(self, delay=0.35, hold=1.2):
        self.delay, self.hold = delay, hold
        self.hint: str | None = None
        self._shown_at = -math.inf
        self._candidate, self._since = None, 0.0

    def reset(self):
        self.hint, self._candidate, self._shown_at = None, None, -math.inf

    def update(self, live, ref, target: str, pred=None, now: float = 0.0) -> str | None:
        if live is None or ref is None:
            self.reset()
            return None
        guess = None
        if pred is not None and getattr(pred, "top_label", None) not in (None, target, "NONE") \
                and getattr(pred, "confidence", 0.0) >= 0.6:
            guess = pred.top_label
        tips = advice(live, ref, target, guess)
        new = tips[0] if tips else None
        if new == self.hint:
            self._candidate = None
            return self.hint
        if new != self._candidate:
            self._candidate, self._since = new, now
        if now - self._since >= self.delay and (self.hint is None or now - self._shown_at >= self.hold):
            self.hint, self._shown_at, self._candidate = new, now, None
        return self.hint
