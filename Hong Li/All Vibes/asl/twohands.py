"""Two hands in the picture: which one is signing?

MediaPipe can now report two hands. Letters are fingerspelled with one hand, so
the game needs to read the *signing* hand and ignore the other one - even when
the other hand is raised, bigger in the picture or briefly in front.
``HandPicker.pick`` decides, frame by frame:

* **stick with the hand you were signing with** - the hand nearest to where the
  signing hand just was keeps the job, so the choice doesn't flicker;
* **your signing hand** (``config.SIGNING_HAND``: "Right", "Left" or "auto").
  "auto" learns it: whichever hand you use when only one is up;
* **the raised hand** - the hand held higher (fingerspelling happens up by the
  shoulder, a resting hand hangs lower);
* **the bigger hand**, as a tie-breaker.

It also reports when the two hands **overlap** (one in front of the other). The
landmarks of an overlapped hand are unreliable, so letters aren't read then;
word signs, where the hands often touch (HELP, SCHOOL), still are.

The same hand reported twice (it happens when hands move fast) is merged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config

STICK_FOR = 0.6        # seconds a hand that left keeps its claim to "signing hand"
OVERLAP = 0.3          # share of the smaller hand's box covered by the other hand
LEARN = 0.01           # how fast "auto" learns your signing hand (per one-hand frame)


def _box(hand) -> tuple:
    p = np.asarray(hand.pixels, dtype=float)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _size(hand) -> float:
    p = np.asarray(hand.pixels, dtype=float)
    return max(float(np.linalg.norm(p[9] - p[0])), 1.0)


def overlap(a, b) -> float:
    """How much of the smaller hand's box the other hand's box covers (0..1)."""
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    smaller = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
    return iw * ih / smaller if smaller > 1e-6 else 0.0


def same_hand(a, b) -> bool:
    """Two reports of one hand: wrists together and the boxes nearly the same."""
    wrist = float(np.linalg.norm(np.asarray(a.pixels[0], float) - np.asarray(b.pixels[0], float)))
    return wrist < 0.35 * min(_size(a), _size(b)) and overlap(a, b) > 0.7


@dataclass
class Picked:
    hand: object = None        # the signing hand (letters, J/Z, guided word signs read this one)
    other: object = None       # the other hand, if it's in the picture
    overlap: bool = False      # the hands overlap: the signing hand's landmarks can't be trusted
    switched: bool = False     # the signing hand just changed to the hand that was "other"


class HandPicker:
    def __init__(self, prefer: str | None = None):
        self.prefer = prefer                    # None: config.SIGNING_HAND
        self.right_share = 0.7                  # "auto": how often your lone hand is the right one
        self._last = None                       # (wrist px, hand size, time) of the signing hand
        self._last_other = None                 # wrist px of the other hand

    @property
    def signing_hand(self) -> str:
        """"Right" or "Left": the hand that signs (set, or learned when "auto")."""
        want = str(self.prefer or getattr(config, "SIGNING_HAND", "auto")).capitalize()
        if want in ("Right", "Left"):
            return want
        return "Right" if self.right_share >= 0.5 else "Left"

    def reset(self) -> None:
        self._last = self._last_other = None

    def pick(self, hands, t: float) -> Picked:
        hands = list(hands or [])
        merged = []
        for h in sorted(hands, key=lambda o: -float(getattr(o, "score", 1.0))):
            if not any(same_hand(h, k) for k in merged):
                merged.append(h)
        hands = merged[:2]
        if not hands:
            return Picked()
        if len(hands) == 1:
            h = hands[0]
            switched = self._near_other(h, t)
            self._learn(h)
            self._remember(h, None, t)
            return Picked(h, None, False, switched)
        a, b = hands
        sa, sb = self._score(a, b, t), self._score(b, a, t)
        hand, other = (a, b) if sa >= sb else (b, a)
        switched = self._near_other(hand, t)
        self._remember(hand, other, t)
        return Picked(hand, other, overlap(hand, other) > OVERLAP, switched)

    # -- helpers
    def _score(self, h, rival, t) -> float:
        s = 0.0
        if self._last is not None and t - self._last[2] <= STICK_FOR:        # keeps the job
            (lx, ly), size, _ = self._last
            d = float(np.hypot(h.pixels[0][0] - lx, h.pixels[0][1] - ly)) / size
            s += 3.0 * max(0.0, 1.0 - d / 1.5)
        if str(h.handedness).capitalize() == self.signing_hand:
            s += 1.0
        my = float(np.mean(np.asarray(h.pixels, float)[:, 1]))
        ry = float(np.mean(np.asarray(rival.pixels, float)[:, 1]))
        if ry - my > 0.3 * _size(h):                                         # held higher
            s += 0.6
        if _size(h) > 1.15 * _size(rival):
            s += 0.3
        return s

    def _near_other(self, h, t) -> bool:
        """The new signing hand is where the *other* hand was (not where the signing hand was)."""
        if self._last is None or self._last_other is None or t - self._last[2] > STICK_FOR:
            return False
        (lx, ly), size, _ = self._last
        w = np.asarray(h.pixels[0], float)
        d_sign = float(np.hypot(w[0] - lx, w[1] - ly))
        d_other = float(np.hypot(w[0] - self._last_other[0], w[1] - self._last_other[1]))
        return d_other < d_sign and d_other < 1.0 * size

    def _learn(self, h) -> None:
        right = str(h.handedness).lower().startswith("r")
        self.right_share += LEARN * ((1.0 if right else 0.0) - self.right_share)

    def _remember(self, hand, other, t) -> None:
        self._last = (tuple(float(v) for v in hand.pixels[0]), _size(hand), t)
        self._last_other = tuple(float(v) for v in other.pixels[0]) if other is not None else None
