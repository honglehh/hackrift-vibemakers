"""Guided word-sign tracking: shape + place first, then the movement.

Matching a whole sign in one go turned out too strict for real hands, and gave
no feedback while you sign. This works like the J / Z drawing instead:

1. SHAPE  - make the sign's starting handshape at the right place (forehead,
            chin, chest... measured from your face). Hold it ~0.25 s.
            The ring fills to 30 %.
2. MOVE   - do the movement. A trail follows your hand and the ring fills as
            you go: a slide in the right direction, taps / shakes back and
            forth, a circle, a still hold, or a change of handshape (NO, MILK,
            UNDERSTAND). At 100 % the sign counts.

Handshape is compared loosely - finger curl and thumb contacts, not the exact
angle of the hand - because the place and the movement carry most of a sign.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .wordsigns import BY_ID, WordSign, handshape_features

ARM_SECONDS = 0.25          # hold shape + place this long to start
ARM_SHARE = 0.3             # ring share of the first stage
LOST_SECONDS = 0.6          # hand gone this long -> start over
STALL_SECONDS = 3.0         # no progress this long -> start over
HOLD_SECONDS = 0.7          # still signs: hold this long after arming
SHAPE_TOL = 0.2             # mean finger-straightness difference allowed
SHAPE_TOL_MAX = 0.42        # ... and for the worst finger

# Where on the body, in face units from the nose (x sideways, y down; 1 = face height).
PLACES = {
    "forehead": {"v": (-1.4, -0.15), "u": 1.1, "aim": (0.0, -0.7), "name": "forehead"},
    "face": {"v": (-1.1, 0.9), "u": 1.4, "aim": (0.35, 0.0), "name": "face"},
    "chin": {"v": (-0.2, 1.0), "u": 0.9, "aim": (0.0, 0.5), "name": "chin / mouth"},
    "chest": {"v": (0.75, 3.6), "u": 2.2, "aim": (0.0, 1.7), "name": "chest"},
}

# The part of the hand that touches the place.
CONTACT = {
    "MOTHER": 4, "FATHER": 4, "FINE": 4,
    "THANK-YOU": 12, "GOOD": 12, "BAD": 12, "KNOW": 12, "EAT": 8, "HOME": 8, "WHY": 12,
    "HELLO": 8, "WATER": 8, "WHO": 8, "DEAF": 8, "ME": 8, "DRINK": 4, "UNDERSTAND": 5,
}
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def finger_profile(features) -> np.ndarray:
    """Straightness of thumb..pinky (0.5 curled .. 1 straight) and the gap from
    the thumb tip to the index / middle tips in palm lengths."""
    p = np.asarray(features, dtype=float).reshape(21, 3)
    palm = float(np.linalg.norm(p[9] - p[0])) or 1.0
    out = []
    for ch in CHAINS:
        bones = sum(np.linalg.norm(p[b] - p[a]) for a, b in zip(ch, ch[1:]))
        out.append(float(np.linalg.norm(p[ch[-1]] - p[ch[0]]) / max(bones, 1e-6)))
    out.append(min(float(np.linalg.norm(p[4] - p[8])) / palm, 1.5))
    out.append(min(float(np.linalg.norm(p[4] - p[12])) / palm, 1.5))
    return np.asarray(out)


def shape_distance(live, ref) -> tuple[float, float]:
    """(mean, worst) difference of the four fingers' straightness, with the thumb
    and the thumb contacts counted at a lower weight."""
    a, b = finger_profile(live), finger_profile(ref)
    fingers = np.abs(a[1:5] - b[1:5])
    thumb = abs(a[0] - b[0]) * 0.5
    contacts = np.abs(a[5:] - b[5:]) * 0.25
    mean = float((fingers.sum() + thumb + contacts.sum()) / 6.0)
    return mean, float(fingers.max())


def shape_ok(live, ref, tol=SHAPE_TOL, tol_max=SHAPE_TOL_MAX) -> bool:
    mean, worst = shape_distance(live, ref)
    return mean <= tol and worst <= tol_max


# ---- motion plan ----------------------------------------------------------------
def _dir_words(d) -> str:
    x, y = d
    horiz = "right" if x > 0 else "left"
    vert = "down" if y > 0 else "up"
    if abs(x) > 2 * abs(y):
        return horiz
    if abs(y) > 2 * abs(x):
        return vert
    return f"{vert} and {horiz}"


@dataclass
class Motion:
    kind: str                 # still | line | repeat | circle
    need: float = 0.0         # path length needed (hand lengths)
    direction: np.ndarray | None = None
    axis: np.ndarray | None = None
    turn: float = 0.0         # degrees of turning needed (circles)
    hint: str = ""


def plan_motion(sign: WordSign) -> Motion:
    pts = np.asarray(sign.path, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return Motion("still", hint="hold it still")
    seg = np.diff(pts, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    total = float(lens.sum())
    net_v = pts[-1] - pts[0]
    net = float(np.linalg.norm(net_v))
    # turning: sum of direction changes between segments
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    d_ang = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    turning = float(np.degrees(d_ang.sum())) if len(d_ang) else 0.0
    reversals = int(np.sum(np.degrees(d_ang) > 150))
    if reversals >= 1:
        cov = np.cov(seg.T) if len(seg) > 1 else np.eye(2)
        w, v = np.linalg.eigh(cov)
        axis = v[:, int(np.argmax(w))]
        kind = "nod" if abs(axis[1]) > abs(axis[0]) else "shake"
        hint = {"nod": "now tap / nod it up and down", "shake": "now shake it side to side"}[kind]
        return Motion("repeat", need=0.55 * total, axis=axis, hint=hint)
    if net >= 0.6 * total:
        d = net_v / max(net, 1e-9)
        return Motion("line", need=0.55 * net, direction=d, hint=f"now move it {_dir_words(d)}")
    return Motion("circle", need=0.5 * total, turn=min(250.0, 0.55 * turning),
                  hint="now move it in a circle" if turning > 300 else "now make the arc")


# ---- live tracking -------------------------------------------------------------------
@dataclass
class GuideState:
    stage: str = "shape"      # shape | move | done
    progress: float = 0.0     # 0..1, for the ring
    hint: str = ""
    shape_ok: bool = False
    place_ok: bool | None = None   # None = no face to check against
    trail: list = field(default_factory=list)   # pixel points of the movement
    aim: tuple | None = None       # pixel point where the sign starts (from the face)
    aim_radius: float = 0.0


class SignGuide:
    """Track one target sign. Feed it every frame; ``state`` drives the UI and
    ``state.stage == "done"`` means the sign was made."""

    def __init__(self, sign_id: str, ref_start=None, ref_end=None):
        self.sign: WordSign = BY_ID[sign_id]
        self.sign_id = sign_id
        self.ref_start = np.asarray(ref_start if ref_start is not None
                                    else handshape_features(*self.sign.start))
        end = self.sign.end
        self.ref_end = (np.asarray(ref_end) if ref_end is not None else
                        handshape_features(*end) if end else None)
        self.motion = plan_motion(self.sign)
        self.contact = CONTACT.get(sign_id, 9)
        self.place = PLACES.get(self.sign.place)
        self.reset()

    def reset(self) -> None:
        self.state = GuideState()
        self._arm_since = None
        self._seen = None
        self._path: list = []          # (t, x, y) signer view, hand lengths
        self._best = 0.0
        self._best_at = 0.0
        self._end_seen = False
        self._scale = 1.0
        self._hold_from = None

    # -- checks
    def _place_ok(self, pix, face):
        if self.place is None:
            return True
        if face is None:
            return None
        u, v = face.rel(pix)
        lo, hi = self.place["v"]
        return bool(lo <= v <= hi and abs(u) <= self.place["u"])

    def update(self, hand, face, t: float, mirror: bool) -> GuideState:
        """hand: HandObservation or None; face: asl.face.Face or None;
        mirror: True to flip x into the signer's view (as for J / Z)."""
        st = self.state
        if self.place is not None and face is not None:
            ax, ay = self.place["aim"]
            st.aim = face.at(ax if not mirror else -ax, ay)
            st.aim_radius = 0.45 * face.height if self.sign.place != "chest" else 0.8 * face.height
        else:
            st.aim = None
        if st.stage == "done":
            return st
        if hand is None:
            if self._seen is not None and t - self._seen > LOST_SECONDS:
                self.reset()
                self.state.aim, self.state.aim_radius = st.aim, st.aim_radius
                self.state.hint = "show your hand"
            return self.state
        self._seen = t
        pix = np.asarray(hand.pixels)[self.contact]
        st.shape_ok = bool(shape_ok(hand.features, self.ref_start))
        st.place_ok = self._place_ok(pix, face)
        if st.stage == "shape":
            return self._arming(hand, st, t, mirror, pix)
        return self._moving(hand, st, t, mirror, pix)

    def _arming(self, hand, st, t, mirror, pix):
        good = st.shape_ok and st.place_ok is not False
        if not good:
            self._arm_since = None
            st.progress = 0.0
            if not st.shape_ok:
                st.hint = "make the starting hand shape (see the picture)"
            else:
                st.hint = f"now put it at your {self.place['name']}"
            return st
        self._arm_since = self._arm_since if self._arm_since is not None else t
        held = t - self._arm_since
        st.progress = ARM_SHARE * min(1.0, held / ARM_SECONDS)
        st.hint = "good - hold it..."
        if held >= ARM_SECONDS:
            st.stage = "move"
            raw = np.asarray(hand.raw, dtype=float)[:, :2]
            self._scale = float(np.max(np.linalg.norm(raw - raw[0], axis=1))) or 1.0
            self._path = [self._point(hand, t, mirror)]
            st.trail = [tuple(map(float, pix))]
            self._best, self._best_at = 0.0, t
            self._hold_from = t
            st.hint = self.motion.hint + (" and change the hand shape" if self.ref_end is not None
                                          and self.motion.kind != "still" else "")
            if self.motion.kind == "still" and self.ref_end is not None:
                st.hint = "now change the hand shape"
        return st

    def _point(self, hand, t, mirror):
        raw = np.asarray(hand.raw, dtype=float)
        x, y = raw[self.contact, 0], raw[self.contact, 1]
        return (t, (-x if mirror else x) / self._scale, y / self._scale)

    def _moving(self, hand, st, t, mirror, pix):
        self._path.append(self._point(hand, t, mirror))
        st.trail.append(tuple(map(float, pix)))
        st.trail = st.trail[-90:]
        if self.ref_end is not None and shape_ok(hand.features, self.ref_end, 0.24, 0.5):
            if len(self._path) > 3:
                self._end_seen = True
        frac = self._motion_progress(st, t)
        if self.ref_end is not None and not self._end_seen:
            frac = min(frac, 0.8)           # the hand shape still has to change
        if frac > self._best + 0.02:
            self._best, self._best_at = frac, t
        elif t - self._best_at > STALL_SECONDS:
            self.reset()
            self.state.hint = "start again: hand shape + place"
            return self.state
        st.progress = ARM_SHARE + (1 - ARM_SHARE) * max(frac, self._best * 0.98)
        if frac >= 1.0:
            st.stage, st.progress, st.hint = "done", 1.0, "yes!"
        return st

    def _motion_progress(self, st, t) -> float:
        m = self.motion
        p = np.array([(x, y) for _, x, y in self._path])
        if len(p) >= 3:                      # light smoothing against jitter
            k = np.ones(3) / 3
            p = np.stack([np.convolve(np.pad(p[:, i], 1, mode="edge"), k, "valid")
                          for i in range(2)], axis=1)
        if m.kind == "still":
            if self.ref_end is not None:
                return 1.0 if self._end_seen else 0.5
            moved = float(np.max(np.linalg.norm(p - p[0], axis=1))) if len(p) else 0.0
            if moved > 0.6 or not st.shape_ok:
                self._hold_from = t
            return min(1.0, (t - self._hold_from) / HOLD_SECONDS)
        if len(p) < 2:
            return 0.0
        steps = np.diff(p, axis=0)
        if m.kind == "line":
            return float(np.clip(np.dot(p[-1] - p[0], m.direction) / m.need, 0, 1))
        if m.kind == "repeat":
            along = steps @ m.axis
            travel = float(np.abs(along).sum())
            moving = along[np.abs(along) > 0.01]
            flips = int(np.sum(np.diff(np.sign(moving)) != 0)) if len(moving) > 1 else 0
            frac = travel / m.need
            return float(min(frac, 1.0 if flips >= 1 else 0.85))
        # circle / arc: distance travelled and how far the direction has turned
        travel = float(np.linalg.norm(steps, axis=1).sum())
        big = steps[np.linalg.norm(steps, axis=1) > 0.015]
        turned = 0.0
        if len(big) > 1:
            ang = np.arctan2(big[:, 1], big[:, 0])
            d = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
            turned = abs(float(np.degrees(d.sum())))
        frac_t = turned / m.turn if m.turn > 1 else 1.0
        return float(min(travel / m.need, frac_t, 1.0))

