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

from collections import deque

import numpy as np

from .wordsigns import BY_ID, WordSign, handshape_features

ARM_SECONDS = 0.25          # hold shape + place this long to start
ARM_SHARE = 0.3             # ring share of the first stage
LOST_SECONDS = 0.6          # hand gone this long -> start over
SHAPE_GRACE = 0.25          # a shape that slips for a moment (tracker noise) still counts this long
STALL_SECONDS = 3.0         # no progress this long -> start over
HOLD_SECONDS = 0.7          # still signs: hold this long after arming
SHAPE_TOL = 0.2             # mean finger-straightness difference allowed
SHAPE_TOL_MAX = 0.42        # ... and for the worst finger

# Where on the body, in face units from the nose (x sideways, y down; 1 = face height).
# v: allowed range down from the nose; u: how far to either side; aim / r: the dashed ring drawn on
# the camera (centre, radius). Forehead and face reach past the side of the head, so a salute at
# your temple (HELLO, FATHER) counts without covering your face.
PLACES = {
    "forehead": {"v": (-1.6, 0.3), "u": 1.6, "aim": (0.0, -0.6), "r": 0.95, "name": "forehead"},
    "face": {"v": (-1.2, 1.0), "u": 1.7, "aim": (0.0, 0.1), "r": 1.0, "name": "face"},
    "chin": {"v": (-0.2, 1.1), "u": 1.0, "aim": (0.0, 0.5), "r": 0.6, "name": "chin / mouth"},
    "chest": {"v": (0.75, 3.6), "u": 2.2, "aim": (0.0, 1.7), "r": 0.8, "name": "chest"},
}

# The part of the hand that touches the place.
CONTACT = {
    "MOTHER": 4, "FATHER": 4, "FINE": 4,
    "THANK-YOU": 12, "GOOD": 12, "BAD": 12, "KNOW": 12, "EAT": 8, "HOME": 8, "WHY": 12,
    "HELLO": 8, "WATER": 8, "WHO": 8, "DEAF": 8, "ME": 8, "DRINK": 4, "UNDERSTAND": 5,
}
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
# Handshapes led by the index finger (pointing, hooking): follow its tip, not the knuckles.
INDEX_SHAPES = {"1", "X", "D", "G", "L", "H"}


def contact_point(sign_id: str) -> int:
    """The landmark a sign's place and movement are measured at: the touching part (CONTACT), the
    index fingertip for pointing signs (YOU, WHERE, GO...), else the middle knuckle."""
    if sign_id in CONTACT:
        return CONTACT[sign_id]
    sign = BY_ID.get(sign_id)
    return 8 if sign is not None and sign.start[0] in INDEX_SHAPES else 9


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


_PROFILES: dict = {}


def _profile(features) -> np.ndarray:
    """finger_profile, remembered: free signing compares one live hand with 50 signs every frame."""
    arr = np.asarray(features, dtype=float)
    key = arr.tobytes()
    prof = _PROFILES.get(key)
    if prof is None:
        if len(_PROFILES) > 512:
            _PROFILES.clear()
        prof = _PROFILES[key] = finger_profile(arr)
    return prof


def shape_distance(live, ref) -> tuple[float, float]:
    """(mean, worst) difference of the four fingers' straightness, with the thumb
    and the thumb contacts counted at a lower weight."""
    a, b = _profile(live), _profile(ref)
    fingers = np.abs(a[1:5] - b[1:5])
    thumb = abs(a[0] - b[0]) * 0.5
    contacts = np.abs(a[5:] - b[5:]) * 0.25
    mean = float((fingers.sum() + thumb + contacts.sum()) / 6.0)
    return mean, float(fingers.max())


def shape_ok(live, ref, tol=SHAPE_TOL, tol_max=SHAPE_TOL_MAX) -> bool:
    mean, worst = shape_distance(live, ref)
    return mean <= tol and worst <= tol_max


PALM_TOL, POINT_TOL = 70.0, 65.0     # degrees a hand may be turned from the sign's own direction


def facing(features) -> tuple:
    """(palm normal, finger direction) unit vectors, with x made positive: left / right depends on
    which hand signs and on camera mirroring, so only toward / away and up / down are compared."""
    p = np.asarray(features, dtype=float).reshape(21, 3)
    n = np.cross(p[5] - p[0], p[17] - p[0])
    u = p[9] - p[0]
    out = []
    for v in (n, u):
        v = v / (np.linalg.norm(v) or 1.0)
        out.append(np.array([abs(v[0]), v[1], v[2]]))
    return tuple(out)


def orient_ok(live, ref, palm_tol=PALM_TOL, point_tol=POINT_TOL) -> bool:
    """The palm faces, and the fingers point, roughly the way the sign's hand does (in vs out,
    up vs across) - the finger-shape check alone can't tell THANK YOU from HELLO."""
    (n1, u1), (n2, u2) = facing(live), facing(ref)
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
    return ang(n1, n2) <= palm_tol and ang(u1, u2) <= point_tol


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
        self.contact = contact_point(sign_id)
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
        self._ok_at = None             # last time the start shape matched
        self._moves = 0                # frames since the sign was armed
        self._early: list = []         # (t, contact px) while arming: movement already under way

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
            st.aim_radius = self.place["r"] * face.height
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
        if shape_ok(hand.features, self.ref_start) and orient_ok(hand.features, self.ref_start):
            self._ok_at = t
        st.shape_ok = self._ok_at is not None and t - self._ok_at <= SHAPE_GRACE
        st.place_ok = self._place_ok(pix, face)
        if st.stage == "shape":
            return self._arming(hand, st, t, mirror, pix)
        return self._moving(hand, st, t, mirror, pix)

    def _arming(self, hand, st, t, mirror, pix):
        good = st.shape_ok and st.place_ok is not False
        if not good:
            self._arm_since = None
            self._early = []
            st.progress = 0.0
            if not st.shape_ok:
                st.hint = "make the starting hand shape (see the picture)"
            else:
                st.hint = f"now put it at your {self.place['name']}"
            return st
        self._arm_since = self._arm_since if self._arm_since is not None else t
        self._early.append((t, np.asarray(pix, dtype=float)))
        held = t - self._arm_since
        st.progress = ARM_SHARE * min(1.0, held / ARM_SECONDS)
        st.hint = "good - hold it..."
        if held >= ARM_SECONDS:
            st.stage = "move"
            px = np.asarray(hand.pixels, dtype=float)    # pixels: x and y in the same units
            self._scale = float(np.max(np.linalg.norm(px - px[0], axis=1))) or 1.0
            # the movement may already have begun while the shape was being checked: keep it
            self._path = [(te, (-x if mirror else x) / self._scale, y / self._scale)
                          for te, (x, y) in self._early]
            st.trail = [tuple(map(float, q)) for _, q in self._early]
            self._early = []
            self._best, self._best_at = 0.0, t
            self._hold_from = t
            st.hint = self.motion.hint + (" and change the hand shape" if self.ref_end is not None
                                          and self.motion.kind != "still" else "")
            if self.motion.kind == "still" and self.ref_end is not None:
                st.hint = "now change the hand shape"
        return st

    def _point(self, hand, t, mirror):
        # pixels: the same units across and down
        x, y = np.asarray(hand.pixels, dtype=float)[self.contact]
        return (t, (-x if mirror else x) / self._scale, y / self._scale)

    def _is_end(self, features) -> bool:
        """The hand has changed into the end shape: it fits the end (shape and facing) and is closer
        to the end shape than to the start one, so the start shape can't pass for the end."""
        if not (shape_ok(features, self.ref_end, 0.24, 0.5) and orient_ok(features, self.ref_end)):
            return False
        d_end, d_start = shape_distance(features, self.ref_end)[0], shape_distance(features, self.ref_start)[0]
        if abs(d_end - d_start) > 0.02:                    # the finger shapes differ: closer to the end
            return d_end < d_start
        (n1, u1), (n2, u2), (n3, u3) = facing(features), facing(self.ref_end), facing(self.ref_start)
        return float(n1 @ n2 + u1 @ u2) > float(n1 @ n3 + u1 @ u3)   # same shape, turned: facing decides

    def _moving(self, hand, st, t, mirror, pix):
        self._moves += 1
        self._path.append(self._point(hand, t, mirror))
        st.trail.append(tuple(map(float, pix)))
        st.trail = st.trail[-90:]
        if self.ref_end is not None and self._moves > 3 and self._is_end(hand.features):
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
            turned = float(np.degrees(np.abs(np.cumsum(d)).max()))   # furthest the arc got (jitter-proof)
        frac_t = turned / m.turn if m.turn > 1 else 1.0
        return float(min(travel / m.need, frac_t, 1.0))



# ---- free signing: every sign at once, plus an "erase" sign ---------------------------
UNDO = "UNDO"               # event id of the erase sign


@dataclass
class FreeSign:
    """A sign picked out while signing freely. ``letter`` is the sign id (or UNDO);
    ``alts`` are other signs that nearly matched (for the chat AI to consider)."""
    letter: str
    alts: tuple = ()
    score: float = 1.0


class UndoGesture:
    """Thumbs down - a fist with the thumb pointing at the floor - held still: erase the last thing
    you signed. Keep holding to erase more, one every REPEAT seconds. None of the 50 signs or the
    fingerspelled letters point the thumb down, so it can't be mistaken for an answer."""
    HOLD, REPEAT = 0.6, 0.9

    def __init__(self):
        self.since = None
        self.fired = 0
        self.progress = 0.0

    @staticmethod
    def is_thumbs_down(hand) -> bool:
        raw = np.asarray(hand.raw, dtype=float)[:, :2]            # picture coords, y down
        palm = float(np.linalg.norm(raw[9] - raw[0])) or 1e-6
        prof = _profile(hand.features)
        curled = prof[1:5].max() < 0.8                               # four fingers folded
        thumb = raw[4] - raw[2]
        down = thumb[1] > 0.45 * palm and abs(thumb[0]) < 0.8 * thumb[1]
        below = raw[4, 1] > raw[[5, 9, 13, 17], 1].max()              # tip lower than every knuckle
        return bool(curled and down and below)

    def update(self, hand, t: float) -> bool:
        """True each time it erases."""
        if hand is None or not self.is_thumbs_down(hand):
            self.since, self.fired, self.progress = None, 0, 0.0
            return False
        if self.since is None:
            self.since = t
        held = t - self.since
        due = self.HOLD + self.fired * self.REPEAT
        self.progress = min(1.0, held / self.HOLD) if self.fired == 0 else 1.0
        if held >= due:
            self.fired += 1
            return True
        return False

    @property
    def active(self) -> bool:
        return self.since is not None


def _points_at_camera(hand) -> bool:
    """The index finger points at / away from the camera (YOU, ME): seen end-on, much of its length
    goes into depth, so it looks shorter in the picture than it really is."""
    raw = np.asarray(hand.raw, dtype=float)
    full = float(np.linalg.norm(raw[8] - raw[5])) or 1e-6
    return float(np.linalg.norm(raw[8, :2] - raw[5, :2])) / full < 0.88


class FreeListener:
    """Free signing: watch for every word sign at the same time (and the erase sign).

    Every sign has its own guided tracker. When one finishes, the listener waits until the hand has
    settled (no tracker still making progress for SETTLE seconds, at most WINDOW seconds) - a short
    movement can finish inside a longer one - then ranks every sign that finished by how well the
    whole movement matched (``scorer``: sign ids -> 0..1, e.g. WordSignRecognizer.scores), with a
    bonus for signs made at a body place or with a movement, since those are harder to make by
    accident. The winner becomes a FreeSign event; the runners-up ride along as ``alts``."""
    SETTLE, WINDOW, COOLDOWN = 0.4, 1.8, 0.4
    PLACE_BONUS, MOVE_BONUS, STILL_PENALTY = 0.2, 0.08, 0.25
    ORIENTED = {"YOU", "ME"}           # pointing signs: also check the finger points at / away from you
    # Fingerspelling keeps the hand in one spot and only changes its shape; a word sign moves the
    # hand. While you're part-way through a spelled word, a word sign must move the hand itself
    # (knuckles, not just fingers) at least SPELL_TRAVEL palm lengths within TRAVEL_SPAN seconds.
    SPELL_TRAVEL, TRAVEL_SPAN = 1.0, 1.2
    SMOOTH = 0.35                         # how fast the tracked hand position follows the hand
    NOT_LETTERS = {"YOU", "ME", "I-LOVE-YOU"}   # held signs whose hand isn't a fingerspelled letter

    def __init__(self, sign_ids, refs=None, scorer=None):
        refs = refs or {}
        self.ids = tuple(sign_ids)
        self.guides = {sid: SignGuide(sid, refs.get(sid)) for sid in self.ids if sid in BY_ID}
        self.scorer = scorer
        self.spelling = False              # set by the chat while you're part-way through a spelled word
        self._track: deque = deque()       # (t, knuckle centre px, palm px)
        self.undo = UndoGesture()
        self.cool_until = 0.0
        self.reset()

    def reset(self) -> None:
        for g in self.guides.values():
            g.reset()
        self.done: dict = {}             # sign id -> when it finished (waiting to settle)
        self._first = self._moved = None
        self._peak = dict.fromkeys(self.guides, 0.0)
        self.best = (None, 0.0)          # the sign furthest along (for a live "looks like..." guess)
        self.moving = False              # some sign is part-way through its movement

    @property
    def pending(self) -> bool:
        """A sign has finished and the listener is waiting to be sure which one."""
        return bool(self.done)

    def _see(self, hand, t: float, letter) -> None:
        if hand is None:
            return
        px = np.asarray(hand.pixels, dtype=float)
        centre = px[[0, 5, 9, 13, 17]].mean(axis=0)
        if self._track and t - self._track[-1][0] < 0.25:      # smooth out tracker jitter
            centre = self._track[-1][1] + self.SMOOTH * (centre - self._track[-1][1])
        self._track.append((t, centre, float(np.linalg.norm(px[9] - px[0]))))
        while self._track and t - self._track[0][0] > self.TRAVEL_SPAN:
            self._track.popleft()

    @property
    def travel(self) -> float:
        """How far the hand itself moved lately, in palm lengths."""
        if len(self._track) < 2:
            return 0.0
        pts = np.array([c for _, c, _ in self._track])
        palm = float(np.median([p for _, _, p in self._track])) or 1.0
        return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) / palm

    @property
    def lettering(self) -> bool:
        """You're part-way through a fingerspelled word (the chat says so: ``spelling``)."""
        return self.spelling

    def _rank(self, ids) -> dict:
        scores = self.scorer(list(ids)) if self.scorer is not None else {}
        moved = any(self.guides[sid].motion.kind != "still" for sid in ids)
        out = {}
        for sid in ids:
            g = self.guides[sid]
            still = g.motion.kind == "still"
            out[sid] = (float(scores.get(sid, 0.0)) + self.PLACE_BONUS * (g.place is not None)
                        + self.MOVE_BONUS * (not still)
                        - self.STILL_PENALTY * (still and moved))     # the hand moved: not a held sign
        return out

    def update(self, hand, face, t: float, mirror: bool, letter=None) -> list:
        """``letter``: the letter the classifier sees right now, if any. While you hold a letter, signs
        that are just a held hand (LOVE...) don't count, so fingerspelling isn't read as a word."""
        self._see(hand, t, letter)
        if self.undo.update(hand, t):
            self.reset()
            self.cool_until = t + self.COOLDOWN
            return [FreeSign(UNDO)]
        if self.undo.active or t < self.cool_until:
            if self.done or self.moving:
                self.reset()
            return []
        best, moving, progressed = (None, 0.0), False, False
        for sid, g in self.guides.items():
            if sid in self.done:
                continue
            st = g.update(hand, face, t, mirror)
            if st.stage == "done":
                if sid in self.ORIENTED and hand is not None and not _points_at_camera(hand):
                    g.reset()
                    continue
                if (letter and g.motion.kind == "still" and g.ref_end is None
                        and g.sign.place not in PLACES and sid not in self.NOT_LETTERS):
                    g.reset()                  # a letter held in front of you, not this sign
                    continue
                if self.lettering and self.travel < self.SPELL_TRAVEL:
                    g.reset()                  # the hand stayed put: changing letters, not this sign
                    continue
                self.done[sid] = t
                progressed = True
                self._first = t if self._first is None else self._first
            elif st.stage == "move":
                moving = moving or (st.progress > ARM_SHARE + 0.15
                                    and not (self.lettering and self.travel < self.SPELL_TRAVEL))
                if st.progress > self._peak[sid] + 0.02:
                    self._peak[sid] = st.progress
                    progressed = True
                if st.progress > best[1]:
                    best = (sid, st.progress)
        if progressed:
            self._moved = t
        self.best, self.moving = best, moving
        if not self.done or (t - self._moved < self.SETTLE and t - self._first < self.WINDOW):
            return []
        if self.lettering and self.travel < self.SPELL_TRAVEL:
            self.reset()                       # you went on spelling: those were letter changes
            return []
        rank = self._rank(self.done)
        order = sorted(rank, key=lambda sid: (-rank[sid], self.ids.index(sid)))
        near = [sid for sid, g in self.guides.items() if sid not in rank and g.state.progress >= 0.6]
        alts = tuple((order[1:] + near)[:3])
        self.reset()
        self.cool_until = t + self.COOLDOWN
        return [FreeSign(order[0], alts)]
