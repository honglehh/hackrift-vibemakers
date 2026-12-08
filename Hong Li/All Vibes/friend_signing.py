"""The Digital Friend's signing: its two hands and arms, animated through a phrase.

Everything here is pure geometry and timing (no window, no chat):

* the friend's handshapes (``FRIEND_SHAPES``, ``hand_pose``) - the recogniser's hand model, shown the
  way a signer really holds them, with turns that rotate at the wrist;
* where each word sign is made on the friend's body (``SPOT``, ``CONTACT``, ``BASE``, ``sign_layout``);
* the timeline of a phrase (``animate`` -> ``HandFrame``): lift, sign each word, glide, settle;
* where the arms go (``arm_joints``: shoulder and elbow for a wrist position).

``friend.py`` draws the frames (``FriendScreen._hand`` / ``_arm``) and re-exports these names, so
``friend.animate`` etc. keep working.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import friend_avatar as av
from asl.features import normalize_landmarks
from asl.handart import palm_length
from asl.handmodel import EXT, TOGETHER, HandPose, _abs, _thumb_target, build_landmarks
from asl.wordsigns import ORIENT, WORD_SIGNS, _axis_rot, shape as sign_shape, spelling

SIGN_WORDS = {ws.word: ws for ws in WORD_SIGNS}          # "THANK YOU" -> WordSign


# ----------------------------------------------------------------------------- the friend's hands
PALM = 62.0                       # logical px from wrist to the middle knuckle (life size for the figure)
MOTION = 1.3                      # sign paths are drawn a little bigger than life so they read clearly
FIGURE = dict(scale=0.8, top=16.0)          # how big / where the friend is drawn in its card
BODY = av.body_points(**FIGURE)              # (x from the card's centre, y from its top), logical px
# Where each kind of sign is made (the spot the hand touches or is held at), same units as BODY.
PLACE_XY = {"forehead": BODY["forehead"], "face": BODY["spell"], "chin": BODY["chin"],
            "chest": BODY["chest"], "space": BODY["space"], "rest": BODY["rest"]}
# Finer spots for signs whose description names a body part (overrides the coarse place).
SPOT = {"HELLO": "temple", "KNOW": "temple", "UNDERSTAND": "temple", "FATHER": "forehead", "WHY": "forehead",
        "EAT": "mouth", "WHO": "mouth", "HOME": "mouth_side", "DRINK": "chin", "DEAF": "ear",
        "SLEEP": "eyes", "SAD": "eye", "LOVE": "cross", "MORE": "pair", "FRIEND": "pair", "BOOK": "pair",
        "HOW": "pair", "FAMILY": "pair", "WANT": "front", "PLAY": "front", "WHAT": "front"}
# Which landmark touches the spot (MediaPipe numbering: 4 thumb tip, 8 index tip, 12 middle tip,
# 9 palm centre). Signs not listed hold the palm centre at the spot.
CONTACT = {"MOTHER": 4, "FATHER": 4, "FINE": 4, "THANK-YOU": 12, "GOOD": 12, "BAD": 12, "KNOW": 12,
           "WHY": 12, "EAT": 8, "HOME": 8, "HELLO": 8, "WATER": 8, "WHO": 8, "DEAF": 8, "ME": 8, "DRINK": 4,
           "UNDERSTAND": 5, "MORE": 12, "FRIEND": 8, "BOOK": 20, "HOW": 6}
# Two-handed signs where the other hand is a still base, not a mirror image:
# sign_id -> (base shape, base orientation, base landmark touched, signing-hand landmark that touches
# it (None = its lowest point), whether the base rides along with the signing hand).
BASE = {"HELP": ("OPEN-B", "up", 9, None, True), "SCHOOL": ("OPEN-B", "up", 9, None, False),
        "STOP": ("OPEN-B", "up", 9, None, False), "AGAIN": ("OPEN-B", "up", 9, None, False),
        "WORK": ("S", "down", 0, None, False), "NAME": ("H", "across", 7, None, False),
        "WHEN": ("1", "out", 8, 8, False)}
# How the signing hand is shown when the stored start shape reads badly from the front.
DISPLAY = {"STOP": ("OPEN-B", "across"), "WHEN": ("1", "across")}
# Signs whose hand turns as it moves, as a signer really makes them: (start, end) shapes.
TURNS = {"GO": (("1", "in"), ("1", "forward")),       # index fingers up, then arc forward to point away
         "COME": (("1", "forward"), ("1", "in"))}    # index fingers pointing out, then beckon back up
FLIP_Y = {"SCHOOL", "WORK", "NAME", "WHEN"}   # taps that come down onto the base (lift, then land)
BASE_DROP = {"WHEN": 30.0}                    # a base hand held lower (its raised finger is tall)
PATH_SCALE = {"STOP": 0.6, "THANK-YOU": 0.55, "PLEASE": 0.7, "SORRY": 0.7, "HAPPY": 0.8, "WHEN": 0.7}                    # paths drawn smaller so the hand stays clear of the face
ARM_W, ARM_ELBOW_W = 0.46, 0.62               # forearm width at the wrist / at the elbow, in palms
WRIST_MIN, WRIST_MAX = 0.3, 0.56              # the forearm's wrist end matches the drawn wrist, within these
FLAT_FOLLOW, FLAT_SHORT = 0.4, 0.7          # a sideways hand: how much its forearm follows it / how long
FOREARM, FOREARM_FOLLOW = 1.8, 0.55           # forearm length (palms); how much it follows the hand's line
ELBOW_BELOW_SHOULDER, ELBOW_REACH = 1.3, 1.9  # the elbow stays this far below / at most this far beside the shoulder
ELBOW_OUT, ELBOW_FOLLOW = 0.25, 0.4           # the elbow sits just outside the shoulder, drifting a little toward the hand
FOREARM_MAX, ELBOW_HIGHEST = 2.3, -0.1        # longest forearm (palms); a raised hand lifts the elbow up to here
ELBOW_LIFT_OUT = 0.9                          # ... and swings it out to the side (palms, at shoulder height)
SHOULDER_IN, SHOULDER_UP = 14.0, -4.0         # the arm grows out of the body just inside the shoulder point


@dataclass
class HandFrame:
    features: np.ndarray          # 63 normalised floats (the signing hand)
    offset: tuple                 # wrist offset in hand-lengths (x right, y down)
    letter: str                   # "J"/"Z" while signing those (draws the motion arrow), else ""
    step: int                     # which letter of a fingerspelled word is being shown
    total: float                  # seconds for one pass of the whole phrase
    item: int = 0                 # which word of the phrase is being signed
    place: str = "space"          # where the sign is made: forehead / face / chin / chest / space / rest
    anchor: tuple = PLACE_XY["space"]            # wrist rest point for ``place`` (see PLACE_XY)
    two_handed: bool = False      # the free hand copies the sign (mirrored)
    other: tuple | None = None    # the free hand: (features, offset, anchor) - always set by animate()
    moving: bool = False          # the hand is travelling along its sign path right now
    trail: tuple = ()             # recent palm positions (newest first) for the motion trail


# ---- timing (seconds). Slow and distinct on purpose; change TEMPO to speed everything up/down.
TEMPO = 1.0
LETTER_SECONDS = 1.7 / TEMPO     # time per fingerspelled letter
LETTER_MORPH = 0.6 / TEMPO       # glide from one letter shape to the next
SIGN_LEAD = 0.5 / TEMPO          # show the starting handshape before moving
SIGN_TAIL = 0.8 / TEMPO          # hold the finished handshape
RAISE = 1.2 / TEMPO              # lift the hand from rest (below the card) to the first sign
MOVE = 0.7 / TEMPO               # glide from one word to the next
LOWER = 1.0 / TEMPO              # settle back to rest after the phrase
LOOP_REST = LOWER + 0.7 / TEMPO  # a breather before the phrase repeats
WORD_GAP = MOVE                  # (kept for older callers) pause between two words


def _smooth(k: float) -> float:
    """Smootherstep: eases in and out with no jerk."""
    k = min(1.0, max(0.0, k))
    return k * k * k * (k * (k * 6 - 15) + 10)


def _lerp(a, b, k):
    return a + (b - a) * k


def _pose(sign_id: str, signs: dict) -> np.ndarray:
    return np.asarray(signs[sign_id].canonical_landmarks, dtype=np.float32)


def _sign_travel(ws) -> float:
    """Seconds spent moving along the sign's path (longer, wigglier paths get more time)."""
    return min(3.4, max(1.8, 0.7 * len(ws.path))) / TEMPO


def _spline(path: np.ndarray, u: float) -> np.ndarray:
    """Position at u in 0..1 along the path: a smooth Catmull-Rom curve (no sharp corners)."""
    n = len(path)
    if n == 1:
        return path[0]
    x = min(max(u, 0.0), 1.0) * (n - 1)
    i = min(int(x), n - 2)
    t = x - i
    p0, p1, p2, p3 = path[max(i - 1, 0)], path[i], path[i + 1], path[min(i + 2, n - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def item_length(mode: str, word: str) -> float:
    """Seconds to sign one word (a whole-word sign, or fingerspelled)."""
    if mode == "spell":
        return len(spelling(word or "")) * LETTER_SECONDS + 0.8 / TEMPO
    ws = SIGN_WORDS.get(word or "")
    return 0.0 if ws is None else SIGN_LEAD + _sign_travel(ws) + SIGN_TAIL


def animation_length(turn: Turn) -> float:
    """Seconds for the friend to sign its whole phrase once (the 'watch me' phase)."""
    items = turn.phrase()
    if not items:
        return 0.0
    return RAISE + sum(item_length(m, w) for m, w in items) + MOVE * (len(items) - 1)


# ---- the friend's handshapes. Built from the same hand model as the recogniser's templates, but drawn
# the way a signer really holds them (the templates are untouched, so recognition doesn't change).
FRIEND_SHAPES = {
    # a flat hand: fingers together, thumb lying alongside the index (not splayed out like a 5)
    "OPEN-B": HandPose((EXT,) * 4, TOGETHER, _abs(-0.53, -0.95, -0.04)),
}
TWIST_STEPS = 24                  # a hand that turns / changes shape mid-sign: poses precomputed per sign


def _friend_shape(name: str) -> HandPose:
    return FRIEND_SHAPES.get(name) or sign_shape(name)


def _orient_matrix(orient: str) -> np.ndarray:
    R = np.eye(3)
    for axis, deg in ORIENT[orient]:
        R = _axis_rot(axis, deg) @ R
    return R


def hand_pose(spec, spec_to=None, k: float = 0.0) -> np.ndarray:
    """Features (63) of the hand in ``spec`` = (shape, orientation), or part way (``k`` 0..1) to
    ``spec_to``. The in-between hand really turns (the rotation is interpolated) and its joints bend
    (angles, not points, are blended), so a hand that flips over (GOOD, FINISH, BAD) keeps its size
    instead of squashing flat halfway like a cross-fade of the two pictures would."""
    a = _friend_shape(spec[0])
    Ra = _orient_matrix(spec[1])
    if spec_to is None or k <= 0.0:
        pose, R = a, Ra
    else:
        b = _friend_shape(spec_to[0])
        Rb = _orient_matrix(spec_to[1])
        fingers = tuple(tuple(float(x) for x in np.asarray(fa, float) + (np.asarray(fb, float) - fa) * k)
                        for fa, fb in zip(a.fingers, b.fingers))
        abd = tuple(float(x) for x in np.asarray(a.abduction, float) + (np.asarray(b.abduction, float)
                                                                         - a.abduction) * k)
        ta, tb = _thumb_target(a), _thumb_target(b)
        pose = HandPose(fingers, abd, _abs(*(ta + (tb - ta) * k)))
        rvec, _ = cv2.Rodrigues(np.asarray(Rb @ Ra.T, np.float64))
        R = cv2.Rodrigues(rvec * k)[0] @ Ra
    pts = build_landmarks(HandPose(pose.fingers, pose.abduction, pose.thumb, (0.0, 0.0, 0.0))) @ np.asarray(R).T
    pts[:, 2] *= 0.6
    return normalize_landmarks(pts, "Right")


def _rest_features() -> np.ndarray:
    return hand_pose(("OPEN-B", "out"))


def _rest_frame() -> HandFrame:
    f = _rest_features()
    return HandFrame(f, (0.0, 0.0), "", 0, 0.0, 0, "rest", PLACE_XY["rest"],
                     other=(f, (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1])))


def _free_rest() -> tuple:
    """The unused hand: hanging down by the friend's side, below the card."""
    return (_rest_features(), (0.0, 0.0), (-PLACE_XY["rest"][0], PLACE_XY["rest"][1]))


def _landmark_vec(features, idx, mirror=False) -> np.ndarray:
    """Wrist -> landmark ``idx`` (or the lowest point when idx is None) in logical px, as drawn."""
    f = np.asarray(features, dtype=np.float32).reshape(21, 3)
    v = (f[:, :2] - f[0, :2]) * (PALM / max(palm_length(f), 1e-6))
    if mirror:
        v[:, 0] = -v[:, 0]
    return v[int(np.argmax(v[:, 1]))] if idx is None else v[idx]


def _spot(sign_id: str, place: str) -> tuple:
    return BODY[SPOT[sign_id]] if sign_id in SPOT else PLACE_XY.get(place, PLACE_XY["space"])


def sign_layout(ws) -> dict:
    """Where the hands go for one word sign: the point that touches the body (``spot``) and which landmark
    touches it, the shapes and path as shown, and the other hand (mirror image, still base, or at rest).
    The touching landmark - not the wrist - follows the path, so a hand that turns over (GOOD, BAD) or
    closes (SLEEP) stays where the sign is made."""
    a_spec = DISPLAY.get(ws.sign_id, ws.start)
    b_spec = ws.end or a_spec
    if ws.sign_id in TURNS:                                # the hand turns as it moves (shown, not matched)
        a_spec, b_spec = TURNS[ws.sign_id]
    start, end = hand_pose(a_spec), hand_pose(b_spec)
    twist = None
    if tuple(b_spec) != tuple(a_spec):                     # the hand turns or changes shape on the way
        twist = np.stack([hand_pose(a_spec, b_spec, i / TWIST_STEPS) for i in range(TWIST_STEPS + 1)])
    path = np.asarray(ws.path, dtype=np.float32).copy()
    if ws.sign_id in FLIP_Y:
        path[:, 1] = -path[:, 1]
    path *= PATH_SCALE.get(ws.sign_id, 1.0)
    reach = PALM * MOTION
    two = ws.two_handed or "both" in (ws.how or "").lower()
    out = {"start": start, "end": end, "twist": twist, "path": path, "two": two, "base": None}
    if ws.sign_id in BASE:
        shape, orient, base_lm, dom_lm, carried = BASE[ws.sign_id]
        bf = hand_pose((shape, orient))
        bx, by = BODY["base"]
        by += BASE_DROP.get(ws.sign_id, 0.0)
        b_anchor = np.array([bx, by]) - _landmark_vec(bf, 9, mirror=True)
        touch_point = b_anchor + _landmark_vec(bf, base_lm, mirror=True)
        at_end = ws.sign_id in ("STOP", "AGAIN")              # chops / flips land on the base at the end
        k = len(path) - 1 if at_end else 0
        feats = end if at_end else start
        if dom_lm is None:                                     # the signing hand's lowest point lands
            v = (feats.reshape(21, 3)[:, 1] - feats.reshape(21, 3)[0, 1])
            dom_lm = int(np.argmax(v))
        spot = touch_point - path[k] * reach - (0.0, 2.0)
        out.update(spot=(float(spot[0]), float(spot[1])), contact=dom_lm,
                   base=(bf, (float(b_anchor[0]), float(b_anchor[1])), carried))
        _fit_in_card(out, ws)
        return out
    out.update(spot=_spot(ws.sign_id, ws.place), contact=CONTACT.get(ws.sign_id, 9))
    if ws.place not in ("forehead", "face", "chin"):
        _fit_in_card(out, ws)
    return out


CARD_W, CARD_H = 560, 322                          # the friend's card (logical px)


def _fit_in_card(lay: dict, ws) -> None:
    """Raise / pull in a sign made in front of the body so that every hand it shows stays wholly in the
    picture (no hand half out of frame at the bottom or sides)."""
    reach = PALM * MOTION
    pad = 0.28 * PALM
    lo_y, hi_y = 34.0 + pad, CARD_H - 8.0 - pad
    xs, ys = [], []
    path = lay["path"]
    for u in np.linspace(0.0, 1.0, 13):
        feats = _shape_at(lay, _smooth(u))
        pos = _spline(path, _smooth(u)) * reach
        v = _landmark_vec(feats, lay["contact"])
        pts = [np.array(lay["spot"]) + pos + (_landmark_vec(feats, i) - v) for i in range(21)]
        if lay["two"] and lay["base"] is None:         # the mirror image
            pts += [np.array([-p[0], p[1]]) for p in pts]
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    if lay["base"] is not None:
        bf, (bx, by), carried = lay["base"]
        for i in range(21):
            q = np.array([bx, by]) + _landmark_vec(bf, i, mirror=True)
            xs.append(q[0])
            ys.append(q[1] + (max(0.0, float(path[:, 1].max())) * reach if carried else 0.0))
    dy = min(0.0, hi_y - max(ys))
    if min(ys) + dy < lo_y:
        dy = lo_y - min(ys)
    half = CARD_W / 2 - 10 - pad
    dx = min(0.0, half - max(xs)) + max(0.0, -half - min(xs))
    if dx or dy:
        lay["spot"] = (lay["spot"][0] + dx, lay["spot"][1] + dy)
        if lay["base"] is not None:
            bf, (bx, by), carried = lay["base"]
            lay["base"] = (bf, (bx + dx, by + dy), carried)
        lay["shift"] = (dx, dy)


def _shape_at(lay: dict, k: float) -> np.ndarray:
    """The sign's hand ``k`` (0..1) of the way from its start shape to its end shape."""
    twist = lay.get("twist")
    if twist is None:
        return lay["start"]
    x = min(max(k, 0.0), 1.0) * TWIST_STEPS
    i = min(int(x), TWIST_STEPS - 1)
    return _lerp(twist[i], twist[i + 1], x - i)


_LAYOUTS: dict = {}


def _layout(ws) -> dict:
    if ws.sign_id not in _LAYOUTS:
        _LAYOUTS[ws.sign_id] = sign_layout(ws)
    return _LAYOUTS[ws.sign_id]


def _item_frame(mode: str, word: str, t: float, signs: dict) -> HandFrame:
    if mode == "spell":
        steps = spelling(word)
        i = min(len(steps) - 1, int(t / LETTER_SECONDS))
        cur = _pose(steps[i], signs)
        prev = _pose(steps[i - 1], signs) if i > 0 else cur
        k = _smooth((t - i * LETTER_SECONDS) / LETTER_MORPH)
        feats = _lerp(prev, cur, k)
        sx, sy = PLACE_XY["face"]
        v = _landmark_vec(cur, 9)
        return HandFrame(feats, (0.0, 0.0), steps[i] if steps[i] in ("J", "Z") else "", i, 0.0, 0, "face",
                         (float(sx - v[0]), float(sy - v[1])), False, _free_rest())
    ws = SIGN_WORDS[word]
    lay = _layout(ws)
    travel = _sign_travel(ws)
    raw = (t - SIGN_LEAD) / travel
    u = _smooth(raw)                                          # ease in/out of the whole motion
    pos = _spline(lay["path"], u)
    feats = _shape_at(lay, _smooth(raw))
    place = ws.place if ws.place in PLACE_XY else "space"
    v = _landmark_vec(feats, lay["contact"])
    ax, ay = float(lay["spot"][0] - v[0]), float(lay["spot"][1] - v[1])
    off = (float(pos[0]), float(pos[1]))
    if lay["base"] is not None:
        bf, (bx, by), carried = lay["base"]
        other = (bf, off if carried else (0.0, 0.0), (bx, by))
    elif lay["two"]:
        other = (feats, (-off[0], off[1]), (-ax, ay))
    else:
        other = _free_rest()
    return HandFrame(feats, off, "", 0, 0.0, 0, place, (ax, ay), lay["two"], other, moving=0.0 < raw < 1.0)


def _blend(a: HandFrame, b: HandFrame, k: float, item: int) -> HandFrame:
    """Glide from frame ``a`` to frame ``b`` (k in 0..1, eased)."""
    k = _smooth(k)
    oa, ob = a.other, b.other
    other = (_lerp(oa[0], ob[0], k), (_lerp(oa[1][0], ob[1][0], k), _lerp(oa[1][1], ob[1][1], k)),
             (_lerp(oa[2][0], ob[2][0], k), _lerp(oa[2][1], ob[2][1], k)))
    return HandFrame(_lerp(a.features, b.features, k),
                     (_lerp(a.offset[0], b.offset[0], k), _lerp(a.offset[1], b.offset[1], k)), "", 0, 0.0, item,
                     b.place if k > 0.5 else a.place,
                     (_lerp(a.anchor[0], b.anchor[0], k), _lerp(a.anchor[1], b.anchor[1], k)),
                     a.two_handed or b.two_handed, other)


def _state(items: list, t: float, signs: dict) -> HandFrame:
    """The hands ``t`` seconds into one pass (no looping, no trail)."""
    n = len(items)

    def edge(idx, end):
        m, w = items[idx]
        return _item_frame(m, w, item_length(m, w) if end else 0.0, signs)

    if t < RAISE:
        return _blend(_rest_frame(), edge(0, False), t / RAISE, 0)
    acc = RAISE
    for idx, (mode, word) in enumerate(items):
        length = item_length(mode, word)
        if t < acc + length:
            frame = _item_frame(mode, word, t - acc, signs)
            frame.item = idx
            return frame
        acc += length
        if idx < n - 1:
            if t < acc + MOVE:
                k = (t - acc) / MOVE
                return _blend(edge(idx, True), edge(idx + 1, False), k, idx if k < 0.5 else idx + 1)
            acc += MOVE
    last = edge(n - 1, True)
    last.item = n - 1
    return last


TRAIL_POINTS, TRAIL_STEP = 10, 0.07


def arm_joints(wrist, side: float, palm: float = PALM, card_w: float = 560.0, bob: float = 0.0,
               along=None) -> tuple:
    """(shoulder, elbow) for an arm reaching ``wrist`` (card px), posed like a signer's.

    The forearm carries on from the hand (``along``: the hand's knuckles-to-wrist direction), bending
    down toward the ground, so the wrist stays fairly straight - a palm-up hand held out in front has
    its forearm coming in from below, not hanging at a right angle. The elbow then stays low (below
    the shoulder) and close to the body's side. ``side``: +1 the signing (viewer's right) arm, -1 the other."""
    sx, sy = BODY["shoulder"]
    shoulder = np.array([card_w / 2 + side * (sx - SHOULDER_IN), sy - SHOULDER_UP + bob], np.float32)
    wr = np.asarray(wrist, np.float32)
    down = np.array([side * 0.2, 1.0], np.float32)
    down /= float(np.hypot(*down))
    length, longest = FOREARM, FOREARM_MAX
    if along is None:
        d = down
    else:
        a = np.asarray(along, np.float32)
        a = a / max(float(np.hypot(*a)), 1e-6)
        if a[1] < -0.2:                       # the hand points down (wrist above it): the arm still hangs
            a = np.array([a[0], 0.0], np.float32)
        # a hand held flat (fingers sideways) has its forearm pointing at the viewer: seen from the
        # front it is short and drops to the elbow, rather than jutting out sideways
        upright = float(np.clip(a[1], 0.0, 1.0))
        follow = FOREARM_FOLLOW * (FLAT_FOLLOW + (1 - FLAT_FOLLOW) * upright)
        d = follow * a + (1 - follow) * down
        d /= max(float(np.hypot(*d)), 1e-6)
        length *= FLAT_SHORT + (1 - FLAT_SHORT) * upright
        longest *= FLAT_SHORT + (1 - FLAT_SHORT) * upright
    elbow = wr + d * length * palm
    # the elbow stays by the body's side: the forearm, not the upper arm, crosses to the chin / chest
    side_x = shoulder[0] + side * ELBOW_OUT * palm
    elbow[0] = side_x + ELBOW_FOLLOW * (elbow[0] - side_x)
    elbow[1] = max(elbow[1], shoulder[1] + ELBOW_BELOW_SHOULDER * palm)
    reach = ELBOW_REACH * palm                # never far out from (or across) the body
    elbow[0] = float(np.clip(elbow[0], shoulder[0] - reach, shoulder[0] + reach))
    v = elbow - wr                            # a forearm no longer than a forearm: a raised hand lifts
    n = float(np.hypot(*v))                   # the elbow too (FATHER at the forehead)
    if n > longest * palm:
        elbow = wr + v / n * longest * palm
        elbow[1] = max(elbow[1], shoulder[1] + ELBOW_HIGHEST * palm)
        usual = shoulder[1] + ELBOW_BELOW_SHOULDER * palm
        lift = (usual - elbow[1]) / max(usual - shoulder[1], 1e-3)   # 0 = hanging .. 1 = shoulder height
        elbow[0] += side * ELBOW_LIFT_OUT * palm * float(np.clip(lift, 0.0, 1.2))   # a raised elbow swings out
    return shoulder, elbow.astype(np.float32)


def _palm_xy(f: HandFrame) -> tuple:
    """Where the palm is (logical px from the card's centre-x / top): used for the motion trail."""
    v = _landmark_vec(f.features, 9)
    return (f.anchor[0] + f.offset[0] * PALM * MOTION + v[0], f.anchor[1] + f.offset[1] * PALM * MOTION + v[1])


def animate(turn: Turn, t: float, signs: dict, loop=True) -> HandFrame | None:
    """The friend's hands ``t`` seconds into signing its phrase: lift from rest, sign each word, glide to
    the next, settle back to rest, breathe, repeat."""
    items = turn.phrase()
    total = animation_length(turn)
    if not items or total <= 0:
        return None
    t = (t % (total + LOOP_REST)) if loop else min(t, total)
    if t > total:                                             # settling back to rest between repeats
        last = _state(items, total, signs)
        frame = _blend(last, _rest_frame(), (t - total) / LOWER, len(items) - 1)
        frame.total = total
        return frame
    frame = _state(items, t, signs)
    frame.total = total
    if frame.moving:                                          # the path the palm just travelled
        pts = [_palm_xy(frame)]
        for k in range(1, TRAIL_POINTS):
            earlier = _state(items, max(0.0, t - k * TRAIL_STEP), signs)
            if not earlier.moving or earlier.item != frame.item:
                break
            pts.append(_palm_xy(earlier))
        frame.trail = tuple(pts)
    return frame


def blit_rgba(canvas: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite an RGBA sprite (rgb in the canvas's channel order) onto canvas in place."""
    h, w = sprite.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4].astype(np.float32) / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (dst * (1 - a) + sub[..., :3].astype(np.float32) * a).astype(np.uint8)
