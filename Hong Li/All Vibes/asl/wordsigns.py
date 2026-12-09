"""ASL word signs: 50 everyday signs and a recogniser for them.

A word sign is more than a handshape: the hand moves (taps, circles, slides),
sits at a place on the body (forehead, chin, chest) and sometimes changes
shape on the way. Each sign here is described by:

* ``start`` / ``end`` - the dominant hand's shape and orientation at the
  beginning and end (built with the same kinematic hand model as the letters);
* ``path`` - the movement of the wrist in hand-lengths, as the signer sees it
  (x to the signer's right, y down), with ``repeat`` for taps and shakes;
* ``place`` - roughly where the hand is: forehead, face, chin, chest, or
  anywhere in front of you ("space").

Both hands are tracked (config.TWO_HANDS). The templates describe the dominant
hand; PairedWordSigns matches them against the signing hand *and* the other hand
(whichever fits better, so a sign still counts if the wrong hand was taken for
the signing one), and a two-handed sign scores a little higher when both hands
are in the picture while it's made.

Recognition (WordSignRecognizer) keeps the last few seconds of hand frames and
compares windows of them with each sign's template: handshape all the way
through (finger curl, thumb contacts, spread, pointing direction, palm facing),
the movement's shape and size, and the height of the hand in the picture. The
built-in templates are a best guess; record your own version of a sign in
developer mode (F12 in Learn) and it is matched against your recording too,
which is much more reliable - especially for signs that differ only in where
they are made (MOTHER at the chin, FATHER at the forehead).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import config
from .handmodel import (C_CURVE, CURL, EXT, TOUCH, X_HOOK, HandPose, LETTER_POSES, _abs, _at,
                        _between, build_landmarks)
from .features import normalize_landmarks

# ---- extra handshapes (letters come from handmodel.LETTER_POSES) -------------
SPREAD = (-12, -4, 6, 16)
SHAPES: dict[str, HandPose] = {
    "5": HandPose((EXT,) * 4, abduction=SPREAD, thumb=_abs(-0.85, -0.45, -0.05)),
    "OPEN-B": HandPose((EXT,) * 4, thumb=_abs(-0.55, -0.55, -0.05)),
    "FLAT-O": HandPose(((48, 22, 10),) * 4, abduction=(0, 0, 0, 0), thumb=_between(8, 12)),
    "CLAW": HandPose(((20, 60, 45),) * 4, abduction=SPREAD, thumb=_abs(-0.7, -0.5, -0.25)),
    "1": HandPose((EXT, CURL, CURL, CURL), thumb=_at(10, (0, 0.05, -0.08))),
    "ILY": HandPose((EXT, CURL, CURL, EXT), abduction=(-4, 0, 0, 22),
                    thumb=_abs(-0.85, -0.5, -0.05)),
    "BENT-B": HandPose(((85, 0, 0),) * 4, thumb=_abs(-0.05, -0.55, -0.15)),
    "OPEN-8": HandPose((EXT, (45, 20, 10), EXT, EXT), abduction=SPREAD,
                       thumb=_abs(-0.7, -0.5, -0.2)),
    "8": HandPose((EXT, TOUCH, EXT, EXT), abduction=SPREAD, thumb=_at(12, (0, 0, -0.02))),
    "NO-OPEN": HandPose((EXT, EXT, CURL, CURL), thumb=_abs(-0.55, -0.85, -0.15)),
    "NO-SHUT": HandPose(((55, 35, 15), (55, 35, 15), CURL, CURL), thumb=_between(8, 12)),
    "THUMB-UP": HandPose((CURL,) * 4, thumb=_abs(-0.30, -1.05, -0.10)),
    "C": LETTER_POSES["C"],
    "X": HandPose((X_HOOK, CURL, CURL, CURL), thumb=_at(10, (0, 0.05, -0.08))),
    "HALF-C": HandPose((C_CURVE,) * 4, thumb=_at(8, (0.0, 0.5, 0.05))),
}


def shape(name: str) -> HandPose:
    return SHAPES[name] if name in SHAPES else LETTER_POSES[name]


# Orientations: rotations applied in order to a hand that starts fingers-up,
# palm toward the camera. (x: tip fingers toward/away from you, y: turn the
# palm, z: tilt the fingers sideways in the picture.)
ORIENT = {
    "out": [],                                  # palm faces the camera, fingers up
    "in": [("y", 180)],                         # palm faces you, fingers up
    "side": [("y", -55)],                       # palm turned sideways (three-quarter view)
    "down": [("z", -90), ("x", 60)],            # palm down, fingers across
    "up": [("z", -90), ("x", -60)],             # palm up, fingers across
    "across": [("z", -90)],                     # palm out, fingers across
    "forward": [("x", 50)],                     # fingers point at the camera
    "back": [("x", -50)],                       # fingers point back at you
    "down-in": [("y", 180), ("z", 25)],         # palm in, fingers tilted
}


def _axis_rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def orient_matrix(orient: str) -> np.ndarray:
    """The rotation ORIENT[orient] applies (to row vectors: pts @ M.T)."""
    m = np.eye(3)
    for axis, deg in ORIENT[orient]:
        m = _axis_rot(axis, deg) @ m
    return m


def canonical_points(shape_name: str) -> np.ndarray:
    """A handshape fingers-up, palm to the camera, before any orientation."""
    pose = shape(shape_name)
    return build_landmarks(HandPose(pose.fingers, pose.abduction, pose.thumb, (0, 0, 0)))


def pose_points(shape_name: str, orient: str = "out") -> np.ndarray:
    pts = canonical_points(shape_name) @ orient_matrix(orient).T
    pts[:, 2] *= 0.6
    return pts


def handshape_features(shape_name: str, orient: str = "out") -> np.ndarray:
    return normalize_landmarks(pose_points(shape_name, orient), "Right")


# ---- the signs -----------------------------------------------------------------
TAP = [(0, 0), (0, 0.3), (0, 0), (0, 0.3), (0, 0)]          # small double tap
SHAKE = [(0, 0), (0.45, 0), (0, 0), (0.45, 0), (0, 0)]       # side to side
NOD = [(0, 0), (0, 0.4), (0, 0), (0, 0.4), (0, 0)]


def _circle(r=0.5, turns=1.0, n=14, start=-90.0):
    a = np.radians(start) + np.linspace(0, 2 * np.pi * turns, n)
    return [(r * np.cos(t) - r * np.cos(a[0]), r * np.sin(t) - r * np.sin(a[0])) for t in a]


@dataclass(frozen=True)
class WordSign:
    sign_id: str            # A-Z and '-' only (DB key): THANK-YOU
    word: str               # shown to the player: THANK YOU
    start: tuple            # (shape, orientation)
    path: tuple = ((0, 0),)  # wrist path in hand lengths, signer's view
    end: tuple | None = None  # shape at the end, if it changes
    place: str = "space"    # forehead | face | chin | chest | space
    two_handed: bool = False
    how: str = ""
    difficulty: int = 1

    @property
    def motion(self) -> str:
        return "still" if len(self.path) < 2 else "moving"


def _ws(sign_id, start, path=((0, 0),), end=None, place="space", two=False, how="", diff=1):
    return WordSign(sign_id, sign_id.replace("-", " "), start, tuple(map(tuple, path)), end,
                    place, two, how, diff)


# 50 everyday signs from beginner "first signs" lists (greetings, family, feelings,
# questions, daily needs). Descriptions are for a right-handed signer.
WORD_SIGNS: list[WordSign] = [
    _ws("HELLO", ("OPEN-B", "out"), [(0, 0), (0.9, 0.15)], place="forehead",
        how="Flat hand at the side of your forehead like a salute, then move it out and away."),
    _ws("THANK-YOU", ("OPEN-B", "in"), [(0, 0), (0.15, 0.9)], place="chin",
        how="Fingertips of a flat hand touch your chin, then move the hand forward and down toward the person."),
    _ws("PLEASE", ("OPEN-B", "in"), _circle(0.45), place="chest",
        how="Flat hand on your chest, palm in; rub it around in a circle."),
    _ws("SORRY", ("A", "in"), _circle(0.4), place="chest",
        how="Closed fist (A hand) on your chest, palm in; rub it in a circle."),
    _ws("YES", ("S", "out"), NOD, how="Make a fist (S) and nod it up and down like a head nodding."),
    _ws("NO", ("NO-OPEN", "out"), end=("NO-SHUT", "out"), diff=2,
        how="Index and middle fingers out with the thumb; snap them shut onto the thumb."),
    _ws("HELP", ("THUMB-UP", "side"), [(0, 0), (0, -0.9)], two=True, diff=2,
        how="Thumbs-up fist resting on your other flat palm; lift both hands up together."),
    _ws("MORE", ("FLAT-O", "side"), [(0, 0), (-0.35, 0), (0, 0), (-0.35, 0)], two=True,
        how="Both hands in flat-O shapes; tap the fingertips together twice."),
    _ws("EAT", ("FLAT-O", "in"), TAP, place="chin",
        how="Flat-O hand (fingertips together); tap the fingertips to your lips twice."),
    _ws("DRINK", ("C", "side"), [(0, 0), (-0.2, -0.5)], place="chin",
        how="C hand as if holding a cup at your mouth; tip it up toward you as if drinking."),
    _ws("WATER", ("W", "side"), TAP, place="chin",
        how="W hand (three fingers up); tap the index finger on your chin twice."),
    _ws("MOTHER", ("5", "side"), TAP, place="chin",
        how="Open 5 hand, fingers spread; tap your thumb on your chin twice."),
    _ws("FATHER", ("5", "side"), TAP, place="forehead",
        how="Open 5 hand, fingers spread; tap your thumb on your forehead twice."),
    _ws("LOVE", ("S", "in"), place="chest", two=True,
        how="Cross both fists over your heart, palms in, like hugging yourself; hold it."),
    _ws("I-LOVE-YOU", ("ILY", "out"),
        how="Thumb, index and pinky out, middle and ring fingers down; palm toward the person. Hold it."),
    _ws("FRIEND", ("X", "side"), [(0, 0), (0, 0.5)], two=True, diff=2,
        how="Hook your index fingers together, then flip and hook them the other way round."),
    _ws("FAMILY", ("F", "out"), _circle(0.6, 0.5, 10, 180), two=True, diff=2,
        how="Both F hands side by side, palms out; circle them apart and around until the palms face you."),
    _ws("HOME", ("FLAT-O", "in"), [(0, 0), (0.6, -0.35)], place="face", diff=2,
        how="Flat-O hand; touch near the corner of your mouth, then up on your cheek."),
    _ws("SCHOOL", ("OPEN-B", "down"), TAP, two=True,
        how="Clap your flat hand down onto your other upturned palm, twice."),
    _ws("WORK", ("S", "down"), TAP, two=True,
        how="Both fists palms down; tap the dominant wrist onto the back of the other wrist twice."),
    _ws("NAME", ("H", "across"), TAP, two=True,
        how="Both H hands (two fingers out); tap the dominant fingers across the other ones twice."),
    _ws("WHAT", ("5", "up"), SHAKE, two=True,
        how="Both open hands, palms up, in front of you; shake them a little side to side."),
    _ws("WHERE", ("1", "out"), SHAKE,
        how="Index finger up, palm out; wag it side to side."),
    _ws("WHO", ("1", "in"), _circle(0.25), place="chin", diff=2,
        how="Index finger in front of your lips, palm in; make small circles."),
    _ws("WHY", ("5", "in"), [(0, 0), (0.3, 0.6)], end=("Y", "in"), place="forehead", diff=3,
        how="Fingertips touch your forehead, then pull away while changing into a Y hand."),
    _ws("HOW", ("BENT-B", "down"), [(0, 0), (0, -0.4)], end=("BENT-B", "up"), two=True, diff=3,
        how="Both bent hands back to back, knuckles together; roll them forward so the palms turn up."),
    _ws("WHEN", ("1", "out"), _circle(0.35), two=True, diff=3,
        how="Other index finger points up; circle your index around its tip, then touch the tips."),
    _ws("GOOD", ("OPEN-B", "in"), [(0, 0), (0.1, 0.9)], end=("OPEN-B", "up"), place="chin",
        how="Fingertips of a flat hand at your chin, then bring the hand down to land palm-up in front of you."),
    _ws("BAD", ("OPEN-B", "in"), [(0, 0), (0.1, 0.9)], end=("OPEN-B", "down"), place="chin", diff=2,
        how="Fingertips at your chin, then bring the hand down and flip it so the palm faces down."),
    _ws("HAPPY", ("OPEN-B", "in"), _circle(0.4, 1.0, 14, 90), place="chest",
        how="Flat hand on your chest; brush upward in small circles, twice."),
    _ws("SAD", ("5", "in"), [(0, 0), (0, 1.0)], place="face", two=True,
        how="Both open hands in front of your face, palms in; slowly move them down, like a long face."),
    _ws("WANT", ("CLAW", "up"), [(0, 0), (0, 0.35)], two=True, diff=2,
        how="Both hands palms up in a claw shape; pull them toward you, curling the fingers a bit."),
    _ws("NEED", ("X", "out"), NOD, diff=2,
        how="X hand (index hooked), palm out; bend it down twice from the wrist."),
    _ws("LIKE", ("OPEN-8", "in"), [(0, 0), (0.1, 0.5)], end=("8", "in"), place="chest", diff=3,
        how="Open hand on your chest with the middle finger bent forward; pull away, closing middle finger and thumb."),
    _ws("KNOW", ("BENT-B", "in"), TAP, place="forehead",
        how="Fingertips of a flat or slightly bent hand tap the side of your forehead."),
    _ws("UNDERSTAND", ("S", "in"), end=("1", "in"), place="forehead", diff=2,
        how="Fist near your forehead, palm in; flick the index finger up."),
    _ws("FINISH", ("5", "in"), [(0, 0), (0.5, 0)], end=("5", "out"), two=True, diff=2,
        how="Both open hands, palms in; twist them sharply outward so the palms face out."),
    _ws("AGAIN", ("BENT-B", "up"), [(0, 0), (-0.3, -0.4), (-0.5, 0.2)], end=("BENT-B", "down"),
        two=True, diff=3,
        how="Bent hand palm up; flip it over and tap the fingertips into your other palm."),
    _ws("STOP", ("OPEN-B", "side"), [(0, -0.4), (0, 0.5)], two=True,
        how="Other hand flat, palm up; chop down onto it with the little-finger edge of your flat hand."),
    _ws("GO", ("1", "forward"), [(0, 0), (0.5, 0.2), (0.9, 0.5)], two=True,
        how="Both index fingers point up, then arc forward and out together, pointing away."),
    # palms up, as signers make it (the Start ASL clip): a palm-out definition rejected real signers
    # at the start shape. No end shape, so curling the fingers back is optional for the recogniser.
    _ws("COME", ("1", "up"), [(0, 0), (-0.15, -0.25), (-0.3, -0.4)], two=True,
        how="Both index fingers point forward, palms up; curl them back toward you."),
    _ws("BATHROOM", ("T", "out"), SHAKE, diff=2,
        how="T hand (thumb tucked between index and middle), palm out; shake it side to side."),
    _ws("MILK", ("C", "side"), end=("S", "side"),
        how="C hand, then squeeze it closed into a fist and open again, like milking a cow."),
    _ws("BOOK", ("OPEN-B", "out"), [(0, 0), (0.4, 0)], end=("OPEN-B", "up"), two=True,
        how="Palms pressed together, then open them like a book, keeping the little fingers together."),
    _ws("PLAY", ("Y", "out"), SHAKE, two=True,
        how="Both Y hands (thumb and pinky out); shake them by twisting the wrists."),
    _ws("SLEEP", ("5", "in"), [(0, 0), (0, 0.7)], end=("FLAT-O", "in"), place="face", diff=2,
        how="Open hand in front of your face, palm in; pull it down, closing the fingers to a flat-O, like eyes closing."),
    _ws("YOU", ("1", "forward"),
        how="Point your index finger at the person you're talking to."),
    _ws("ME", ("1", "back"), place="chest",
        how="Point your index finger at the middle of your own chest."),
    _ws("DEAF", ("1", "in"), [(0, 0), (-0.6, 0.5)], place="face", diff=2,
        how="Index finger touches near your ear, then near the corner of your mouth."),
    _ws("FINE", ("5", "side"), TAP, place="chest",
        how="Open 5 hand, fingers spread; tap your thumb on your chest."),
]
BY_ID: dict[str, WordSign] = {s.sign_id: s for s in WORD_SIGNS}


def is_word_sign(sign_id) -> bool:
    return isinstance(sign_id, str) and len(sign_id) > 1 and sign_id != config.NONE_LABEL


def display(sign_id: str) -> str:
    return sign_id.replace("-", " ")


def spelling(word: str) -> list[str]:
    """Letters to fingerspell a word or phrase (spaces and dashes are skipped)."""
    return [c for c in word.upper() if "A" <= c <= "Z"]


# ---- handshape descriptor --------------------------------------------------------
_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
# weights: 5 x straightness, 2 x thumb contacts, spread, 2 x pointing, 3 x palm normal
DESC_W = np.array([1.6, 2.2, 2.2, 2.0, 2.0, 1.2, 1.0, 0.8, 0.9, 0.9, 0.5, 0.5, 0.5])


def descriptor(features) -> np.ndarray:
    """Handshape summary that tolerates small rotations and odd hand sizes:
    how straight each finger is, thumb-to-index/middle tip gaps, index/middle
    spread, which way the hand points and which way the palm faces."""
    p = np.asarray(features, dtype=float).reshape(21, 3)
    palm = float(np.linalg.norm(p[9] - p[0])) or 1.0
    out = []
    for ch in _CHAINS:
        bones = sum(np.linalg.norm(p[b] - p[a]) for a, b in zip(ch, ch[1:]))
        base = p[ch[0]] if ch[0] != 1 else p[1]
        out.append(np.linalg.norm(p[ch[-1]] - base) / max(bones, 1e-6))
    out.append(min(np.linalg.norm(p[4] - p[8]) / palm, 1.5))
    out.append(min(np.linalg.norm(p[4] - p[12]) / palm, 1.5))
    a, b = p[8] - p[5], p[12] - p[9]
    cosang = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6)
    out.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))) / 45.0)
    d = (p[9] - p[0])[:2]
    out.extend(d / max(np.linalg.norm(d), 1e-6))
    n = np.cross(p[5] - p[0], p[17] - p[0])
    out.extend(n / max(np.linalg.norm(n), 1e-6))
    return np.asarray(out) * DESC_W


# ---- templates ---------------------------------------------------------------------
K = 12                       # frames per compared window
PLACE_Y = {"forehead": 0.28, "face": 0.36, "chin": 0.45, "chest": 0.72}
WINDOWS = (0.5, 0.7, 1.0, 1.4, 1.9, 2.6)   # seconds of history compared
SHAPE_SCALE = 1.6            # mean descriptor distance that costs the whole score
MATCH_THRESHOLD = 0.55       # score needed to count a word sign
BOTH_BONUS = 0.08            # two-handed sign made with both hands in the picture


def _resample_path(path, n=K) -> np.ndarray:
    path = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(path) < 2:
        return np.repeat(path[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, path[:, k]) for k in range(2)], axis=1)


@dataclass
class Template:
    desc: np.ndarray          # (K, d) handshape descriptors through the sign
    path: np.ndarray          # (K, 2) wrist path, hand lengths, signer's view
    duration: float           # seconds the sign usually takes
    place_y: float | None     # expected height of the hand in the picture (0 top, 1 bottom)
    source: str = "built-in"

    @property
    def extent(self) -> float:
        span = self.path.max(0) - self.path.min(0)
        return float(span.max())


def builtin_template(sign: WordSign) -> Template:
    f0 = handshape_features(*sign.start)
    f1 = handshape_features(*(sign.end or sign.start))
    d0, d1 = descriptor(f0), descriptor(f1)
    w = np.clip((np.linspace(0, 1, K) - 0.25) / 0.5, 0, 1)[:, None]   # shape changes mid-way
    desc = d0 * (1 - w) + d1 * w
    path = _resample_path(sign.path)
    length = float(np.linalg.norm(np.diff(np.asarray(sign.path, float).reshape(-1, 2), axis=0),
                                  axis=1).sum()) if len(sign.path) > 1 else 0.0
    duration = min(2.2, 0.7 + 0.45 * length + (0.3 if sign.end else 0.0))
    return Template(desc, path, duration, PLACE_Y.get(sign.place))


def clip_template(frames: list, mirror_x=False) -> Template | None:
    """Template from one of your recordings (frames saved by the dev recorder):
    trimmed to the part where the hand actually signs."""
    fr = [f for f in frames if f.get("f")]
    if len(fr) < 6:
        return None
    t = np.array([f["t"] for f in fr], float)
    scale = float(np.median([f["s"] for f in fr])) or 1.0
    pos = np.array([[f["x"], f["y"]] for f in fr], float) / scale
    if mirror_x:
        pos[:, 0] *= -1
    step = np.concatenate([[0], np.linalg.norm(np.diff(pos, axis=0), axis=1)])
    cum = np.cumsum(step)
    total = cum[-1]
    if total > 0.3:                    # moving sign: keep 5%..95% of the motion + a little
        lo = t[np.searchsorted(cum, 0.05 * total)] - 0.15
        hi = t[min(len(t) - 1, np.searchsorted(cum, 0.95 * total))] + 0.15
    else:                              # held sign: the middle second
        mid = (t[0] + t[-1]) / 2
        lo, hi = mid - 0.5, mid + 0.5
    keep = (t >= lo) & (t <= hi)
    if keep.sum() < 4:
        keep[:] = True
    t, pos = t[keep], pos[keep]
    feats = np.array([fr[i]["f"] for i in np.nonzero(keep)[0]], float)
    kept = np.nonzero(keep)[0]
    cy = float(np.mean([fr[i].get("cy", 0.5) for i in kept[:max(2, len(kept) // 3)]]))   # its start
    desc, path = _time_resample(t, np.array([descriptor(f) for f in feats]), pos)
    return Template(desc, path, max(0.4, float(t[-1] - t[0])), cy, "yours")


def _time_resample(t, desc, pos, n=K):
    grid = np.linspace(t[0], t[-1], n)
    d = np.stack([np.interp(grid, t, desc[:, k]) for k in range(desc.shape[1])], axis=1)
    p = np.stack([np.interp(grid, t, pos[:, k]) for k in range(2)], axis=1)
    return d, p


WARP_BAND = 3                # DTW: how many of the K steps the handshape timing may slide


def _warped_many(a, b, band=WARP_BAND) -> np.ndarray:
    """Mean distance between pairs of (K, d) handshape sequences, a[i] vs b[i], after lining each
    pair up in time (DTW in a band): a hand that turns or closes a little earlier or later than the
    template still matches, but the shapes must come in the same order. a, b: (P, K, d)."""
    n, m = a.shape[1], b.shape[1]
    cost = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=3)       # (P, n, m)
    acc = np.full((a.shape[0], n + 1, m + 1), np.inf)
    acc[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = cost[:, i - 1, j - 1]
            acc[:, i, j] = np.minimum(np.minimum(acc[:, i - 1, j - 1] + 2 * c, acc[:, i - 1, j] + c),
                                      acc[:, i, j - 1] + c)
    return acc[:, n, m] / (n + m)


def warped_distance(a, b, band=WARP_BAND) -> float:
    return float(_warped_many(np.asarray(a)[None], np.asarray(b)[None], band)[0])


def compare_many(desc, path, cy, t_desc, t_path, t_place, t_tol) -> np.ndarray:
    """Scores 0..1 of P windows against P templates (row i against row i).
    desc / t_desc (P, K, d), path / t_path (P, K, 2), cy / t_place / t_tol (P,) - t_place NaN: no place."""
    shape_d = _warped_many(desc, t_desc) / SHAPE_SCALE
    c = path - path.mean(1, keepdims=True)
    ext_c = (c.max(1) - c.min(1)).max(1)
    q = t_path - t_path.mean(1, keepdims=True)
    ext_t = (q.max(1) - q.min(1)).max(1)
    held = ext_t < 0.25                                   # a held sign: should stay put
    wm = np.where(held, 0.5, np.where(ext_t >= 0.6, 0.5, 0.3))   # taps are small and noisy
    shape_of_move = np.mean(np.linalg.norm(c / np.maximum(ext_c, 1e-6)[:, None, None]
                                           - q / np.maximum(ext_t, 1e-6)[:, None, None], axis=2), axis=1) / 0.45
    motion_d = np.where(ext_c < np.maximum(0.2, 0.3 * ext_t), 1.0,          # it should move, but didn't
                        shape_of_move + 0.5 * (ext_c > 3.5 * ext_t))
    motion_d = np.where(held, np.maximum(0.0, ext_c - 0.35) / 0.6, motion_d)
    has = ~np.isnan(t_place) & ~np.isnan(cy)
    place_d = np.where(has, np.maximum(0.0, np.abs(np.nan_to_num(cy) - np.nan_to_num(t_place)) - t_tol) / 0.2, 0.0)
    score = 1.0 - 0.6 * shape_d - wm * np.minimum(motion_d, 1.5) - 0.3 * np.minimum(place_d, 1.5)
    return np.clip(score, 0.0, 1.0)


def _place_tol(tm) -> float:
    return 0.12 if tm.source == "yours" else 0.2


def compare(desc, path, cy, tmpl: Template) -> float:
    """Score 0..1 of a resampled window against a template."""
    return float(compare_many(np.asarray(desc)[None], np.asarray(path)[None],
                              np.array([np.nan if cy is None else cy]), tmpl.desc[None], tmpl.path[None],
                              np.array([np.nan if tmpl.place_y is None else tmpl.place_y]),
                              np.array([_place_tol(tmpl)]))[0])


# ---- trained templates (train_word_signs.py) -----------------------------------------
from pathlib import Path  # noqa: E402

TRAINED_PATH = Path(__file__).with_name("word_templates.npz")
_TRAINED: dict | None = None


def trained() -> dict:
    """{"templates": sign_id -> [Template], "thresholds": sign_id -> score needed}, from
    word_templates.npz: extra templates made from many simulated signers (asl/signsim.py), and a
    threshold per sign set so other signs rarely reach it. Empty if the file is missing."""
    global _TRAINED
    if _TRAINED is None:
        _TRAINED = {"templates": {}, "thresholds": {}}
        try:
            z = np.load(TRAINED_PATH, allow_pickle=False)
            for sid, d, pth, dur, py in zip(z["ids"], z["desc"], z["path"], z["dur"], z["place"]):
                _TRAINED["templates"].setdefault(str(sid), []).append(
                    Template(d, pth, float(dur), None if np.isnan(py) else float(py), "trained"))
            _TRAINED["thresholds"] = {str(k): float(v) for k, v in zip(z["th_ids"], z["th"])}
        except (OSError, KeyError, ValueError) as exc:
            if TRAINED_PATH.exists():
                config.log_error("word sign templates", exc)
    return _TRAINED


def threshold_for(sign_id: str) -> float:
    """Score a sign needs: its trained threshold, else MATCH_THRESHOLD."""
    return trained()["thresholds"].get(sign_id, MATCH_THRESHOLD) if config.WORD_TRAINED else MATCH_THRESHOLD


# ---- live recogniser ---------------------------------------------------------------
@dataclass
class _Frame:
    t: float
    desc: np.ndarray
    x: float
    y: float
    s: float
    cy: float
    both: bool = False        # the other hand was in the picture too


@dataclass
class WordSignResult:
    letter: str          # the sign id (same field name as dynamic.DynamicResult)
    score: float


@dataclass
class WordSignRecognizer:
    clips: dict = field(default_factory=dict)       # sign_id -> list of frame lists
    history: float = 3.0

    def __post_init__(self):
        self.frames: list[_Frame] = []
        self.last_score = (None, 0.0)
        self.templates: dict[str, list[Template]] = {}
        self.set_clips(self.clips)

    def set_clips(self, clips: dict) -> None:
        """(Re)build templates: built-in + one per recording of yours."""
        self.clips = clips or {}
        self.templates = {s.sign_id: [builtin_template(s)] for s in WORD_SIGNS}
        if config.WORD_TRAINED:
            for sid, extra in trained()["templates"].items():
                if sid in self.templates:
                    self.templates[sid] = self.templates[sid] + list(extra)
        for sid, recs in self.clips.items():
            if sid not in self.templates:
                continue
            for rec in recs:
                tm = clip_template(rec)
                if tm is not None:
                    self.templates[sid].append(tm)

    def reset(self) -> None:
        self.frames.clear()

    @staticmethod
    def measure(raw_points, features, handedness: str, t, frame_h=None, pixels=None) -> dict:
        """One frame as stored in a recording: wrist position in the signer's view,
        hand size, and how high the hand is in the picture (0 top, 1 bottom)."""
        from .dynamic import DynamicRecognizer
        # pixels when we have them (same units across and down); raw is aspect-corrected too
        pts = (np.asarray(pixels, dtype=float)[:, :2] if pixels is not None
               else np.asarray(raw_points, dtype=float)[:, :2])
        scale = float(np.max(np.linalg.norm(pts - pts[0], axis=1))) or 1.0
        x, y = float(pts[0, 0]), float(pts[0, 1])
        if DynamicRecognizer._signer_mirror(handedness):
            x = -x
        if pixels is not None and frame_h:
            cy = float(np.mean(np.asarray(pixels)[:, 1])) / frame_h
        else:
            cy = float(np.mean(np.asarray(raw_points, dtype=float)[:, 1]))   # raw y: 0..1 of the height
        return {"t": float(t), "f": np.asarray(features, dtype=float), "x": x, "y": y,
                "s": scale, "cy": cy}

    def update(self, raw_points, features, handedness: str, t=None, frame_h=None,
               pixels=None, both=False) -> dict:
        t = time.perf_counter() if t is None else t
        m = self.measure(raw_points, features, handedness, t, frame_h, pixels)
        if self.frames and t - self.frames[-1].t > 0.4:
            self.frames.clear()                       # hand was gone: start afresh
        self.frames.append(_Frame(t, descriptor(features), m["x"], m["y"], m["s"], m["cy"], bool(both)))
        while self.frames and t - self.frames[0].t > self.history:
            self.frames.pop(0)
        return m

    def mark_gap(self, t=None) -> None:
        t = time.perf_counter() if t is None else t
        if self.frames and t - self.frames[-1].t > 0.4:
            self.frames.clear()

    def _windows(self):
        """Resampled (duration, desc, path, cy, both) for each window length the history covers
        (both: share of its frames with the other hand in the picture)."""
        fr = self.frames
        if len(fr) < 5:
            return []
        now = fr[-1].t
        t = np.array([f.t for f in fr])
        desc = np.array([f.desc for f in fr])
        scale = float(np.median([f.s for f in fr])) or 1.0
        pos = np.array([[f.x, f.y] for f in fr]) / scale
        cys = np.array([f.cy for f in fr])
        both = np.array([f.both for f in fr], float)
        out = []
        for dur in WINDOWS:
            i = int(np.searchsorted(t, now - dur))
            if i == 0 and t[0] > now - 0.85 * dur:
                break                                  # not enough history yet
            if len(t) - i < 5:
                continue
            d, p = _time_resample(t[i:], desc[i:], pos[i:])
            head = cys[i:i + max(2, (len(t) - i) // 3)]           # where the sign starts
            out.append((dur, d, p, float(np.mean(head)), float(np.mean(both[i:]))))
        return out

    def has_yours(self, sign_id) -> bool:
        return any(tm.source == "yours" for tm in self.templates.get(sign_id, ()))

    def scores(self, ids=None, source=None) -> dict[str, float]:
        """Best match per sign; ``source="yours"`` uses only your recordings."""
        wins = self._windows()
        ids = list(ids if ids is not None else self.templates)
        res = dict.fromkeys(ids, 0.0)
        rows, owner, tms = [], [], []
        for si, sid in enumerate(ids):
            for tm in self.templates.get(sid, ()):
                if source is not None and tm.source != source:
                    continue
                for wi, (dur, *_rest) in enumerate(wins):
                    if 0.55 * tm.duration <= dur <= 1.8 * tm.duration + 0.2:
                        rows.append(wi)
                        owner.append(si)
                        tms.append(tm)
        if not rows:
            return res
        sc = compare_many(np.stack([wins[w][1] for w in rows]), np.stack([wins[w][2] for w in rows]),
                          np.array([wins[w][3] for w in rows], float),
                          np.stack([tm.desc for tm in tms]), np.stack([tm.path for tm in tms]),
                          np.array([np.nan if tm.place_y is None else tm.place_y for tm in tms]),
                          np.array([_place_tol(tm) for tm in tms]))
        for k, (w, si) in enumerate(zip(rows, owner)):
            sid = ids[si]
            v = float(sc[k])
            sign = BY_ID.get(sid)
            if sign is not None and sign.two_handed and v > 0.3:
                v = min(1.0, v + BOTH_BONUS * min(1.0, wins[w][4] / 0.6))
            if v > res[sid]:
                res[sid] = v
        return res

    def detect(self, target: str, threshold=None, source=None):
        """A WordSignResult when ``target`` was just signed (then the history clears).
        threshold None: the sign's own (threshold_for)."""
        if target not in self.templates:
            return None
        threshold = threshold_for(target) if threshold is None else threshold
        sc = self.scores([target], source)[target]
        self.last_score = (target, sc)
        if sc >= threshold:
            self.reset()
            return WordSignResult(target, sc)
        return None


class PairedWordSigns:
    """Word signs from both hands: ``main`` follows the signing hand, ``other`` the second hand.

    Each keeps its own few seconds of history; a sign's score is the better of the two (the
    templates describe the dominant hand, and a left hand is mirrored, so either hand can make
    it). Same interface as WordSignRecognizer, plus ``other_hand`` in ``update``."""

    def __init__(self, clips=None, history: float = 3.0):
        self.main = WordSignRecognizer(clips or {}, history)
        self.other = WordSignRecognizer({}, history)
        self.other.templates = self.main.templates
        self.last_score = (None, 0.0)

    @property
    def frames(self):
        return self.main.frames

    @property
    def templates(self):
        return self.main.templates

    def set_clips(self, clips: dict) -> None:
        self.main.set_clips(clips)
        self.other.templates = self.main.templates

    def has_yours(self, sign_id) -> bool:
        return self.main.has_yours(sign_id)

    def reset(self) -> None:
        self.main.reset()
        self.other.reset()

    def swap(self) -> None:
        """The signing hand changed to the other hand: their histories trade places."""
        self.main.frames, self.other.frames = self.other.frames, self.main.frames

    def mark_gap(self, t=None) -> None:
        self.main.mark_gap(t)
        self.other.mark_gap(t)

    def update(self, raw_points, features, handedness: str, t=None, frame_h=None, pixels=None,
               other_hand=None) -> dict:
        """One frame: the signing hand's landmarks, and the other HandObservation (or None)."""
        t = time.perf_counter() if t is None else t
        m = self.main.update(raw_points, features, handedness, t, frame_h, pixels,
                             both=other_hand is not None)
        if other_hand is not None:
            self.other.update(other_hand.raw, other_hand.features, other_hand.handedness, t, frame_h,
                              other_hand.pixels, both=True)
        else:
            self.other.mark_gap(t)                    # (a brief drop-out keeps its history)
        return m

    def scores(self, ids=None, source=None) -> dict[str, float]:
        res = self.main.scores(ids, source)
        if len(self.other.frames) >= 5:
            for sid, sc in self.other.scores(ids, source).items():
                res[sid] = max(res.get(sid, 0.0), sc)
        return res

    def detect(self, target: str, threshold=None, source=None):
        if target not in self.templates:
            return None
        threshold = threshold_for(target) if threshold is None else threshold
        sc = self.scores([target], source)[target]
        self.last_score = (target, sc)
        if sc >= threshold:
            self.reset()
            return WordSignResult(target, sc)
        return None
