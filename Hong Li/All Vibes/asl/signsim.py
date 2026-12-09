"""Realistic synthetic signing for stress tests: the clean hand model, turned and wobbled the way a
real hand in front of a webcam is.

``Style`` is one person's take on a sign: how the wrist is turned (yaw / pitch / roll), how well
MediaPipe guesses depth (``z`` - it often flattens it), a fixed personal finger-curl bias, tracker
jitter, hand size in the picture, speed, how big the movement is and how near the right place they
start. ``performance`` turns a sign + style into camera frames (hand objects with .raw / .pixels /
.features, like asl.tracker.HandObservation)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import signguide as G, wordsigns as W
from .face import Face
from .features import normalize_landmarks

FW, FH = 1280, 720
FACE = Face(np.array([640.0, 260.0]), 190.0, (545, 160, 190, 190))
FPS = 30


def rot(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    return W._axis_rot("y", yaw) @ W._axis_rot("x", pitch) @ W._axis_rot("z", roll)


@dataclass
class Style:
    yaw: float = 0.0          # degrees, turn about the vertical
    pitch: float = 0.0        # tip toward / away from the camera
    roll: float = 0.0         # tilt in the picture
    z: float = 1.0            # MediaPipe depth scale (it tends to flatten: < 1)
    bias: float = 0.0         # personal finger-shape offset (fraction of hand size)
    jitter: float = 0.01      # tracker noise per frame (fraction of hand size)
    size: float = 0.21        # hand length as a fraction of the frame height
    speed: float = 1.0        # 1 = the template's own pace; 1.4 = 40 % slower
    reach: float = 1.0        # movement size multiplier
    off: tuple = (0.0, 0.0)   # start this far from the aim point (face heights)
    seed: int = 0

    @classmethod
    def random(cls, rng, hard=1.0) -> "Style":
        """A plausible signer. ``hard`` scales every deviation (0 = the clean model)."""
        return cls(yaw=rng.uniform(-25, 25) * hard, pitch=rng.uniform(-20, 20) * hard,
                   roll=rng.uniform(-18, 18) * hard, z=1.0 - rng.uniform(0, 0.55) * hard,
                   bias=0.035 * hard, jitter=0.006 + 0.01 * hard,
                   size=rng.uniform(0.16, 0.27), speed=rng.uniform(0.75, 1.4),
                   reach=rng.uniform(0.75, 1.35), off=tuple(rng.uniform(-0.25, 0.25, 2) * hard),
                   seed=int(rng.integers(1 << 30)))


class Hand:
    handedness = "Right"
    score = 1.0

    def __init__(self, pts, anchor_idx, at, size):
        p = pts * (size * FH) / max(np.max(np.linalg.norm(pts - pts[0], axis=1)), 1e-6)
        p[:, :2] += np.asarray(at, float) - p[anchor_idx, :2]
        self.pixels = p[:, :2].copy()
        self.raw = p / FH          # like asl.tracker: x and z aspect-corrected to y's units
        self.features = normalize_landmarks(self.raw, "Right")


def _rot_log(r) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    c = np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)
    a = float(np.arccos(c))
    if a < 1e-6:
        return np.zeros(3)
    if np.pi - a < 1e-4:                                   # half turn: axis from the symmetric part
        w, v = np.linalg.eigh((r + r.T) / 2)
        return v[:, int(np.argmax(w))] * a
    return a / (2 * np.sin(a)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def _rot_exp(v) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def morph_points(start, end, k: float) -> np.ndarray:
    """A hand part-way (k 0..1) from one (shape, orientation) to another: the fingers reshape and
    the wrist turns smoothly, as a real hand does, instead of the points sliding straight across."""
    c = W.canonical_points(start[0]) * (1 - k) + W.canonical_points(end[0]) * k
    m0, m1 = W.orient_matrix(start[1]), W.orient_matrix(end[1])
    m = m0 @ _rot_exp(k * _rot_log(m0.T @ m1))
    pts = c @ m.T
    pts[:, 2] *= 0.6
    return pts


def _shape(sign_shape, st: Style, rng, personal, pts=None):
    pts = W.pose_points(*sign_shape) if pts is None else pts
    span = np.max(np.linalg.norm(pts - pts[0], axis=1))
    pts = pts + personal * span
    pts = pts @ rot(st.yaw, st.pitch, st.roll).T
    pts[:, 2] *= st.z
    return pts + rng.normal(0, st.jitter * span, pts.shape)


def performance(sign_id, st: Style, hold=0.5, after=0.35) -> list:
    """Frames of one go at a sign: hold the start shape at the place, move, hold the end a moment."""
    sign = W.BY_ID[sign_id]
    rng = np.random.default_rng(st.seed)
    personal = rng.normal(0, st.bias, (21, 3))
    personal[0] = 0.0
    contact = G.contact_point(sign_id) if hasattr(G, "contact_point") else G.CONTACT.get(sign_id, 9)
    place = G.PLACES.get(sign.place)
    if place is not None:
        aim = np.array(FACE.at(*place["aim"])) + np.array(st.off) * FACE.height
    else:
        aim = np.array([700.0, 520.0]) + np.array(st.off) * FACE.height
    n = max(4, int(W.builtin_template(sign).duration * st.speed * FPS))
    pth = W._resample_path(sign.path, n)
    pth = (pth - pth[0]) * st.size * FH * st.reach
    out = [Hand(_shape(sign.start, st, rng, personal), contact, aim + rng.normal(0, 2, 2), st.size)
           for _ in range(int(hold * FPS))]
    lo = rng.uniform(0.15, 0.45)                         # when this signer changes the shape
    hi = min(1.0, lo + rng.uniform(0.3, 0.55))
    for i in range(n):
        u = i / max(n - 1, 1)
        if sign.end:
            k = float(np.clip((u - lo) / (hi - lo), 0, 1))
            pts = _shape(sign.start, st, rng, personal, morph_points(sign.start, sign.end, k))
        else:
            pts = _shape(sign.start, st, rng, personal)
        out.append(Hand(pts, contact, aim + pth[i] + rng.normal(0, 2, 2), st.size))
    end = sign.end or sign.start
    out += [Hand(_shape(end, st, rng, personal), contact, aim + pth[-1] + rng.normal(0, 2, 2), st.size)
            for _ in range(int(after * FPS))]
    return out


def guide_result(sign_id, frames, target=None) -> bool:
    """Does the Learn guide for ``target`` (default: the sign itself) finish on these frames?"""
    g = G.SignGuide(target or sign_id)
    for k, h in enumerate(frames):
        if g.update(h, FACE, k / FPS, mirror=False).stage == "done":
            return True
    return False


def recogniser_score(sign_id, frames, target=None, rec=None) -> float:
    """Best whole-movement score for ``target`` while these frames play."""
    rec = rec or W.WordSignRecognizer({})
    rec.reset()
    tgt = target or sign_id
    best = 0.0
    for k, h in enumerate(frames):
        rec.update(h.raw, h.features, "Right", t=100 + k / FPS, frame_h=FH, pixels=h.pixels)
        if k % 3 == 0 or k == len(frames) - 1:
            best = max(best, rec.scores([tgt])[tgt])
    return best


def free_result(frames, ids=None, rec=None) -> list:
    """Signs the free-signing listener reports for these frames (then the hands drop)."""
    ids = list(ids or [s.sign_id for s in W.WORD_SIGNS])
    rec = rec or W.WordSignRecognizer({})
    rec.reset()
    lst = G.FreeListener(ids, scorer=rec.scores)
    got = []
    for k, h in enumerate(list(frames) + [None] * 60):
        t = 100 + k / FPS
        if h is not None:
            rec.update(h.raw, h.features, "Right", t=t, frame_h=FH, pixels=h.pixels)
        else:
            rec.mark_gap(t)
        got += [e.letter for e in lst.update(h, FACE, t, False)]
    return got
