"""Kinematic hand model used to bootstrap a dataset without any downloads.

Each ASL handshape is described by finger joint angles, finger spread, where
the thumb tip goes, and the hand's overall rotation. The model turns that
into 21 MediaPipe-style landmarks (x right, y down, z toward camera < 0) for
a right hand seen in a mirrored selfie view with the palm toward the camera.

Synthetic data is only a bootstrap: real hands differ, so record a few
seconds per letter with `calibrate.py` for reliable recognition.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .features import normalize_landmarks

# ---- Skeleton geometry (palm length ~= 1) -----------------------------------
MCP_POS = np.array([
    [-0.32, -0.92, 0.0],   # index MCP (5)
    [-0.09, -0.96, 0.0],   # middle MCP (9)
    [0.13, -0.90, 0.0],    # ring MCP (13)
    [0.33, -0.78, 0.0],    # pinky MCP (17)
])
BONES = np.array([
    [0.42, 0.25, 0.21],
    [0.46, 0.29, 0.22],
    [0.43, 0.27, 0.21],
    [0.33, 0.21, 0.19],
])
THUMB_CMC = np.array([-0.25, -0.18, -0.02])
THUMB_BONES = np.array([0.34, 0.28, 0.24])
THUMB_DEFAULT_DIR = np.array([-0.7, -0.6, -0.3])
PALM_NORMAL = np.array([0.0, 0.0, -1.0])     # palm faces the camera

# ---- Finger states (MCP, PIP, DIP flexion in degrees) -----------------------
EXT = (0, 0, 0)
CURL = (88, 105, 60)        # tight fist
HOOK_E = (25, 100, 75)      # E: tips curled down onto the thumb
C_CURVE = (30, 40, 25)
O_CURVE = (50, 65, 40)
TOUCH = (55, 75, 45)        # curved down to touch the thumb (D, F)
X_HOOK = (15, 95, 65)
DRAPE = (75, 95, 40)        # M / N: fingers folded over the thumb
TOGETHER = (3, 0, -2, -4)   # abduction: positive = toward pinky side


def _at(idx, off=(0, 0, 0)):
    return ("at", idx, np.array(off, dtype=float))


def _between(i, j, off=(0, 0, 0)):
    return ("between", (i, j), np.array(off, dtype=float))


def _abs(*xyz):
    return ("abs", None, np.array(xyz, dtype=float))


@dataclass
class HandPose:
    fingers: tuple                      # 4 x (mcp, pip, dip)
    abduction: tuple = TOGETHER         # 4 spreads in degrees
    thumb: tuple = field(default_factory=lambda: _abs(0.05, -0.55, -0.15))
    rotation: tuple = (0.0, 0.0, 0.0)   # pitch (x), yaw (y), roll (z) degrees


LETTER_POSES: dict[str, HandPose] = {
    "A": HandPose((CURL,) * 4, thumb=_abs(-0.40, -0.72, -0.10)),
    "B": HandPose((EXT,) * 4, thumb=_abs(0.08, -0.45, -0.12)),
    "C": HandPose((C_CURVE,) * 4, abduction=(0, 0, 0, 0),
                  thumb=_at(8, (0.0, 0.5, 0.05)), rotation=(0, 55, 0)),
    "D": HandPose((EXT, TOUCH, TOUCH, TOUCH), thumb=_at(12, (0, 0, -0.02))),
    "E": HandPose((HOOK_E,) * 4, thumb=_abs(0.0, -0.70, -0.20)),
    "F": HandPose((TOUCH, EXT, EXT, EXT), abduction=(0, -3, 5, 14),
                  thumb=_at(8, (0, 0, -0.02))),
    "G": HandPose((EXT, CURL, CURL, CURL), thumb=_abs(-0.40, -1.15, -0.10),
                  rotation=(0, 80, -90)),
    "H": HandPose((EXT, EXT, CURL, CURL), abduction=(3, -3, 0, 0),
                  thumb=_at(14, (0, 0, -0.05)), rotation=(0, 80, -90)),
    "I": HandPose((CURL, CURL, CURL, EXT), thumb=_at(10, (0, 0.05, -0.08))),
    "K": HandPose((EXT, EXT, CURL, CURL), abduction=(-8, 12, 0, 0),
                  thumb=_between(5, 9, (0, -0.30, -0.12))),
    "L": HandPose((EXT, CURL, CURL, CURL), thumb=_abs(-0.80, -0.45, -0.05)),
    "M": HandPose((DRAPE, DRAPE, DRAPE, CURL), thumb=_between(14, 18, (0, 0.05, -0.05))),
    "N": HandPose((DRAPE, DRAPE, CURL, CURL), thumb=_between(10, 14, (0, 0.05, -0.05))),
    "O": HandPose((O_CURVE,) * 4, abduction=(0, 0, 0, 0),
                  thumb=_between(8, 12), rotation=(0, 35, 0)),
    "P": HandPose((EXT, EXT, CURL, CURL), abduction=(-8, 12, 0, 0),
                  thumb=_between(5, 9, (0, -0.30, -0.12)), rotation=(-30, 50, 150)),
    "Q": HandPose((EXT, CURL, CURL, CURL), thumb=_abs(-0.40, -1.15, -0.10),
                  rotation=(-30, 60, 170)),
    "R": HandPose((EXT, EXT, CURL, CURL), abduction=(12, -12, 0, 0),
                  thumb=_at(14, (0, 0, -0.05))),
    "S": HandPose((CURL,) * 4, thumb=_between(6, 10, (0.05, 0.12, -0.14))),
    "T": HandPose((CURL,) * 4, thumb=_between(6, 10, (0, 0, -0.02))),
    "U": HandPose((EXT, EXT, CURL, CURL), abduction=(2, -2, 0, 0),
                  thumb=_at(14, (0, 0, -0.05))),
    "V": HandPose((EXT, EXT, CURL, CURL), abduction=(-10, 10, 0, 0),
                  thumb=_at(14, (0, 0, -0.05))),
    "W": HandPose((EXT, EXT, EXT, CURL), abduction=(-12, 0, 12, 0),
                  thumb=_at(20, (0, 0, -0.04))),
    "X": HandPose((X_HOOK, CURL, CURL, CURL), thumb=_at(10, (0, 0.05, -0.08))),
    "Y": HandPose((CURL, CURL, CURL, EXT), abduction=(0, 0, 0, 22),
                  thumb=_abs(-0.85, -0.50, -0.05)),
}
# Dynamic letters: the handshape the motion is made with.
LETTER_POSES["J"] = LETTER_POSES["I"]
LETTER_POSES["Z"] = HandPose((EXT, CURL, CURL, CURL), thumb=_at(10, (0, 0.05, -0.08)))

STATIC_LETTERS = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]
DYNAMIC_LETTERS = ["J", "Z"]


# ---- Geometry helpers --------------------------------------------------------
def _rot(pitch, yaw, roll):
    p, y, r = np.radians([pitch, yaw, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _two_link(base, target, l1, l2, bend_hint):
    v = target - base
    d = float(np.clip(np.linalg.norm(v), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
    u = _unit(v) if np.linalg.norm(v) > 1e-9 else np.array([0.0, -1.0, 0.0])
    w = bend_hint - np.dot(bend_hint, u) * u
    w = _unit(w) if np.linalg.norm(w) > 1e-6 else _unit(np.cross(u, [0, 0, 1.0]))
    cos_a = np.clip((l1 ** 2 + d ** 2 - l2 ** 2) / (2 * l1 * d), -1, 1)
    a = np.arccos(cos_a)
    joint = base + l1 * (np.cos(a) * u + np.sin(a) * w)
    return joint, base + d * u


def build_landmarks(pose: HandPose, bone_scale=None) -> np.ndarray:
    """HandPose -> (21, 3) landmarks in hand-local image-like coordinates."""
    pts = np.zeros((21, 3))
    bones = BONES if bone_scale is None else BONES * bone_scale[:, None]
    for f in range(4):
        base = 5 + 4 * f
        a = np.radians(pose.abduction[f])
        d = np.array([np.sin(a), -np.cos(a), 0.0])
        pts[base] = MCP_POS[f]
        theta = 0.0
        for s in range(3):
            theta += np.radians(pose.fingers[f][s])
            seg = d * np.cos(theta) + PALM_NORMAL * np.sin(theta)
            pts[base + s + 1] = pts[base + s] + bones[f][s] * seg

    kind, ref, off = pose.thumb
    if kind == "abs":
        target = off.copy()
    elif kind == "at":
        target = pts[ref] + off
    else:
        target = (pts[ref[0]] + pts[ref[1]]) / 2 + off

    pts[1] = THUMB_CMC
    u1 = _unit(0.5 * _unit(THUMB_DEFAULT_DIR) + 0.5 * _unit(target - THUMB_CMC))
    pts[2] = THUMB_CMC + THUMB_BONES[0] * u1
    pts[3], pts[4] = _two_link(pts[2], target, THUMB_BONES[1], THUMB_BONES[2],
                               np.array([-1.0, 0.0, -0.5]))

    return pts @ _rot(*pose.rotation).T


def pose_features(pose: HandPose, bone_scale=None, z_scale=1.0) -> np.ndarray:
    pts = build_landmarks(pose, bone_scale)
    pts[:, 2] *= z_scale
    return normalize_landmarks(pts, "Right")


def canonical_features(letter: str) -> np.ndarray:
    """Clean reference feature vector for a letter (stored in the DB)."""
    return pose_features(LETTER_POSES[letter], z_scale=0.6)


# ---- Augmentation ------------------------------------------------------------
def _thumb_target(pose: HandPose) -> np.ndarray:
    pts = build_landmarks(replace(pose, rotation=(0, 0, 0)))
    return pts[4]


def jitter_pose(pose: HandPose, rng, angle_sd=7.0, abd_sd=4.0, thumb_sd=0.04,
                rot_sd=(10.0, 14.0, 10.0)) -> HandPose:
    fingers = tuple(
        tuple(float(np.clip(a + rng.normal(0, angle_sd), -10, 120)) for a in f)
        for f in pose.fingers
    )
    abduction = tuple(float(a + rng.normal(0, abd_sd)) for a in pose.abduction)
    kind, ref, off = pose.thumb
    thumb = (kind, ref, off + rng.normal(0, thumb_sd, 3))
    rotation = tuple(float(r + rng.normal(0, s)) for r, s in zip(pose.rotation, rot_sd))
    return HandPose(fingers, abduction, thumb, rotation)


def augmented_features(pose: HandPose, rng, noise=0.012, **jitter) -> np.ndarray:
    p = jitter_pose(pose, rng, **jitter)
    bone_scale = rng.normal(1.0, 0.06, 4)
    feat = pose_features(p, bone_scale, z_scale=rng.uniform(0.35, 1.0))
    feat = feat + rng.normal(0, noise, feat.shape)
    return normalize_landmarks(feat.reshape(21, 3), "Right")


# ---- NONE (invalid / transitional) samples -----------------------------------
def _pose_signature(pose: HandPose):
    return (np.array(pose.fingers, dtype=float), np.array(pose.abduction, dtype=float),
            _thumb_target(pose), np.array(pose.rotation, dtype=float))


_LETTER_SIGS = {k: _pose_signature(v) for k, v in LETTER_POSES.items()
                if k in STATIC_LETTERS}


def _angle_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def resembles_letter(pose: HandPose) -> bool:
    """True if a candidate NONE pose is actually close to a real letter."""
    f, ab, th, rot = _pose_signature(pose)
    for lf, lab, lth, lrot in _LETTER_SIGS.values():
        finger_ok = np.max(np.mean(np.abs(f - lf), axis=1)) < 30
        abd_ok = np.max(np.abs(ab - lab)) < 14
        thumb_ok = np.linalg.norm(th - lth) < 0.20
        rot_ok = np.max(_angle_diff(rot, lrot)) < 35
        if finger_ok and abd_ok and thumb_ok and rot_ok:
            return True
    return False


_PRESETS = [EXT, CURL, HOOK_E, C_CURVE, O_CURVE, TOUCH, X_HOOK, DRAPE]


def random_invalid_pose(rng) -> HandPose:
    """A random non-ASL pose: noise, letter blends, or one-finger-wrong."""
    mode = rng.random()
    letters = list(_LETTER_SIGS)
    if mode < 0.4:      # fully random hand
        fingers = tuple(
            _PRESETS[rng.integers(len(_PRESETS))] if rng.random() < 0.5 else
            (rng.uniform(-5, 95), rng.uniform(0, 110), rng.uniform(0, 80))
            for _ in range(4))
        pose = HandPose(
            fingers, tuple(rng.uniform(-20, 20, 4)),
            _abs(rng.uniform(-0.9, 0.4), rng.uniform(-1.3, -0.2), rng.uniform(-0.5, 0.05)),
            (rng.uniform(-45, 45), rng.uniform(-90, 90), rng.uniform(-180, 60)))
    elif mode < 0.75:   # transitional: halfway between two letters
        a = LETTER_POSES[letters[rng.integers(len(letters))]]
        b = LETTER_POSES[letters[rng.integers(len(letters))]]
        t = rng.uniform(0.35, 0.65)
        ta, tb = _thumb_target(a), _thumb_target(b)
        pose = HandPose(
            tuple(tuple((1 - t) * x + t * y for x, y in zip(fa, fb))
                  for fa, fb in zip(a.fingers, b.fingers)),
            tuple((1 - t) * x + t * y for x, y in zip(a.abduction, b.abduction)),
            _abs(*((1 - t) * ta + t * tb)),
            tuple((1 - t) * x + t * y for x, y in zip(a.rotation, b.rotation)))
    else:               # sloppy letter: one finger or the thumb badly wrong
        base = LETTER_POSES[letters[rng.integers(len(letters))]]
        fingers = list(base.fingers)
        if rng.random() < 0.6:
            i = rng.integers(4)
            fingers[i] = CURL if fingers[i] == EXT else EXT
            thumb = base.thumb
        else:
            thumb = _abs(rng.uniform(-0.9, 0.4), rng.uniform(-1.3, -0.2),
                         rng.uniform(-0.5, 0.05))
        pose = HandPose(tuple(fingers), base.abduction, thumb, base.rotation)
    return pose


def none_features(rng, max_tries=50) -> np.ndarray:
    for _ in range(max_tries):
        pose = random_invalid_pose(rng)
        if not resembles_letter(pose):
            return augmented_features(pose, rng, angle_sd=3.0, abd_sd=2.0,
                                      thumb_sd=0.02, rot_sd=(5.0, 5.0, 5.0))
    return augmented_features(pose, rng)
