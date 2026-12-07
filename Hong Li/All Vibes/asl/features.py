"""Landmark normalisation: translation, scale and handedness invariance."""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3

WRIST = 0
THUMB = [1, 2, 3, 4]
INDEX = [5, 6, 7, 8]
MIDDLE = [9, 10, 11, 12]
RING = [13, 14, 15, 16]
PINKY = [17, 18, 19, 20]
FINGERS = [INDEX, MIDDLE, RING, PINKY]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def landmarks_to_array(landmarks, aspect: float = 1.0) -> np.ndarray:
    """MediaPipe landmark list -> (21, 3) array with aspect-corrected x/z.

    MediaPipe x is normalised by image width and y by height; multiplying x
    (and z, which shares x's scale) by width/height makes the units square.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    return pts


def normalize_landmarks(points, handedness: str = "Right") -> np.ndarray:
    """(21, 3) raw landmarks -> 63-float feature vector.

    1. subtract the wrist so the hand position on screen does not matter;
    2. mirror x for left hands so both hands share the right-hand model;
    3. divide by the max wrist distance so camera distance does not matter.
    The operation is idempotent, so already-normalised CSV rows pass through.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(NUM_LANDMARKS, 3).copy()
    pts -= pts[WRIST]
    if handedness and handedness.lower().startswith("l"):
        pts[:, 0] *= -1.0
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale < 1e-6:
        return np.zeros(NUM_FEATURES, dtype=np.float32)
    return (pts / scale).reshape(-1).astype(np.float32)


def finger_extension(features: np.ndarray) -> list[bool]:
    """Geometric check of which of index/middle/ring/pinky are extended.

    A finger counts as extended when its tip is far from the wrist and
    farther out than its PIP joint. Used to gate the J/Z motion detector.
    """
    pts = np.asarray(features, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    dist = np.linalg.norm(pts, axis=1)
    out = []
    for f in FINGERS:
        mcp, pip, _dip, tip = f
        out.append(bool(dist[tip] > dist[pip] * 1.05 and dist[tip] > dist[mcp] * 1.25))
    return out
