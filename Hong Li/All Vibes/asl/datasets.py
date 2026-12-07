"""Synthetic dataset generation and CSV loading."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import config
from .features import NUM_FEATURES, normalize_landmarks
from .handmodel import LETTER_POSES, STATIC_LETTERS, augmented_features, none_features

NONE_ALIASES = {"NONE", "NOTHING", "BLANK", "DEL", "DELETE", "SPACE", "INVALID", "OTHER"}
VALID = set(STATIC_LETTERS) | {config.NONE_LABEL}


def synthetic_dataset(per_class: int = 600, none_count: int = 6000, seed: int = 7,
                      skip_letters=()):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for letter in STATIC_LETTERS:
        if letter in skip_letters:
            continue
        for _ in range(per_class):
            X.append(augmented_features(LETTER_POSES[letter], rng))
            y.append(letter)
    for _ in range(none_count):
        X.append(none_features(rng))
        y.append(config.NONE_LABEL)
    return np.array(X, dtype=np.float32), np.array(y)


def _canonical_label(raw: str) -> str | None:
    s = str(raw).strip().upper()
    if s in NONE_ALIASES:
        return config.NONE_LABEL
    return s if s in VALID else None   # J/Z (motion) and unknown labels skipped


def load_landmark_csv(path: Path):
    """Load a landmark CSV and return normalised (X, y).

    Accepted layouts (header row required):
      * a label column named label/letter/class/sign/target (else the first column);
      * 63 numeric columns as x0,y0,z0,x1,... (interleaved) OR x0..x20,y0..y20,z0..z20
        (planar - detected from the header names);
      * 42 numeric columns (x/y only) - z is filled with 0.
    An optional 'handedness' column (Left/Right) mirrors left-hand rows.
    Rows are re-normalised, which is a no-op for already-normalised data.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    lower = [h.strip().lower() for h in header]
    label_idx = next((i for i, h in enumerate(lower)
                      if h in ("label", "letter", "class", "sign", "target", "y")), 0)
    hand_idx = next((i for i, h in enumerate(lower) if h in ("handedness", "hand")), None)
    num_idx = [i for i in range(len(header)) if i not in (label_idx, hand_idx)]
    if rows:
        num_idx = [i for i in num_idx if _is_number(rows[0][i])]
    if len(num_idx) not in (42, 63):
        raise ValueError(f"{path}: expected 42 or 63 numeric columns, found {len(num_idx)}")
    dims = 3 if len(num_idx) == 63 else 2
    names = [lower[i] for i in num_idx]
    planar = all(n.startswith("x") or n.endswith("x") for n in names[:21])

    X, y = [], []
    for row in rows:
        label = _canonical_label(row[label_idx])
        if label is None:
            continue
        vals = np.array([float(row[i]) for i in num_idx], dtype=np.float32)
        pts = vals.reshape(dims, 21).T if planar else vals.reshape(21, dims)
        if dims == 2:
            pts = np.hstack([pts, np.zeros((21, 1), dtype=np.float32)])
        hand = row[hand_idx] if hand_idx is not None else "Right"
        X.append(normalize_landmarks(pts, hand))
        y.append(label)
    return np.array(X, dtype=np.float32).reshape(-1, NUM_FEATURES), np.array(y)


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def append_calibration(rows, path: Path = config.CALIBRATION_CSV) -> None:
    """rows: iterable of (label, 63 normalised floats)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"])
        for label, feat in rows:
            w.writerow([label] + [f"{v:.5f}" for v in feat])
