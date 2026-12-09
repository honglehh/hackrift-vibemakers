"""Train the static-letter classifier (24 letters + NONE).

Data sources, merged automatically:
  * synthetic bootstrap data from the kinematic hand model (default on);
  * your recordings in asl_game.db (game.py dev mode / calibrate.py), up-weighted.
    A letter with >= --override-min recordings uses ONLY your samples (its
    synthetic data is dropped), so your recordings define that letter;
  * legacy data/calibration.csv, if present;
  * any landmark CSVs in data/external/ or passed with --csv.

Usage:
    python tools/train_model.py                      # synthetic + whatever real data exists
    python tools/train_model.py --no-synthetic       # only real recordings / CSVs
    python tools/train_model.py --csv path/to/asl.csv
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import argparse
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from asl import db
from asl.datasets import load_landmark_csv, synthetic_dataset


def gather(args):
    real_X, real_y, own = [], [], {}
    # 1) your recordings (dev mode in game.py / calibrate.py), stored in SQLite
    if config.DB_PATH.exists():
        conn = db.connect()
        feats, labels = db.load_samples(conn)
        conn.close()
        if labels:
            X = np.asarray(feats, dtype=np.float32)
            y = np.asarray(labels)
            real_X.append(X)
            real_y.append(y)
            own = Counter(labels)
            print(f"your recordings (asl_game.db): {len(y)} samples, {len(own)} classes")
    # 2) legacy calibration CSV + external datasets
    csvs = list(args.csv or [])
    if config.CALIBRATION_CSV.exists():
        csvs.append(config.CALIBRATION_CSV)
    if config.EXTERNAL_CSV_DIR.exists():
        csvs += sorted(config.EXTERNAL_CSV_DIR.glob("*.csv"))
    for p in csvs:
        X, y = load_landmark_csv(Path(p))
        print(f"{p}: {len(y)} samples, {len(set(y))} classes")
        if len(y):
            real_X.append(X)
            real_y.append(y)

    parts = []
    if not args.no_synthetic:
        # Letters you recorded enough of are defined by YOUR samples only:
        # their synthetic versions are dropped so the two can't disagree.
        override = {k for k, n in own.items()
                    if k != config.NONE_LABEL and n >= args.override_min}
        t = time.time()
        Xs, ys = synthetic_dataset(args.per_class, args.none_count, args.seed, override)
        if own:
            Xs, ys = _drop_none_near_real(Xs, ys, real_X[0], real_y[0])
        print(f"synthetic: {len(ys)} samples ({time.time() - t:.1f}s); "
              f"replaced by your recordings: {''.join(sorted(override)) or '-'}")
        parts.append((Xs, ys))
    for X, y in zip(real_X, real_y):
        # Real samples are rarer but far more valuable than synthetic ones.
        reps = args.real_weight if not args.no_synthetic else 1
        parts.append((np.repeat(X, reps, axis=0), np.repeat(y, reps)))
    if not parts:
        raise SystemExit("No training data. Remove --no-synthetic or record samples in dev mode.")
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    return X, y


def _drop_none_near_real(Xs, ys, Xr, yr, radius=0.25):
    """Remove synthetic NONE samples that sit on top of your real letter samples."""
    letters = Xr[yr != config.NONE_LABEL]
    if not len(letters):
        return Xs, ys
    none_idx = np.where(ys == config.NONE_LABEL)[0]
    keep = np.ones(len(ys), dtype=bool)
    for chunk in np.array_split(none_idx, max(1, len(none_idx) // 1000)):
        d = np.linalg.norm(Xs[chunk, None, :] - letters[None, :, :], axis=2).min(axis=1)
        keep[chunk[d < radius]] = False
    dropped = int((~keep).sum())
    if dropped:
        print(f"dropped {dropped} synthetic NONE samples that overlap your recorded letters")
    return Xs[keep], ys[keep]


def rejection_report(model, X, y):
    probs = model.predict_proba(X)
    classes = model.classes_
    order = np.argsort(probs, axis=1)[:, ::-1]
    top = classes[order[:, 0]]
    conf = probs[np.arange(len(y)), order[:, 0]]
    margin = conf - probs[np.arange(len(y)), order[:, 1]]
    accepted = (top != config.NONE_LABEL) & (conf >= config.CONFIDENCE_THRESHOLD) & \
               (margin >= config.MARGIN_THRESHOLD)
    letters = y != config.NONE_LABEL
    correct_accept = accepted & (top == y)
    false_accept = accepted & (top != y)
    print(f"  letters accepted correctly : {correct_accept[letters].mean():6.1%}")
    print(f"  letters rejected (too unsure): {(~accepted[letters]).mean():6.1%}")
    print(f"  WRONG letter accepted       : {false_accept[letters].mean():6.2%}")
    print(f"  NONE poses falsely accepted : {accepted[~letters].mean():6.2%}")
    confusions = Counter((t, p) for t, p, a in zip(y, top, false_accept) if a)
    if confusions:
        print("  top false accepts:", ", ".join(f"{t}->{p}:{n}" for (t, p), n in confusions.most_common(6)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=600, help="synthetic samples per letter")
    ap.add_argument("--none-count", type=int, default=7000, help="synthetic NONE samples")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--csv", nargs="*", help="extra landmark CSV files")
    ap.add_argument("--real-weight", type=int, default=6, help="repeat real samples N times")
    ap.add_argument("--override-min", type=int, default=30,
                    help="recorded samples needed before your data replaces a letter's synthetic data")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(config.CLASSIFIER_PATH))
    args = ap.parse_args()

    X, y = gather(args)
    print("class counts:", {str(k): v for k, v in sorted(Counter(y).items())})
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.15, random_state=args.seed, stratify=y)

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=256,
                      learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                      n_iter_no_change=8, random_state=args.seed))
    t = time.time()
    model.fit(Xtr, ytr)
    print(f"trained in {time.time() - t:.1f}s; held-out accuracy "
          f"{accuracy_score(yte, model.predict(Xte)):.2%}")
    print(f"strict rejection (conf >= {config.CONFIDENCE_THRESHOLD}, "
          f"margin >= {config.MARGIN_THRESHOLD}) on held-out data:")
    rejection_report(model, Xte, yte)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": {
        "classes": list(model.classes_), "samples": int(len(y)),
        "synthetic": not args.no_synthetic, "trained_at": time.strftime("%Y-%m-%d %H:%M"),
    }}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
