"""Train the word-sign recogniser on simulated signers: python tools/train_word_signs.py

The built-in templates are one tidy, textbook take on each sign. Real people turn their wrist,
start a little off, change the hand shape earlier or later, move bigger or smaller, and the
tracker's depth is rough. This script:

1. makes PER_SIGN simulated performances of each of the 50 signs (asl/signsim.py: random wrist
   turn, flattened depth, a personal finger-shape bias, jitter, speed, size and timing) and keeps
   each as an extra template, the same way your own recordings (developer mode) are kept;
2. plays a fresh set of performances of *every* sign against every sign, and gives each sign the
   score it needs: high enough that other signs rarely reach it, so look-alike signs (THANK YOU /
   GOOD, MILK / a held fist) need a clearer match than distinctive ones;
3. saves both to asl/word_templates.npz, which asl/wordsigns.py loads (config.WORD_TRAINED).

Takes a minute or two. Re-run it after changing a sign in asl/wordsigns.py."""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import argparse
import time

import numpy as np

import config
from asl import signsim as S, wordsigns as W

PER_SIGN = 6            # training performances kept per sign
CHECK = 5               # validation performances per sign, for the thresholds
FALSE_RATE = 0.01       # share of other signs' performances allowed to reach a sign's threshold
TH_MIN, TH_MAX = 0.5, 0.82


def recording(frames) -> list:
    """Simulated frames -> the dicts a recording stores (WordSignRecognizer.measure)."""
    out = []
    for k, h in enumerate(frames):
        m = W.WordSignRecognizer.measure(h.raw, h.features, "Right", 100 + k / S.FPS, S.FH, h.pixels)
        m["f"] = [float(v) for v in m["f"]]               # as saved in the database
        out.append(m)
    return out


def make_templates(rng, per_sign=PER_SIGN, hard=0.8) -> list:
    out = []
    for sign in W.WORD_SIGNS:
        for _ in range(per_sign):
            tm = W.clip_template(recording(S.performance(sign.sign_id, S.Style.random(rng, hard))))
            if tm is None:
                continue
            tm.place_y = W.PLACE_Y.get(sign.place)      # where on the body, not where in this picture
            tm.source = "trained"
            out.append((sign.sign_id, tm))
    return out


def best_scores(rec, frames, ids) -> dict:
    """Each sign's best score while ``frames`` play."""
    rec.reset()
    best = dict.fromkeys(ids, 0.0)
    for k, h in enumerate(frames):
        rec.update(h.raw, h.features, "Right", t=100 + k / S.FPS, frame_h=S.FH, pixels=h.pixels)
        if k % 3 == 0 or k == len(frames) - 1:
            for sid, v in rec.scores(ids).items():
                if v > best[sid]:
                    best[sid] = v
    return best


def calibrate(rec, rng, check=CHECK, hard=1.0) -> tuple[dict, dict]:
    ids = [s.sign_id for s in W.WORD_SIGNS]
    rows = []                                           # (signed, {sign: best score})
    for sign in W.WORD_SIGNS:
        for _ in range(check):
            rows.append((sign.sign_id, best_scores(rec, S.performance(sign.sign_id,
                                                                     S.Style.random(rng, hard)), ids)))
    th, recall = {}, {}
    for sid in ids:
        neg = np.array([b[sid] for who, b in rows if who != sid])
        pos = np.array([b[sid] for who, b in rows if who == sid])
        t = float(np.clip(np.quantile(neg, 1 - FALSE_RATE) + 0.02, TH_MIN, TH_MAX))
        th[sid], recall[sid] = t, float(np.mean(pos >= t))
    return th, recall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-sign", type=int, default=PER_SIGN)
    ap.add_argument("--check", type=int, default=CHECK)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(W.TRAINED_PATH))
    args = ap.parse_args()
    # the simulated frames are already in the signer's view: no mirroring while measuring them
    config.FLIP_CAMERA, config.REVERSE_STROKES = True, False
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    made = make_templates(rng, args.per_sign)
    print(f"{len(made)} templates from simulated signers ({time.time() - t0:.0f}s)")
    config.WORD_TRAINED = False                     # calibrate with exactly the new templates
    rec = W.WordSignRecognizer({})
    for sid, tm in made:
        rec.templates[sid].append(tm)
    th, recall = calibrate(rec, np.random.default_rng(args.seed + 1), args.check)
    np.savez_compressed(
        args.out,
        ids=np.array([sid for sid, _ in made]), desc=np.stack([tm.desc for _, tm in made]),
        path=np.stack([tm.path for _, tm in made]), dur=np.array([tm.duration for _, tm in made]),
        place=np.array([np.nan if tm.place_y is None else tm.place_y for _, tm in made]),
        th_ids=np.array(list(th)), th=np.array(list(th.values())))
    print(f"saved {args.out} ({time.time() - t0:.0f}s)")
    print(f"mean threshold {np.mean(list(th.values())):.2f}, recall at it {np.mean(list(recall.values())):.0%}")
    for sid in sorted(th, key=lambda s: recall[s])[:10]:
        print(f"  {sid:12s} needs {th[sid]:.2f}  caught {recall[sid]:.0%}")


if __name__ == "__main__":
    main()
