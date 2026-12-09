"""Export everything the website needs from the Python side into JSON files in web/data/.

    python tools/export_web_data.py            # data only
    python tools/export_web_data.py --golden   # + web/tests/golden.json (reference outputs)

What it writes:
  classifier.json   the letter model (StandardScaler + MLP weights), classes, thresholds
  signs.json        every letter + word sign: motion type, reference hand, tip, place...
  prompts.json      every prompt and its letter / sign sequence
  wordsigns.json    the 50 word signs: shapes, paths, motion plans, contact points, the built-in and
                    trained templates (+ per-sign thresholds) and the recogniser constants
  config.json       recognition / gameplay constants (config.py) the browser shares

The browser runs the same maths on these (web/js/core/*.js). --golden plays simulated signers
(asl/signsim.py) through the Python recognisers and saves what they output, so web/tests/ can check
the JavaScript port gives the same answers.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import json
import math

import joblib
import numpy as np

import config
from asl import db, signguide as G, wordsigns as W

OUT = config.ROOT / "web" / "data"


def _r(v, n=5):
    """Round floats (and nested lists / arrays) so the JSON stays small."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if math.isnan(f) else round(f, n)
    if isinstance(v, np.integer):
        return int(v)
    return v


def classifier_json(path=config.CLASSIFIER_PATH) -> dict:
    bundle = joblib.load(path)
    model = bundle["model"]
    scaler, mlp = model.steps[0][1], model.steps[-1][1]
    return {"classes": [str(c) for c in mlp.classes_], "mean": _r(scaler.mean_, 6), "scale": _r(scaler.scale_, 6),
            "weights": [_r(w, 6) for w in mlp.coefs_], "biases": [_r(b, 6) for b in mlp.intercepts_],
            "activation": mlp.activation, "out": mlp.out_activation_}


def signs_json(conn) -> list:
    out = []
    for s in db.load_signs(conn).values():
        out.append({"id": s.sign_id, "motion": s.motion_type, "min_conf": s.min_confidence,
                    "ref": _r(s.canonical_landmarks), "tip": s.coaching_tip, "kind": s.kind,
                    "word": s.word, "place": s.place, "two": bool(s.two_handed)})
    return out


def prompts_json(conn) -> list:
    rows = conn.execute("SELECT prompt_id, prompt_text, prompt_type, difficulty, sign_id FROM prompts "
                        "ORDER BY prompt_id").fetchall()
    out = []
    for r in rows:
        seq = [x["sign_id"] for x in conn.execute(
            "SELECT sign_id FROM prompt_sequence WHERE prompt_id = ? ORDER BY step_index", (r["prompt_id"],))]
        out.append({"id": r["prompt_id"], "text": r["prompt_text"], "type": r["prompt_type"],
                    "difficulty": r["difficulty"], "sign": r["sign_id"], "seq": seq})
    return out


def _template(tm: W.Template) -> dict:
    return {"desc": _r(tm.desc, 4), "path": _r(tm.path, 4), "dur": _r(tm.duration, 4),
            "place": None if tm.place_y is None else _r(tm.place_y, 4), "source": tm.source}


def wordsigns_json() -> dict:
    signs = []
    for s in W.WORD_SIGNS:
        m = G.plan_motion(s)
        signs.append({
            "id": s.sign_id, "word": s.word, "start": list(s.start), "end": list(s.end) if s.end else None,
            "path": _r(s.path), "place": s.place, "two": s.two_handed, "how": s.how, "difficulty": s.difficulty,
            "ref_start": _r(W.handshape_features(*s.start)),
            "ref_end": _r(W.handshape_features(*s.end)) if s.end else None,
            "motion": {"kind": m.kind, "need": _r(m.need), "turn": _r(m.turn), "hint": m.hint,
                       "direction": None if m.direction is None else _r(m.direction),
                       "axis": None if m.axis is None else _r(m.axis)},
            "contact": G.contact_point(s.sign_id),
            "template": _template(W.builtin_template(s)),
        })
    tr = W.trained()
    return {
        "signs": signs,
        "trained": {sid: [_template(t) for t in tms] for sid, tms in tr["templates"].items()},
        "thresholds": {k: _r(v, 4) for k, v in tr["thresholds"].items()},
        "places": {k: {**v, "v": list(v["v"]), "aim": list(v["aim"])} for k, v in G.PLACES.items()},
        "consts": {"K": W.K, "PLACE_Y": W.PLACE_Y, "WINDOWS": list(W.WINDOWS), "SHAPE_SCALE": W.SHAPE_SCALE,
                   "MATCH_THRESHOLD": W.MATCH_THRESHOLD, "BOTH_BONUS": W.BOTH_BONUS, "WARP_BAND": W.WARP_BAND,
                   "DESC_W": _r(W.DESC_W)},
    }


def config_json() -> dict:
    keys = ["CONFIDENCE_THRESHOLD", "MARGIN_THRESHOLD", "SMOOTHING_FRAMES", "NONE_LABEL",
            "DYNAMIC_ARM_SECONDS", "DYNAMIC_ARM_STILLNESS", "DYNAMIC_GRACE_SECONDS",
            "DYNAMIC_MAX_STROKE_SECONDS", "DYNAMIC_MIN_FRAMES", "DYNAMIC_MIN_PATH", "DYNAMIC_MATCH_THRESHOLD",
            "HOLD_SECONDS", "COOLDOWN_SECONDS", "STRUGGLE_SECONDS", "POINTS_PER_LETTER", "WORD_BONUS_PER_LETTER",
            "DEV_SAMPLES_PER_LETTER", "DEV_SAMPLES_NONE"]
    return {k: getattr(config, k) for k in keys}


def friend_json() -> dict:
    """The Digital Friend: its script, each sign's hand layout (precomputed hand poses), body points, timing."""
    from friend import avatar as av, script as sc, signing as sg
    from friend.chat import spell_words
    lay = {}
    for word, ws in sg.SIGN_WORDS.items():
        L = sg.sign_layout(ws)
        base = None
        if L["base"] is not None:
            bf, anchor, carried = L["base"]
            base = {"f": _r(bf, 5), "anchor": _r(anchor, 3), "carried": bool(carried)}
        lay[word] = {"id": ws.sign_id, "difficulty": ws.difficulty, "place": ws.place,
                     "start": _r(L["start"], 5), "end": _r(L["end"], 5),
                     "twist": None if L["twist"] is None else _r(L["twist"], 5), "path": _r(L["path"], 4),
                     "two": bool(L["two"]), "base": base, "spot": _r(L["spot"], 3), "contact": int(L["contact"]),
                     "travel": _r(sg._sign_travel(ws), 4)}
    nodes = {nid: {"say": n.say, "intro": n.intro, "tokens": [[t.text, t.gloss] for t in n.tokens],
                   "replies": [{"word": r.word, "say": r.say, "next": r.next} for r in n.replies]}
             for nid, n in sc.NODES.items()}
    consts = {k: getattr(sg, k) for k in ("PALM", "MOTION", "CARD_W", "CARD_H", "UPPER_ARM", "FOREARM_LEN", "TEMPO",
              "LETTER_SECONDS", "LETTER_MORPH", "SIGN_LEAD", "SIGN_TAIL", "RAISE", "MOVE", "LOWER", "LOOP_REST",
              "ARM_W", "ARM_ELBOW_W", "UPPER_ARM_W", "WRIST_MIN", "WRIST_MAX", "HAND_PULL", "ELBOW_IN",
              "ELBOW_OUT_RAISED", "TRAIL_POINTS", "TRAIL_STEP", "TWIST_STEPS")}
    consts.update(HANG=list(sg.HANG), FIGURE=sg.FIGURE, FIGURE_SCALE=av.FIGURE_SCALE)
    return {"consts": consts, "body": {k: _r(v, 3) for k, v in sg.BODY.items()},
            "place_xy": {k: _r(v, 3) for k, v in sg.PLACE_XY.items()}, "push": sg.PUSH,
            "rest": _r(sg._rest_features(), 5), "layouts": lay,
            "script": {"nodes": nodes, "starters": list(sc.STARTERS),
                       "typed": [[list(keys), say, nxt] for keys, say, nxt in sc.TYPED],
                       "praise": list(sc.PRAISE), "retry": list(sc.RETRY), "bridges": list(sc.BRIDGES),
                       "gloss": sc.GLOSS, "phrase_gloss": [[list(k), v] for k, v in sc.PHRASE_GLOSS.items()],
                       "unsigned": sorted(sc.UNSIGNED), "max_signs": sc.MAX_SIGNS, "max_choices": sc.MAX_CHOICES},
            "spell_words": spell_words()}


def friend_golden() -> dict:
    """Animation frames and arm poses for one phrase (spelled + signed + two-handed + base)."""
    from friend import signing as sg
    from friend.chat import Turn, Option
    conn = db.connect()
    signs = db.load_signs(conn)
    conn.close()
    turn = Turn(say="x", prompt=("HOW", "YOU", "HELP", "GOOD"), options=(Option("CAT", "spell"),))
    turn2 = Turn(say="y", mode="spell", word="CAT")
    out = []
    for name, tn in (("phrase", turn), ("spell", turn2)):
        total = sg.animation_length(tn)
        frames = []
        for t in np.linspace(0, total + sg.LOOP_REST - 0.01, 60):
            f = sg.animate(tn, float(t), signs)
            o = f.other
            S, E, Wr = sg.arm_pose((sg.CARD_W / 2 + f.anchor[0], f.anchor[1]), 1.0, sg.hand_direction(f.features))
            frames.append({"t": _r(float(t), 4), "f": _r(f.features, 4), "off": _r(f.offset, 4), "anchor": _r(f.anchor, 3),
                           "letter": f.letter, "step": f.step, "item": f.item, "place": f.place, "two": f.two_handed,
                           "other": [_r(o[0], 4), _r(o[1], 4), _r(o[2], 3)], "moving": f.moving,
                           "trail": _r(f.trail, 3), "near": _r(f.near, 4), "total": _r(f.total, 4),
                           "arm": [_r(S, 3), _r(E, 3), _r(Wr, 3)]})
        out.append({"name": name, "phrase": tn.phrase(), "frames": frames})
    return {"turns": out}


# ---- golden reference outputs --------------------------------------------------------------------
def golden() -> dict:
    """Simulated signers through the Python recognisers: what the JS port must reproduce."""
    from asl import signsim as S
    from asl.classifier import SignClassifier
    from asl.coach import advice
    from asl.dynamic import DynamicRecognizer

    out = {"fps": S.FPS, "face": {"nose": _r(S.FACE.nose), "height": S.FACE.height}, "signs": []}
    rng = np.random.default_rng(11)
    ids = ["HELLO", "THANK-YOU", "PLEASE", "YES", "NO", "MILK", "WHERE", "YOU", "LOVE", "GOOD", "AGAIN", "FATHER"]
    for sid in ids:
        st = S.Style.random(rng, 0.6)
        frames = S.performance(sid, st)
        rec = W.WordSignRecognizer({})
        guide = G.SignGuide(sid)
        g_states, r_scores = [], []
        for k, h in enumerate(frames):
            t = 100 + k / S.FPS
            rec.update(h.raw, h.features, "Right", t=t, frame_h=S.FH, pixels=h.pixels)
            gs = guide.update(h, S.FACE, t, mirror=False)
            g_states.append([gs.stage, _r(gs.progress, 4)])
            if k % 5 == 4:
                sc = rec.scores([sid, "HELLO", "YES", "GOOD"])
                r_scores.append([k, {s: _r(v, 4) for s, v in sc.items()}])
        out["signs"].append({
            "id": sid,
            "frames": [{"raw": _r(h.raw, 5), "px": _r(h.pixels, 3)} for h in frames],
            "features0": _r(frames[0].features, 5), "desc0": _r(W.descriptor(frames[0].features), 5),
            "guide": g_states, "scores": r_scores,
            "free": S.free_result(frames),
        })
    # classifier on the letters' reference hands (+ a little noise)
    conn = db.connect()
    signs = db.load_signs(conn)
    conn.close()
    clf = SignClassifier()
    letters = []
    for sid in "ABCDEFGHIKLMNOPQRSTUVWXY":
        f = np.asarray(signs[sid].canonical_landmarks, float)
        f = f + rng.normal(0, 0.01, f.shape)
        probs = clf.probabilities(f)
        letters.append({"id": sid, "f": _r(f, 6), "probs": _r(probs, 6)})
        clf.reset()
    out["classifier"] = letters
    # coach advice for a few wrong hands
    out["coach"] = [{"live": _r(signs[a].canonical_landmarks), "ref": _r(signs[b].canonical_landmarks), "target": b,
                     "advice": advice(signs[a].canonical_landmarks, signs[b].canonical_landmarks, b)}
                    for a, b in (("A", "S"), ("B", "C"), ("V", "U"), ("L", "D"), ("Y", "I"), ("O", "C"))]
    # J and Z drawn in the air: a pinky-up / index-up hand moved along each letter (signer's view)
    dyn = []
    for letter, shape_id, pts in (("Z", "D", [(0, 0), (1, 0), (0, 1), (1, 1)]),
                                  ("J", "I", [(0, 0), (0, 0.8), (-0.25, 1.05), (-0.5, 0.8)])):
        base = np.asarray(signs[shape_id].canonical_landmarks, float).reshape(21, 3) * 0.12
        path = W._resample_path(pts, 40) * 0.25
        rec = DynamicRecognizer()
        seq, sc = [], []
        for k in range(55):
            p = path[max(0, min(len(path) - 1, k - 12))]
            raw = base.copy()
            raw[:, 0] += 0.6 + p[0]                  # REVERSE_STROKES on: the picture shows the signer's view
            raw[:, 1] += 0.3 + p[1]
            t = 50 + k / 30
            from asl.features import normalize_landmarks
            feats = normalize_landmarks(raw, "Right")
            rec.update(raw, feats, "Right", t=t)
            seq.append(_r(raw, 5))
            sc.append(_r(rec.scores()[letter], 4))
        dyn.append({"letter": letter, "frames": seq, "scores": sc, "reverse": config.REVERSE_STROKES,
                    "flip": config.FLIP_CAMERA})
    out["dynamic"] = dyn
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", action="store_true", help="also write web/tests/golden.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    conn = db.connect()
    files = {"classifier.json": classifier_json(), "signs.json": signs_json(conn), "prompts.json": prompts_json(conn),
             "wordsigns.json": wordsigns_json(), "config.json": config_json(), "friend.json": friend_json()}
    conn.close()
    for name, data in files.items():
        (OUT / name).write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote web/data/{name}  ({(OUT / name).stat().st_size // 1024} KB)")
    if args.golden:
        p = config.ROOT / "web" / "tests" / "golden.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(golden(), separators=(",", ":")))
        print(f"wrote web/tests/golden.json  ({p.stat().st_size // 1024} KB)")
        p = config.ROOT / "web" / "tests" / "friend_golden.json"
        p.write_text(json.dumps(friend_golden(), separators=(",", ":")))
        print(f"wrote web/tests/friend_golden.json  ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
