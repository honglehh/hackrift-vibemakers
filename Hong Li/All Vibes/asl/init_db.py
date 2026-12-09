"""Create and seed asl_game.db.

Usage:
    python asl/init_db.py           # create if missing (keeps existing data)
    python asl/init_db.py --reset   # recreate signs/prompts (your recordings are kept)

Signs are the 26 letters plus 50 everyday word signs (asl/wordsigns.py). A
word prompt is stored with its fingerspelling; prompts.sign_id links it to its
word sign, so the game can ask for the spelling, the sign, or both.
An older database (letters only) is upgraded in place, keeping your recordings
and any reference hands you set in developer mode.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import argparse
import json

import config
from asl import db
from asl.handmodel import DYNAMIC_LETTERS, canonical_features
from asl.wordsigns import WORD_SIGNS, handshape_features, spelling

SCHEMA = """
CREATE TABLE IF NOT EXISTS signs (
    sign_id             TEXT PRIMARY KEY CHECK (length(sign_id) >= 1 AND sign_id NOT GLOB '*[^A-Z-]*'),
    kind                TEXT NOT NULL DEFAULT 'letter' CHECK (kind IN ('letter', 'word')),
    motion_type         TEXT NOT NULL CHECK (motion_type IN ('static', 'dynamic', 'sign')),
    min_confidence      REAL NOT NULL CHECK (min_confidence BETWEEN 0 AND 1),
    canonical_landmarks TEXT NOT NULL,          -- JSON array of 63 floats (start handshape for words)
    coaching_tip        TEXT NOT NULL,          -- how to make it
    word                TEXT,                   -- word signs: what is shown ("THANK YOU")
    place               TEXT,                   -- word signs: forehead / face / chin / chest / space
    two_handed          INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS prompts (
    prompt_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_text TEXT NOT NULL UNIQUE,
    prompt_type TEXT NOT NULL CHECK (prompt_type IN ('alphabet', 'word')),
    difficulty  INTEGER NOT NULL CHECK (difficulty BETWEEN 1 AND 3),
    sign_id     TEXT REFERENCES signs(sign_id)  -- the word's own ASL sign, if it has one
);
CREATE TABLE IF NOT EXISTS prompt_sequence (
    prompt_id  INTEGER NOT NULL REFERENCES prompts(prompt_id) ON DELETE CASCADE,
    step_index INTEGER NOT NULL,
    sign_id    TEXT NOT NULL REFERENCES signs(sign_id),
    PRIMARY KEY (prompt_id, step_index)
);
CREATE INDEX IF NOT EXISTS idx_prompts_filter ON prompts(prompt_type, difficulty);
""" + db.SAMPLES_SCHEMA + db.CLIPS_SCHEMA  # your own recordings; never dropped by --reset

COACHING_TIPS = {
    "A": "Make a fist with the thumb resting straight up against the SIDE of your index finger.",
    "B": "Fingers straight up and pressed together; fold the thumb across your palm.",
    "C": "Curve all fingers and thumb into a C shape, like holding a cup. Turn the hand sideways.",
    "D": "Index finger points straight up; the other fingertips curl to touch your thumb tip.",
    "E": "Curl fingertips down to rest on the thumb, which is tucked across under them.",
    "F": "Touch index tip to thumb tip (a circle); keep the other three fingers up and spread.",
    "G": "Point index sideways with the thumb parallel above it, palm facing you; other fingers curled.",
    "H": "Index and middle fingers together, pointing sideways; palm faces you.",
    "I": "Make a fist and raise only your pinky. Thumb rests across the front of the fingers.",
    "J": "Make an I, then draw a J in the air with your pinky: down, then hook toward your body.",
    "K": "Index and middle up in a V; press the thumb tip between them at the middle finger's base.",
    "L": "Index straight up and thumb straight out to the side: an L shape.",
    "M": "Fold index, middle and ring fingers over the thumb; the thumb tip peeks out by the pinky.",
    "N": "Fold index and middle fingers over the thumb; the thumb tip peeks out between middle and ring.",
    "O": "Curve all fingertips to meet the thumb tip, forming a round O.",
    "P": "Make a K, then tip the whole hand forward so the middle finger points down.",
    "Q": "Make a G, then point it down: index and thumb aim at the floor.",
    "R": "Cross your middle finger over your index finger; others curled with the thumb.",
    "S": "Make a fist with the thumb wrapped across the FRONT of your fingers.",
    "T": "Make a fist with the thumb tucked up between the index and middle fingers.",
    "U": "Index and middle fingers straight up and pressed together; palm faces out.",
    "V": "Index and middle fingers up and spread apart in a V; palm faces out.",
    "W": "Index, middle and ring fingers up and spread; thumb holds the pinky down.",
    "X": "Raise the index finger and bend it into a hook; other fingers in a fist.",
    "Y": "Thumb and pinky stretched out wide; middle three fingers curled down.",
    "Z": "Point with your index finger and draw a Z in the air: right, diagonal down-left, right.",
}

HARD_LETTERS = set("EMNSTAPQ")  # easily confused shapes get a stricter floor

ALPHABET_DIFFICULTY = {
    **{c: 1 for c in "ABCDILOVWY"},
    **{c: 2 for c in "FGHKRUX"},
    **{c: 3 for c in "EMNSTPQJZ"},
}

WORDS = {
    1: ["CAT", "DOG", "SUN", "HAT", "BOY", "CUP", "BIG", "LOW"],
    2: ["BOOK", "FISH", "LOVE", "HELLO", "WATER", "HOUSE", "GREEN", "FRIEND"],
    3: ["SCHOOL", "PLANET", "JUMP", "ZEBRA", "QUIET", "MONSTER", "KNIGHT", "PUZZLE"],
}


def _word_difficulty(word: str) -> int:
    n = len(spelling(word))
    return 1 if n <= 3 else 2 if n <= 5 else 3


def _upgrade(conn) -> None:
    """Letters-only database -> current schema. Keeps your reference hands."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(signs)")}
    pcols = {r[1] for r in conn.execute("PRAGMA table_info(prompts)")}
    if not cols or ("kind" in cols and "sign_id" in pcols):
        return
    refs = conn.execute("SELECT sign_id, canonical_landmarks FROM signs").fetchall()
    conn.executescript("DROP TABLE IF EXISTS prompt_sequence; DROP TABLE IF EXISTS prompts;"
                       " DROP TABLE IF EXISTS signs;")
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO signs (sign_id, motion_type, min_confidence, canonical_landmarks, coaching_tip)"
        " VALUES (?, 'static', 0.7, ?, '')", [(r[0], r[1]) for r in refs])


def is_current(conn) -> bool:
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(prompts)")}
        n = conn.execute("SELECT COUNT(*) FROM signs WHERE kind = 'word'").fetchone()[0]
    except Exception:  # noqa: BLE001 - old or missing tables
        return False
    return "sign_id" in cols and n >= len(WORD_SIGNS)


def create(reset: bool = False, quiet: bool = False) -> None:
    conn = db.connect()
    conn.execute("PRAGMA foreign_keys = OFF")          # while tables are rebuilt
    with conn:
        if not reset:
            _upgrade(conn)
        if reset:
            conn.executescript(
                "DROP TABLE IF EXISTS prompt_sequence; DROP TABLE IF EXISTS prompts;"
                " DROP TABLE IF EXISTS signs;")
        conn.executescript(SCHEMA)

        for letter in (chr(c) for c in range(ord("A"), ord("Z") + 1)):
            motion = "dynamic" if letter in DYNAMIC_LETTERS else "static"
            min_conf = 0.90 if letter in HARD_LETTERS else config.CONFIDENCE_THRESHOLD
            canon = [round(float(v), 5) for v in canonical_features(letter)]
            conn.execute(
                "INSERT INTO signs (sign_id, motion_type, min_confidence, canonical_landmarks, coaching_tip)"
                " VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(sign_id) DO UPDATE SET motion_type=excluded.motion_type,"
                " min_confidence=excluded.min_confidence,"
                " coaching_tip=excluded.coaching_tip",  # keeps references you set in dev mode
                (letter, motion, min_conf, json.dumps(canon), COACHING_TIPS[letter]))

        for ws in WORD_SIGNS:
            canon = [round(float(v), 5) for v in handshape_features(*ws.start)]
            conn.execute(
                "INSERT INTO signs (sign_id, kind, motion_type, min_confidence, canonical_landmarks,"
                " coaching_tip, word, place, two_handed) VALUES (?, 'word', 'sign', ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(sign_id) DO UPDATE SET kind='word', motion_type='sign',"
                " coaching_tip=excluded.coaching_tip, word=excluded.word, place=excluded.place,"
                " two_handed=excluded.two_handed",
                (ws.sign_id, config.CONFIDENCE_THRESHOLD, json.dumps(canon), ws.how, ws.word,
                 ws.place, int(ws.two_handed)))

        prompts = [(c, "alphabet", d) for c, d in ALPHABET_DIFFICULTY.items()]
        prompts += [(w, "word", d) for d, words in WORDS.items() for w in words]
        seen = {t for t, _, _ in prompts}
        prompts += [(ws.word, "word", _word_difficulty(ws.word)) for ws in WORD_SIGNS
                    if ws.word not in seen]
        sign_of = {ws.word: ws.sign_id for ws in WORD_SIGNS}
        for text, ptype, diff in prompts:
            cur = conn.execute(
                "INSERT OR IGNORE INTO prompts (prompt_text, prompt_type, difficulty) VALUES (?, ?, ?)",
                (text, ptype, diff))
            if ptype == "word":
                conn.execute("UPDATE prompts SET sign_id = ? WHERE prompt_text = ?",
                             (sign_of.get(text), text))
            if cur.rowcount == 0:
                continue
            pid = cur.lastrowid
            conn.executemany(
                "INSERT INTO prompt_sequence (prompt_id, step_index, sign_id) VALUES (?, ?, ?)",
                [(pid, i, ch) for i, ch in enumerate(spelling(text))])

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("signs", "prompts", "prompt_sequence")}
    by_type = dict(conn.execute("SELECT prompt_type, COUNT(*) FROM prompts GROUP BY prompt_type").fetchall())
    conn.execute("PRAGMA foreign_keys = ON")
    conn.close()
    if quiet:
        return
    print(f"Database ready at {config.DB_PATH}: {counts} prompts by type: {by_type}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables")
    create(ap.parse_args().reset)
