"""Create and seed asl_game.db.

Usage:
    python init_db.py           # create if missing (keeps existing data)
    python init_db.py --reset   # recreate signs/prompts (your recorded samples are kept)
"""
from __future__ import annotations

import argparse
import json

import config
from asl import db
from asl.handmodel import DYNAMIC_LETTERS, canonical_features

SCHEMA = """
CREATE TABLE IF NOT EXISTS signs (
    sign_id             TEXT PRIMARY KEY CHECK (length(sign_id) = 1 AND sign_id BETWEEN 'A' AND 'Z'),
    motion_type         TEXT NOT NULL CHECK (motion_type IN ('static', 'dynamic')),
    min_confidence      REAL NOT NULL CHECK (min_confidence BETWEEN 0 AND 1),
    canonical_landmarks TEXT NOT NULL,          -- JSON array of 63 floats
    coaching_tip        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompts (
    prompt_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_text TEXT NOT NULL UNIQUE,
    prompt_type TEXT NOT NULL CHECK (prompt_type IN ('alphabet', 'word')),
    difficulty  INTEGER NOT NULL CHECK (difficulty BETWEEN 1 AND 3)
);
CREATE TABLE IF NOT EXISTS prompt_sequence (
    prompt_id  INTEGER NOT NULL REFERENCES prompts(prompt_id) ON DELETE CASCADE,
    step_index INTEGER NOT NULL,
    sign_id    TEXT NOT NULL REFERENCES signs(sign_id),
    PRIMARY KEY (prompt_id, step_index)
);
CREATE INDEX IF NOT EXISTS idx_prompts_filter ON prompts(prompt_type, difficulty);
""" + db.SAMPLES_SCHEMA  # your own recordings; never dropped by --reset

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


def create(reset: bool = False) -> None:
    conn = db.connect()
    with conn:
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
                " coaching_tip=excluded.coaching_tip",  # keeps references you set in dev mode
                (letter, motion, min_conf, json.dumps(canon), COACHING_TIPS[letter]))

        prompts = [(c, "alphabet", d) for c, d in ALPHABET_DIFFICULTY.items()]
        prompts += [(w, "word", d) for d, words in WORDS.items() for w in words]
        for text, ptype, diff in prompts:
            cur = conn.execute(
                "INSERT OR IGNORE INTO prompts (prompt_text, prompt_type, difficulty) VALUES (?, ?, ?)",
                (text, ptype, diff))
            if cur.rowcount == 0:
                continue
            pid = cur.lastrowid
            conn.executemany(
                "INSERT INTO prompt_sequence (prompt_id, step_index, sign_id) VALUES (?, ?, ?)",
                [(pid, i, ch) for i, ch in enumerate(text)])

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("signs", "prompts", "prompt_sequence")}
    by_type = dict(conn.execute("SELECT prompt_type, COUNT(*) FROM prompts GROUP BY prompt_type").fetchall())
    conn.close()
    print(f"Database ready at {config.DB_PATH}: {counts} prompts by type: {by_type}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables")
    create(ap.parse_args().reset)
