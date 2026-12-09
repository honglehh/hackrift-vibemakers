"""SQLite access layer. All prompts come from the database at runtime."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import config


@dataclass
class Sign:
    sign_id: str
    motion_type: str            # static | dynamic (J, Z) | sign (a word sign)
    min_confidence: float
    canonical_landmarks: list   # for a word sign: its starting handshape
    coaching_tip: str           # how to make it
    kind: str = "letter"        # letter | word
    word: str | None = None     # word signs: display text ("THANK YOU")
    place: str | None = None
    two_handed: bool = False

    @property
    def label(self) -> str:
        return self.word or self.sign_id


@dataclass
class Prompt:
    prompt_id: int
    prompt_text: str
    prompt_type: str
    difficulty: int
    sequence: list
    style: str = "spell"        # spell | sign | both (how a word is played)
    alt_sign: str | None = None  # "both": making this sign finishes the word at once


def word_sequence(letters: list, sign_id, style: str) -> list:
    """Steps for a word: its fingerspelling, or (style "sign") its word sign.
    With "both" the steps are the letters, and alt_sign() is a shortcut."""
    if sign_id and style == "sign":
        return [sign_id]
    return list(letters)


def alt_sign(sign_id, style: str):
    """Style "both": spell the word OR make its sign - the sign finishes it at once."""
    return sign_id if (sign_id and style == "both") else None


def connect(path=config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_signs(conn) -> dict[str, Sign]:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(signs)")}
    extra = ", kind, word, place, two_handed" if "kind" in cols else ""
    rows = conn.execute(
        "SELECT sign_id, motion_type, min_confidence, canonical_landmarks, coaching_tip"
        + extra + " FROM signs").fetchall()
    out = {}
    for r in rows:
        s = Sign(r["sign_id"], r["motion_type"], r["min_confidence"],
                 json.loads(r["canonical_landmarks"]), r["coaching_tip"])
        if extra:
            s.kind, s.word, s.place, s.two_handed = r["kind"], r["word"], r["place"], bool(r["two_handed"])
        out[s.sign_id] = s
    return out


def random_prompt(conn, difficulty: int | None = None, prompt_type: str | None = None,
                  exclude_id: int | None = None, style: str = "spell", only=None) -> Prompt:
    """A random prompt. ``style`` says how words are played: "spell" (any word,
    fingerspelled), "sign" or "both" (only words that have an ASL sign).
    ``only``: the words you picked to practise (prompt texts); None or empty = any."""
    only = sorted(set(only or ()))
    if only:
        rows = playable_words(conn, style, only)
        if not rows:
            return random_prompt(conn, difficulty, prompt_type, exclude_id, style)
        if exclude_id is not None and len(rows) > 1:
            rows = [r for r in rows if r["prompt_id"] != exclude_id]
        import random
        return _prompt_from_row(conn, random.choice(rows), style)
    where, params = [], []
    if style in ("sign", "both") and prompt_type == "word":
        where.append("sign_id IS NOT NULL")
    if difficulty:
        where.append("difficulty = ?")
        params.append(difficulty)
    if prompt_type:
        where.append("prompt_type = ?")
        params.append(prompt_type)
    if exclude_id is not None:
        where.append("prompt_id != ?")
        params.append(exclude_id)
    sql = "SELECT prompt_id, prompt_text, prompt_type, difficulty, sign_id FROM prompts"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY RANDOM() LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    if row is None and (difficulty or prompt_type or exclude_id is not None):
        return random_prompt(conn, style=style)  # filters too narrow: fall back to anything
    if row is None:
        raise RuntimeError("No prompts in database. Run: python asl/init_db.py")
    if row["prompt_type"] == "word" and style in ("sign", "both") and not row["sign_id"] \
            and prompt_type is None:
        # mixed mode: a word without a sign can't be signed - pick one that can
        return random_prompt(conn, difficulty, "word", exclude_id, style)
    return _prompt_from_row(conn, row, style)


def all_words(conn) -> list:
    """Every word prompt, easiest first: rows with prompt_id, prompt_text, difficulty, sign_id."""
    return conn.execute("SELECT prompt_id, prompt_text, prompt_type, difficulty, sign_id FROM prompts "
                        "WHERE prompt_type = 'word' ORDER BY difficulty, prompt_text").fetchall()


def playable_words(conn, style: str, only=None) -> list:
    """Word rows you can play in ``style`` ("sign" / "both" need the word's own sign),
    limited to the texts in ``only`` when given."""
    keep = set(only) if only else None
    return [r for r in all_words(conn)
            if (keep is None or r["prompt_text"] in keep)
            and (style == "spell" or r["sign_id"])]


def _prompt_from_row(conn, row, style: str) -> Prompt:
    seq = [r["sign_id"] for r in conn.execute(
        "SELECT sign_id FROM prompt_sequence WHERE prompt_id = ? ORDER BY step_index",
        (row["prompt_id"],))]
    if row["prompt_type"] == "word":
        alt = alt_sign(row["sign_id"], style)
        seq = word_sequence(seq, row["sign_id"], style)
    else:
        alt = None
    return Prompt(row["prompt_id"], row["prompt_text"], row["prompt_type"],
                  row["difficulty"], seq, style, alt)


# ---- Developer calibration samples (your own recordings) ----------------------
SAMPLES_SCHEMA = """
CREATE TABLE IF NOT EXISTS calibration_samples (
    sample_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    sign_id    TEXT NOT NULL CHECK (sign_id = 'NONE' OR (length(sign_id) = 1 AND sign_id BETWEEN 'A' AND 'Z')),
    features   TEXT NOT NULL,                      -- JSON array of 63 normalised floats
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_samples_sign ON calibration_samples(sign_id);
"""


# Word-sign recordings: short clips of hand frames (see asl/wordsigns.py).
CLIPS_SCHEMA = """
CREATE TABLE IF NOT EXISTS sign_clips (
    clip_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    sign_id    TEXT NOT NULL,
    frames     TEXT NOT NULL,                      -- JSON list of {t, f, x, y, s, cy}
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_clips_sign ON sign_clips(sign_id);
"""


def add_clip(conn, sign_id: str, frames: list) -> int:
    conn.executescript(CLIPS_SCHEMA)
    rows = [{"t": round(float(f["t"]), 4), "f": [round(float(v), 4) for v in f["f"]],
             "x": round(float(f["x"]), 5), "y": round(float(f["y"]), 5),
             "s": round(float(f["s"]), 5), "cy": round(float(f.get("cy", 0.5)), 4)}
            for f in frames if f.get("f") is not None]
    with conn:
        conn.execute("INSERT INTO sign_clips (sign_id, frames) VALUES (?, ?)",
                     (sign_id, json.dumps(rows)))
    return len(rows)


def load_clips(conn) -> dict:
    """sign_id -> list of recordings (each a list of frame dicts)."""
    conn.executescript(CLIPS_SCHEMA)
    out: dict = {}
    for sid, js in conn.execute("SELECT sign_id, frames FROM sign_clips ORDER BY clip_id"):
        out.setdefault(sid, []).append(json.loads(js))
    return out


def delete_clips(conn, sign_id: str) -> int:
    conn.executescript(CLIPS_SCHEMA)
    with conn:
        return conn.execute("DELETE FROM sign_clips WHERE sign_id = ?", (sign_id,)).rowcount


def clip_counts(conn) -> dict:
    conn.executescript(CLIPS_SCHEMA)
    return dict(conn.execute("SELECT sign_id, COUNT(*) FROM sign_clips GROUP BY sign_id").fetchall())


def ensure_samples_table(conn) -> None:
    conn.executescript(SAMPLES_SCHEMA)


def add_samples(conn, sign_id: str, features_list) -> int:
    ensure_samples_table(conn)
    rows = [(sign_id, json.dumps([round(float(v), 5) for v in f])) for f in features_list]
    with conn:
        conn.executemany("INSERT INTO calibration_samples (sign_id, features) VALUES (?, ?)", rows)
    return len(rows)


def delete_samples(conn, sign_id: str) -> int:
    ensure_samples_table(conn)
    with conn:
        return conn.execute("DELETE FROM calibration_samples WHERE sign_id = ?", (sign_id,)).rowcount


def sample_counts(conn) -> dict[str, int]:
    ensure_samples_table(conn)
    return dict(conn.execute(
        "SELECT sign_id, COUNT(*) FROM calibration_samples GROUP BY sign_id").fetchall())


def load_samples(conn, sign_id: str | None = None):
    """-> (list of 63-float lists, list of labels)."""
    ensure_samples_table(conn)
    sql, params = "SELECT sign_id, features FROM calibration_samples", ()
    if sign_id:
        sql, params = sql + " WHERE sign_id = ?", (sign_id,)
    rows = conn.execute(sql + " ORDER BY sample_id", params).fetchall()
    return [json.loads(r["features"]) for r in rows], [r["sign_id"] for r in rows]


def set_reference(conn, sign_id: str, features) -> None:
    """Overwrite a sign's canonical_landmarks (the reference hand shown in game)."""
    with conn:
        conn.execute("UPDATE signs SET canonical_landmarks = ? WHERE sign_id = ?",
                     (json.dumps([round(float(v), 5) for v in features]), sign_id))
