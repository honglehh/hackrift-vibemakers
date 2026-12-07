"""SQLite access layer. All prompts come from the database at runtime."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import config


@dataclass
class Sign:
    sign_id: str
    motion_type: str
    min_confidence: float
    canonical_landmarks: list
    coaching_tip: str


@dataclass
class Prompt:
    prompt_id: int
    prompt_text: str
    prompt_type: str
    difficulty: int
    sequence: list


def connect(path=config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_signs(conn) -> dict[str, Sign]:
    rows = conn.execute(
        "SELECT sign_id, motion_type, min_confidence, canonical_landmarks, coaching_tip FROM signs"
    ).fetchall()
    return {r["sign_id"]: Sign(r["sign_id"], r["motion_type"], r["min_confidence"],
                               json.loads(r["canonical_landmarks"]), r["coaching_tip"])
            for r in rows}


def random_prompt(conn, difficulty: int | None = None, prompt_type: str | None = None,
                  exclude_id: int | None = None) -> Prompt:
    where, params = [], []
    if difficulty:
        where.append("difficulty = ?")
        params.append(difficulty)
    if prompt_type:
        where.append("prompt_type = ?")
        params.append(prompt_type)
    if exclude_id is not None:
        where.append("prompt_id != ?")
        params.append(exclude_id)
    sql = "SELECT prompt_id, prompt_text, prompt_type, difficulty FROM prompts"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY RANDOM() LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    if row is None and (difficulty or prompt_type or exclude_id is not None):
        return random_prompt(conn)  # filters too narrow: fall back to anything
    if row is None:
        raise RuntimeError("No prompts in database. Run: python init_db.py")
    seq = [r["sign_id"] for r in conn.execute(
        "SELECT sign_id FROM prompt_sequence WHERE prompt_id = ? ORDER BY step_index",
        (row["prompt_id"],))]
    return Prompt(row["prompt_id"], row["prompt_text"], row["prompt_type"],
                  row["difficulty"], seq)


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
