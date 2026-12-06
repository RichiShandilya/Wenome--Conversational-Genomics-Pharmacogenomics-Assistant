"""
db.py - SQLite storage for WeNome (stdlib sqlite3, no ORM, no extra dependency).

Tables
  users    : account + salted password hash
  sessions : login tokens (expire after 7 days)
  genomes  : each user's parsed variants (JSON) - synthetic/demo data only!
  history  : every question + answer + the sources used
"""
import json
import os
import sqlite3
import time
from contextlib import contextmanager

DB_PATH = os.environ.get("DB_PATH", "wenome.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS genomes (
    user_id INTEGER PRIMARY KEY REFERENCES users(id),
    filename TEXT,
    variants_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    context TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)


def create_user(username, password_hash, salt):
    with conn() as c:
        cur = c.execute(
            "INSERT INTO users (username, password_hash, salt, created_at) VALUES (?,?,?,?)",
            (username, password_hash, salt, time.time()),
        )
        return cur.lastrowid


def get_user_by_name(username):
    with conn() as c:
        return c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def create_session(token, user_id):
    with conn() as c:
        c.execute("INSERT INTO sessions (token, user_id, created_at) VALUES (?,?,?)", (token, user_id, time.time()))


def get_user_by_token(token, max_age=7 * 24 * 3600):
    with conn() as c:
        return c.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token = ? AND s.created_at > ?",
            (token, time.time() - max_age),
        ).fetchone()


def delete_session(token):
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE token = ?", (token,))


def save_genome(user_id, filename, variants: list):
    with conn() as c:
        c.execute(
            "INSERT INTO genomes (user_id, filename, variants_json, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(user_id) DO UPDATE SET filename=excluded.filename, "
            "variants_json=excluded.variants_json, updated_at=excluded.updated_at",
            (user_id, filename, json.dumps(variants), time.time()),
        )


def get_genome(user_id):
    with conn() as c:
        row = c.execute("SELECT filename, variants_json FROM genomes WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return None
    return {"filename": row["filename"], "variants": json.loads(row["variants_json"])}


def add_history(user_id, question, answer, context):
    with conn() as c:
        c.execute(
            "INSERT INTO history (user_id, question, answer, context, created_at) VALUES (?,?,?,?,?)",
            (user_id, question, answer, context, time.time()),
        )


def get_history(user_id, limit=50):
    with conn() as c:
        rows = c.execute(
            "SELECT id, question, answer, context, created_at FROM history "
            "WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]
