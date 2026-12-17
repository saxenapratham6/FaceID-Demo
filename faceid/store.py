"""SQLite storage for people, their face embeddings and the identification log."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    color TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    embedder TEXT NOT NULL,
    embedding BLOB NOT NULL,
    thumb BLOB,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS samples_by_embedder ON samples(embedder);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    person_id INTEGER,
    name TEXT,
    score REAL,
    thumb BLOB,
    detail TEXT,
    created_at REAL NOT NULL
);
"""

PALETTE = ["#7c5cff", "#22d3ee", "#f472b6", "#34d399", "#fbbf24", "#fb7185", "#60a5fa", "#a3e635", "#f97316", "#c084fc"]


class Store:
    def __init__(self, path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    # people -------------------------------------------------------------
    def add_person(self, name: str) -> int:
        with self._lock:
            count = self._db.execute("SELECT COALESCE(MAX(id), 0) FROM people").fetchone()[0]
            cur = self._db.execute(
                "INSERT INTO people(name, color, created_at) VALUES (?, ?, ?)",
                (name, PALETTE[count % len(PALETTE)], time.time()),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def get_person(self, person_id: int) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
            return dict(row) if row else None

    def delete_person(self, person_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM people WHERE id = ?", (person_id,))
            self._db.commit()
            return cur.rowcount > 0

    def list_people(self, embedder: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                """SELECT p.*, COUNT(s.id) AS samples FROM people p
                   LEFT JOIN samples s ON s.person_id = p.id AND s.embedder = ?
                   GROUP BY p.id ORDER BY p.created_at""",
                (embedder,),
            ).fetchall()
            return [dict(r) for r in rows]

    # samples ------------------------------------------------------------
    def add_sample(self, person_id: int, embedder: str, embedding: np.ndarray, thumb: bytes | None) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO samples(person_id, embedder, embedding, thumb, created_at) VALUES (?, ?, ?, ?, ?)",
                (person_id, embedder, embedding.astype(np.float32).tobytes(), thumb, time.time()),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def gallery(self, embedder: str) -> tuple[np.ndarray, np.ndarray]:
        """All embeddings for one embedder as a matrix, plus the person id of each row."""
        with self._lock:
            rows = self._db.execute(
                "SELECT person_id, embedding FROM samples WHERE embedder = ? ORDER BY id", (embedder,)
            ).fetchall()
        if not rows:
            return np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return matrix, np.array([r["person_id"] for r in rows], dtype=np.int64)

    def person_thumb(self, person_id: int) -> bytes | None:
        with self._lock:
            row = self._db.execute(
                "SELECT thumb FROM samples WHERE person_id = ? AND thumb IS NOT NULL ORDER BY id LIMIT 1",
                (person_id,),
            ).fetchone()
            return row["thumb"] if row else None

    # events -------------------------------------------------------------
    def add_event(self, kind: str, person_id: int | None, name: str | None, score: float | None,
                  thumb: bytes | None, detail: dict | None = None) -> dict:
        with self._lock:
            now = time.time()
            cur = self._db.execute(
                "INSERT INTO events(kind, person_id, name, score, thumb, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, person_id, name, score, thumb, json.dumps(detail or {}), now),
            )
            self._db.commit()
            return self._event_dict({"id": cur.lastrowid, "kind": kind, "person_id": person_id, "name": name,
                                     "score": score, "thumb": thumb, "detail": json.dumps(detail or {}),
                                     "created_at": now})

    def events(self, limit: int = 30) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [self._event_dict(dict(r)) for r in rows]

    def event_thumb(self, event_id: int) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT thumb FROM events WHERE id = ?", (event_id,)).fetchone()
            return row["thumb"] if row else None

    @staticmethod
    def _event_dict(row: dict) -> dict:
        has_thumb = row.pop("thumb", None) is not None
        row["detail"] = json.loads(row.get("detail") or "{}")
        row["has_thumb"] = has_thumb
        return row

    def close(self) -> None:
        with self._lock:
            self._db.close()
